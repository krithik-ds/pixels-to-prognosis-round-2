"""Train every layer from a reproducible random initialization or resume this exact run."""

import copy
import gc
import math
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import sampling, state5, adapt
from .config import load_config, namespace, plain, save_json, seed_everything
from .loss import total_loss
from .model import build_model_from_cfg
from .shared import locate, verify_cache


def allowance(used, n, minutes=None):
    if type(used) not in (int, float) or not 0 <= used < 8 or n != 2:
        raise ValueError(
            "Enter confirmed prior chargeable T4 hours. Zero requires a confirmed fresh allocation."
        )
    limit = (8 - used) * 3600 / n - 300
    if minutes is not None:
        if (
            type(minutes) not in (int, float)
            or not math.isfinite(minutes)
            or minutes <= 0
        ):
            raise ValueError("Invalid session minutes")
        limit = min(limit, minutes * 60)
    if limit <= 0:
        raise ValueError("Insufficient allocation after shutdown reserve")
    return limit


def config(size, batch):
    c = load_config()
    c.train.patch = [size] * 3
    c.infer.patch = [size] * 3
    c.train.batch_size = batch
    c.model.channels = [24, 48, 96, 192, 384]
    c.train.lr *= math.sqrt(batch / 4)
    return c


class Engine:
    def __init__(self, c, devices, previous=None):
        self.cfg = c
        self.device = devices[0]
        seed_everything(c.seed)
        self.net = build_model_from_cfg(c).to(self.device)
        self.wrapper = (
            torch.nn.DataParallel(self.net, device_ids=list(range(len(devices))))
            if len(devices) > 1
            else self.net
        )
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=c.train.lr, weight_decay=c.train.weight_decay
        )
        self.amp = self.device.startswith("cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp, init_scale=1024)
        self.step = self.attempt = self.generation = 0
        self.logs = []
        if previous:
            for name in ("net", "ema", "opt", "scaler"):
                getattr(self, name).load_state_dict(previous[name])
            for name in ("step", "attempt", "generation", "logs"):
                setattr(self, name, previous[name])
            if self.attempt != len(self.logs) or self.step != sum(
                not row["skip"] for row in self.logs
            ):
                raise ValueError("Inconsistent saved progress")

    def state(self):
        self.generation += 1
        return {
            "config": plain(self.cfg),
            "step": self.step,
            "attempt": self.attempt,
            "generation": self.generation,
            "logs": self.logs,
            "net": self.net.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
        }

    def update(self, batch):
        t = self.cfg.train
        warm = max(1, int(t.warmup_frac * t.total_steps))
        progress = min(1, max(0, (self.step - warm) / max(1, t.total_steps - warm - 1)))
        lr = (
            t.lr * (self.step + 1) / warm
            if self.step < warm
            else t.lr_min + (t.lr - t.lr_min) * 0.5 * (1 + math.cos(math.pi * progress))
        )
        self.opt.param_groups[0]["lr"] = lr
        x, y, anchors = sampling.augment(batch, self.device, self.cfg.seed, self.attempt, getattr(t, "intensity", None))
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=self.amp):
            pred = self.wrapper(x)
        loss, aux = total_loss(pred, y, self.cfg, anchors)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        norm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), t.grad_clip, error_if_nonfinite=not self.amp
        )
        before = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        skip = self.scaler.get_scale() < before
        if not skip:
            self.step += 1
            with torch.no_grad():
                decay = min(0.995, (1 + self.step) / (10 + self.step))
                for a, b in zip(self.ema.parameters(), self.net.parameters()):
                    a.lerp_(b, 1 - decay)
        self.attempt += 1
        # Transfer all logging scalars together instead of synchronizing for each.
        metrics = torch.stack([norm.float(), loss.detach(), aux["component"],
                               *(aux["dice_" + k] for k in ("WT", "TC", "ET"))]).cpu().tolist()
        self.logs.append(
            {
                "step": self.step,
                "attempt": self.attempt,
                "lr": lr,
                "skip": skip,
                "grad_norm": None if skip else metrics[0],
                "loss": metrics[1],
                "component_loss": metrics[2],
                "patch_dice": metrics[3:],
            }
        )
        if self.attempt >= 20 and all(z["skip"] for z in self.logs[-20:]):
            raise FloatingPointError("Repeated AMP failure")


def trial(c, devices, folder, meta, check):
    for dev in devices:
        torch.cuda.reset_peak_memory_stats(dev)
    c.train.total_steps = 100
    engine = Engine(c, devices)
    batches = sampling.loader(folder, meta, c)
    for i in range(10):
        check()
        if i == 2:
            start = time.monotonic()
        engine.update(next(batches))
    sec = (time.monotonic() - start) / 8
    peak = max(
        torch.cuda.max_memory_allocated(d)
        / torch.cuda.get_device_properties(d).total_memory
        for d in devices
    )
    if engine.step < 6 or peak > 0.90:
        return None
    return {
        "patch": c.train.patch[0],
        "batch": c.train.batch_size,
        "sec": sec,
        "peak": peak,
        "rate": c.train.batch_size * c.train.patch[0] ** 3 / sec,
    }


def plan(devices, folder, meta, check, remaining):
    results = []
    for patch, per_gpu in [(112, 2), (128, 2), (112, 1), (96, 1)]:
        if len(results) >= 2:
            break
        try:
            entry = trial(
                adapt.fit(config(patch, per_gpu * len(devices)), meta), devices, folder, meta, check
            )
            if entry:
                results.append(entry)
        except torch.cuda.OutOfMemoryError:
            print("Probe exceeded memory", patch, per_gpu)
        gc.collect()
        torch.cuda.empty_cache()
    if not results:
        raise RuntimeError("No stable GPU configuration")
    pick = max(results, key=lambda x: x["rate"])
    cfg = adapt.fit(config(pick["patch"], pick["batch"]), meta)
    # Estimate nested region weights only from training volumes.
    patients = [meta["patients"][i] for i in meta["split"]["train"]]
    regions = ("WT", "TC", "ET")
    size = np.array([np.mean([p[k] for p in patients]) for k in regions])
    weight = np.array([20.0, 20.0, 25.0]) / (size.clip(1) ** 0.25)
    cfg.loss.region_weights = namespace(
        dict(zip(regions, (weight / weight.sum()).tolist()))
    )
    cfg.train.total_steps = int((remaining() - 90) * 0.91 / pick["sec"])
    if cfg.train.total_steps * pick["batch"] < len(meta["split"]["train"]):
        raise ValueError("Insufficient time for one complete training sweep")
    return cfg, results


def execute(
    data, out, devices, used, remaining, check, prior, local, resume, replay_steps
):
    meta = verify_cache(data)
    ids = meta["split"]["train"]
    signature = state5.key([meta, state5.source_key(), devices, str(torch.__version__)])
    old = state5.restore(resume, signature, used)
    if old and old["ids"] != ids:
        raise ValueError("Patient order mismatch")
    folder = sampling.stage(data, local, meta, check)
    if old:
        c = namespace(old["state"]["config"])
        benchmarks = old["state"]["benchmark"]
    else:
        c, benchmarks = plan(devices, folder, meta, check, remaining)
        if replay_steps is not None:
            if (
                type(replay_steps) is not int
                or not math.ceil(len(ids) / c.train.batch_size)
                <= replay_steps
                <= c.train.total_steps
            ):
                raise ValueError("Replay target outside available budget")
            c.train.total_steps = replay_steps
    save_json(
        out / "plan.json",
        {
            "config": plain(c),
            "benchmark": benchmarks,
            "split": meta["split"],
            "signature": signature,
        },
    )
    print(
        "Training from scratch" if not old else "Resuming scratch run",
        c.train.patch,
        c.train.batch_size,
        c.train.total_steps,
        flush=True,
    )
    engine = Engine(c, devices, old["state"] if old else None)
    batches = sampling.loader(folder, meta, c, engine.attempt)
    last = time.monotonic()

    def checkpoint():
        state = engine.state()
        state["benchmark"] = benchmarks
        state5.save_step(out / "recovery", state, signature, ids, prior())
        save_json(out / "updates.json", engine.logs)

    while engine.step < c.train.total_steps:
        if remaining() < 75:
            break
        engine.update(next(batches))
        if engine.attempt % 100 == 0:
            print(
                "Update",
                engine.step,
                "remaining seconds",
                int(remaining()),
                "loss",
                engine.logs[-1]["loss"],
                flush=True,
            )
        if (
            engine.attempt % 250 == 0
            or time.monotonic() - last > 240
            or engine.attempt == 10
        ):
            checkpoint()
            last = time.monotonic()
    if engine.attempt:
        checkpoint()
    # If throughput changed after the pilot, retain an auditable time-limited model.
    # Never issue a receipt for a run that did not cover the complete train split.
    if engine.step * c.train.batch_size < len(ids):
        print("Stopped before one sweep. Retain recovery. No final training receipt.")
        return False
    save_json(
        out / "finish.json",
        {
            "completed_steps": engine.step,
            "attempts": engine.attempt,
            "planned_steps": c.train.total_steps,
            "reason": "target" if engine.step == c.train.total_steps else "time",
            "samples_seen": engine.attempt * c.train.batch_size,
        },
    )
    for name, model in [("final", engine.net), ("ema", engine.ema)]:
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Invalid weights")
        torch.save(model.state_dict(), out / (name + ".pt"))
    return True


def run(start, used, minutes=None, resume=None, replay_steps=None):
    n = torch.cuda.device_count()
    if n != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(n)):
        raise ValueError("Select T4 x2 hardware")
    devices = [f"cuda:{i}" for i in range(n)]
    limit = allowance(used, n, minutes)

    def remaining():
        return limit - (time.monotonic() - start)

    def prior():
        return used + (time.monotonic() - start) * n / 3600

    def check(*args):
        if args or remaining() <= 0:
            raise TimeoutError("Reserved shutdown time")

    if remaining() < 360:
        raise ValueError("Insufficient training time")
    if resume is not None and used <= 0:
        raise ValueError("Include prior training time")
    data = locate("scratch_data.json")
    out = Path("/kaggle/working/scratch_model")
    if out.exists() and (not resume or Path(resume).resolve() != out.resolve()):
        raise ValueError("Fresh session required")
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, check)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, remaining()))
    try:
        with tempfile.TemporaryDirectory() as local:
            done = execute(
                data,
                out,
                devices,
                used,
                remaining,
                check,
                prior,
                Path(local),
                resume,
                replay_steps,
            )
        check()
    except TimeoutError:
        print("Budget stop. Inspect recovery files before any further work.")
        return
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        elapsed = time.monotonic() - start
        save_json(
            out / "usage.json",
            {
                "prior": used,
                "devices": n,
                "seconds": elapsed,
                "cumulative": used + n * elapsed / 3600,
                "torch": str(torch.__version__),
                "numpy": np.__version__,
            },
        )
    if prior() > 8:
        raise TimeoutError("Exceeded internal V6 ceiling")
    if done:
        save_json(
            out / "complete.json",
            {
                "code": state5.source_key(),
                "data": state5.digest(data / "scratch_data.json"),
                "files": {
                    f: state5.digest(out / f)
                    for f in (
                        "final.pt",
                        "ema.pt",
                        "finish.json",
                        "usage.json",
                        "plan.json",
                        "updates.json",
                    )
                },
            },
        )
        print("Scratch model complete", out)
