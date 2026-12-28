"""Validation-only selection and independent test export."""

import copy
import gc
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from . import infer, review5, state5
from . import preprocess as pre
from .config import namespace, save_json, seed_everything
from .model import build_model_from_cfg
from .prepare import validate
from .score85 import Patient
from .select85 import decode
from .shared import dispatch, locate, manifests, read, verify_cache, write_csv


def candidates():
    ops = []
    for names in (
        ["base"],
        ["final"],
        ["wide"],
        ["base", "wide"],
        ["base", "final", "wide"],
    ):
        for cut, filter_weak in [
            ([0.5, 0.5, 0.5], False),
            ([0.6, 0.5, 0.6], False),
            ([0.45, 0.55, 0.55], False),
            ([0.35, 0.50, 0.50], False),
            ([0.45, 0.50, 0.50], False),
            ([0.6, 0.5, 0.6], True),
        ]:
            ops.append({"views": names, "thresholds": cut, "filter_weak": filter_weak})
    return ops


def view_table(cfg):
    wide = copy.deepcopy(cfg)
    wide.infer.patch = [
        n + 2 * 2 ** (len(cfg.model.channels) - 1) for n in cfg.infer.patch
    ]
    return {
        "base": ("base", cfg, ["id", "fx"]),
        "final": ("final", cfg, ["id", "fx"]),
        "wide": ("base", wide, ["id", "fx", "fy", "fxy"]),
    }


def check_training(src, folder):
    receipt = read(src / "complete.json")
    if receipt["code"] != state5.source_key() or receipt["data"] != state5.digest(
        folder / "scratch_data.json"
    ):
        raise ValueError("Mismatched scratch cache or notebook")
    for name in [
        "final.pt",
        "ema.pt",
        "plan.json",
        "updates.json",
        "finish.json",
        "usage.json",
    ]:
        if state5.digest(src / name) != receipt["files"][name]:
            raise ValueError("Training artifact changed " + name)
    usage = read(src / "usage.json")
    if usage["devices"] != 2 or not 0 <= usage["prior"] <= usage["cumulative"] <= 8 or not np.isclose(
        usage["prior"] + usage["seconds"] * usage["devices"] / 3600, usage["cumulative"]
    ):
        raise ValueError("Training budget discrepancy")
    plan = read(src / "plan.json")
    cfg = namespace(plan["config"])
    logs = read(src / "updates.json")
    finish = read(src / "finish.json")
    steps = finish["completed_steps"]
    if (
        cfg.pipeline_version != 6
        or not 0 < steps <= cfg.train.total_steps
        or finish["planned_steps"] != cfg.train.total_steps
        or steps * cfg.train.batch_size < len(plan["split"]["train"])
        or finish["attempts"] != len(logs)
        or logs[-1]["step"] != steps
        or sum(not r["skip"] for r in logs) != steps
    ):
        raise ValueError("Incomplete training")
    return cfg, plan["split"]


def load(path, cfg, device):
    m = build_model_from_cfg(cfg)
    m.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return m.eval().to(device)


def validation_item(folder, cid, meta):
    path = folder / (cid + ".npz")
    if state5.digest(path) != meta["patients"][cid]["sha"]:
        raise ValueError("Invalid validation cache " + cid)
    with np.load(path, allow_pickle=False) as z:
        return {"img": z["img"], "seg": z["seg"]}


def probe_wide(models, table, devices):
    wide = table["wide"][1]
    native = table["base"][1].infer.patch[0]
    stride = 2 ** (len(wide.model.channels) - 1)
    for size in range(wide.infer.patch[0], native - 1, -stride):
        wide.infer.patch = [size] * 3
        try:
            for d, m in zip(devices, models):
                if str(d).startswith("cuda"):
                    infer.sliding_window(
                        m["base"], np.zeros((4, size, size, size), "f"), wide
                    )
            return size
        except torch.cuda.OutOfMemoryError:
            print("Memory probe failed at", size, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError("Original inference patch does not fit. Use CPU.")


def infer_views(item, models, table, names):
    outputs = {}
    for name in names:
        key, cfg, tta = table[name]
        try:
            outputs[name] = infer.predict_volume(models[key], item["img"], cfg, tta)
            continue
        except torch.cuda.OutOfMemoryError:
            print(
                "CUDA memory pressure. Replaying identical patch on CPU",
                name,
                flush=True,
            )
        gc.collect()
        torch.cuda.empty_cache()
        # Build directly on CPU. Do not deepcopy GPU tensors during an OOM.
        cpu = build_model_from_cfg(cfg)
        cpu.load_state_dict(models[key].state_dict())
        outputs[name] = infer.predict_volume(cpu.eval(), item["img"], cfg, tta)
    return outputs


def masks(sources, choices):
    prev = None
    for op in choices:
        keys = op["views"]
        if keys != prev:
            p = sources[keys[0]].copy()
            for key in keys[1:]:
                p += sources[key]
            p /= len(keys)
            prev = keys
        yield decode(p, op["thresholds"], op["filter_weak"])


def compare(item, sources, choices, hits=None):
    truth = item["seg"]
    support = truth > 0
    cutoff = min(c["thresholds"][0] for c in choices)
    for p in sources.values():
        support |= p[0] >= cutoff
    box = ndi.find_objects(support.astype("B"), max_label=1)[0] or (slice(1),) * 3
    crop = (slice(None),) + box
    scores = Patient(truth[box])
    if hits is not None:
        # The box contains every truth voxel, preserving raster component order.
        cc, _ = scores.components
    rows = []
    for mask in masks({k: v[crop] for k, v in sources.items()}, choices):
        rows.append(scores.score(mask))
        if hits is not None:
            ids = np.unique(cc[mask > 0])
            hits.append(ids[ids > 0].tolist())
            if len(hits[-1]) != rows[-1]["hit_lesions"]:
                raise ValueError("Lesion count mismatch")
    return rows


def assess(rows, seed):
    # Penalize uncertain paired gains. Evaluate the selection rule on five held-out groups.
    def rank(batch):
        means = [
            {k: float(np.mean([row[j][k] for row in batch])) for k in batch[0][j]}
            for j in range(len(batch[0]))
        ]
        for j, m in enumerate(means):
            gain = np.array([r[j]["total"] - r[0]["total"] for r in batch])
            se = float(gain.std(ddof=1) / np.sqrt(len(batch)))
            m["gain"] = float(gain.mean())
            m["se"] = se
            m["rank_score"] = (
                min(m["gain"], m["total_pooled"] - means[0]["total_pooled"]) - se
            )
        return max(
            range(len(means)), key=lambda i: (means[i]["rank_score"], means[i]["ET"])
        ), means

    j, means = rank(rows)
    folds = []
    for held in np.array_split(np.random.default_rng(seed).permutation(len(rows)), 5):
        win, _ = rank([r for i, r in enumerate(rows) if i not in held])
        folds.append(
            {
                "selected": win,
                "held": held.tolist(),
                "candidate_gain": float(
                    np.mean([rows[i][j]["total"] - rows[i][0]["total"] for i in held])
                ),
                "independent_gain": float(
                    np.mean([rows[i][win]["total"] - rows[i][0]["total"] for i in held])
                ),
            }
        )
    if j and (
        sum(f["selected"] == j for f in folds) < 3
        or sum(f["candidate_gain"] > 0 for f in folds) < 3
        or np.mean([f["independent_gain"] for f in folds]) <= 0
    ):
        j = 0
    return j, means, folds


def pipeline(src, folder, root, out, devices, resume=None, export=True):
    meta = verify_cache(folder)
    cfg, s = check_training(src, folder)
    if s != meta["split"] or manifests(root) != meta["manifests"]:
        raise ValueError("Competition or split mismatch")
    seed_everything(cfg.seed)
    identity = state5.digest(folder / "scratch_data.json")
    weights = {"base": src / "ema.pt", "final": src / "final.pt"}
    models = [{k: load(path, cfg, d) for k, path in weights.items()} for d in devices]
    choices = candidates()
    table = view_table(cfg)
    names = sorted({v for op in choices for v in op["views"]})

    size = probe_wide(models, table, devices)
    print("Wide view patch", size, flush=True)
    hashes = {k: state5.digest(p) for k, p in weights.items()}
    signature = state5.key(
        [
            state5.source_key(),
            identity,
            hashes,
            choices,
            size,
            s["val"],
            [str(d) for d in devices],
            str(torch.__version__),
        ]
    )
    journal = out / "patients"
    journal.mkdir(exist_ok=True)

    def evaluate(worker, cid):
        file = journal / (cid + ".json")
        if resume is not None:
            old = Path(resume) / "patients" / file.name
            if old.exists():
                try:
                    record = read(old)
                    if record["signature"] == signature and record[
                        "digest"
                    ] == state5.key([cid, record["volume"], record["scores"], record["hits"]]):
                        save_json(file, record)
                        return record
                except (ValueError, KeyError, TypeError):
                    print("Recomputing damaged validation entry", cid)
        item = validation_item(folder, cid, meta)
        sources = infer_views(item, models[worker], table, names)
        hits = []
        scores = compare(item, sources, choices, hits)
        volume = int(np.count_nonzero(item["seg"]))
        record = {
            "signature": signature,
            "volume": volume,
            "scores": scores,
            "hits": hits,
            "digest": state5.key([cid, volume, scores, hits]),
        }
        save_json(file, record)
        return record

    records = dispatch(s["val"], len(devices), evaluate, lambda: None)
    rows = [r["scores"] for r in records]
    index, means, folds = assess(rows, cfg.seed)
    details = {}
    for cid, record in zip(s["val"], records):
        components = meta["patients"][cid]["audit"]["components"]
        details[cid] = [dict(c, baseline_hit=i in record["hits"][0],
                             selected_hit=i in record["hits"][index])
                        for i,c in enumerate(components,1)]
    save_json(out / "lesion_audit.json", details)
    review = index
    volumes = [r["volume"] for r in records]
    stats = review5.summary(rows, volumes, review, cfg.seed)
    stats["review_index"] = review
    stats["export_requested"] = export
    save_json(out / "size_and_gain.json", stats)
    print("Validation scenario only", stats, flush=True)
    report = {
        "patients": dict(zip(s["val"], rows)),
        "candidates": choices,
        "means": means,
        "selected_index": index,
        "signature": signature,
        "review_index": review,
        "folds": folds,
        "weights": {k: state5.digest(p) for k, p in weights.items()},
        "views": {k: [v[0], v[1].infer.patch, v[2]] for k, v in table.items()},
    }
    save_json(out / "validation.json", report)
    print(
        "Scratch EMA and second candidate",
        means[0]["total"],
        means[1]["total"],
        "Best observed",
        max(m["total"] for m in means),
        "Selected",
        index,
        flush=True,
    )
    overlay_dir = out / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    for subset in np.array_split(np.argsort(volumes), 3):
        i = min(subset, key=lambda j: rows[j][review]["total"])
        cid = s["val"][i]
        item = validation_item(folder, cid, meta)
        pair = [choices[0], choices[review]]
        views = infer_views(
            item, models[0], table, sorted({v for op in pair for v in op["views"]})
        )
        base, alt = masks(views, pair)
        review5.overlay(overlay_dir / (cid + ".png"), item, base, alt, cid)
    if not export:
        print("HOLD. No test prediction or CSV.")
        return
    op = choices[index]
    save_json(out / "selected.json", op)
    ids = pre.load_test_ids(root)
    mask_dir = out / "masks"
    mask_dir.mkdir(exist_ok=True)
    export_key = state5.key([signature, op])

    def predict(worker, cid):
        saved = state5.reuse_mask(resume, mask_dir, cid, export_key)
        if saved is not None:
            return saved
        item = pre.process_case(root, "test", cid, cfg)
        m = item["meta"]
        validate(m)
        sources = infer_views(item, models[worker], table, op["views"])
        label = next(masks(sources, [op]))
        full = pre.uncrop(label, m["crop_box"], m["canonical_shape"])
        raw = pre.restore_orientation(full, m["orig_shape"], m)
        return state5.atomic_mask(mask_dir, cid, raw, m["orig_affine"], export_key)

    counts = dispatch(ids, len(devices), predict, lambda: None)
    save_json(out / "test_counts.json", dict(zip(ids, counts)))
    write_csv(out.parent / "submission.csv", ids, mask_dir)
    print("CSV round-trip verified. No automatic submission.")


def run(start, resume=None, export=True):
    n = torch.cuda.device_count()
    if any("T4" not in torch.cuda.get_device_name(i) for i in range(n)):
        raise ValueError("Use CPU or T4")
    devices = [f"cuda:{i}" for i in range(n)] or ["cpu"]
    torch.set_num_threads(1 if n else min(4, torch.get_num_threads()))
    out = Path("/kaggle/working/scratch_eval")
    if (out.parent / "submission.csv").exists():
        raise FileExistsError("Fresh session required")
    out.mkdir(exist_ok=resume is not None and Path(resume).resolve() == out.resolve())
    try:
        pipeline(
            locate("complete.json"),
            locate("scratch_data.json"),
            pre.find_participants_root(),
            out,
            devices,
            resume,
            export,
        )
    finally:
        elapsed = time.monotonic() - start
        save_json(
            out / "inference_usage.json",
            {
                "inference_gpu_hours": elapsed * n / 3600,
                "seconds": elapsed,
                "devices": n,
            },
        )
