"""Crash-safe, run-bound artifacts. Only use your own notebook outputs."""

import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .config import save_json


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def key(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def source_key():
    return key(
        {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(Path(__file__).parent.iterdir())
            if p.suffix in (".py", ".json", ".yaml")
        }
    )


def save_step(folder, state, signature, ids, minimum):
    folder.mkdir(parents=True, exist_ok=True)
    step = state["attempt"]
    dest = folder / f"step{state['generation'] % 2}.pt"
    tmp = dest.with_suffix(".tmp")
    torch.save(
        {"signature": signature, "ids": ids, "minimum": minimum, "state": state}, tmp
    )
    sha = digest(tmp)
    tmp.replace(dest)
    save_json(dest.with_suffix(".json"), {"sha": sha, "step": step})


def restore(folder, signature, used):
    if folder is None:
        return None
    folder = Path(folder)
    if (folder / "complete.json").exists():
        raise ValueError("Already complete. Use notebook 03.")
    if (folder / "usage.json").exists() and used < json.loads(
        (folder / "usage.json").read_text()
    )["cumulative"]:
        raise ValueError("Include earlier session time when resuming")
    valid = []
    for p in (folder / "recovery").glob("step?.pt"):
        try:
            meta = json.loads(p.with_suffix(".json").read_text())
            if digest(p) == meta["sha"]:
                valid.append((int(meta["step"]), p))
        except (OSError, ValueError, KeyError):
            continue
    if not valid:
        raise ValueError("No intact V6 training checkpoint")
    step, p = max(valid)
    r = torch.load(p, map_location="cpu", weights_only=True)
    if (
        r["signature"] != signature
        or r["state"]["attempt"] != step
        or used < r["minimum"]
    ):
        raise ValueError("Wrong run, position or cumulative usage")
    print("Resuming after update attempt", step)
    return r


def write_item(folder, item):
    folder.mkdir(parents=True, exist_ok=True)
    for k in ("img", "seg", "voxels"):
        np.save(folder / (k + ".npy"), item[k], allow_pickle=False)
    return folder


def atomic_mask(folder, cid, array, affine, signature):
    dest = folder / (cid + ".nii.gz")
    tmp = folder / (cid + ".tmp.nii.gz")
    nib.save(nib.Nifti1Image(array, affine), tmp)
    tmp.replace(dest)
    counts = np.bincount(array.ravel(), minlength=4).tolist()
    save_json(
        folder / (cid + ".json"),
        {"signature": signature, "sha": digest(dest), "counts": counts},
    )
    return counts


def reuse_mask(old, folder, cid, signature):
    if old is None:
        return None
    src = Path(old) / "masks" / (cid + ".nii.gz")
    meta = src.parent / (cid + ".json")
    if not src.exists() or not meta.exists():
        return None
    try:
        info = json.loads(meta.read_text())
    except (OSError, ValueError):
        return None
    if (
        not isinstance(info, dict)
        or not isinstance(info.get("counts"), list)
        or info.get("signature") != signature
    ):
        return None
    if digest(src) != info.get("sha"):
        return None
    if src.resolve() != (folder / src.name).resolve():
        shutil.copyfile(src, folder / src.name)
        shutil.copyfile(meta, folder / meta.name)
    return info["counts"]
