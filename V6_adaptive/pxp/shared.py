import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from . import preprocess as pre
from .encoder import decode as unroll
from .encoder import encode
from .state5 import digest, source_key


def read(path):
    return json.loads(Path(path).read_text())


def locate(filename):
    paths = list(Path("/kaggle/input").rglob(filename))
    if len(paths) != 1:
        raise ValueError(f"Attach exactly one {filename}. Found {paths}")
    return paths[0].parent


def manifests(root):
    return {
        name: digest(root / name)
        for name in ("train_manifest.csv", "test_case_ids.csv")
    }


def verify_cache(folder):
    meta = read(folder / "scratch_data.json")
    # Same preparation schema and voxel index as the original V6 CPU notebook.
    if meta["code"] not in (source_key(), "c3f79755503ae05b37880ab3f9013e1693eb63558f85370c821daff37252b416"):
        raise ValueError("Cache from different source")
    a, b = meta["split"]["train"], meta["split"]["val"]
    if (
        set(a) & set(b)
        or len(a + b) != 457
        or len(set(a + b)) != 457
        or set(meta["patients"]) != set(a + b)
    ):
        raise ValueError("Bad patient split")
    return meta


def make_splits(ids, et_positive, val_frac=0.10, n_fast=8, seed=42):
    rng = np.random.default_rng(seed)
    train = []
    val = []
    for pos in (False, True):
        group = sorted(k for k in ids if bool(et_positive[k]) == pos)
        rng.shuffle(group)
        n = round(len(group) * val_frac)
        val.extend(group[:n])
        train.extend(group[n:])
    rng.shuffle(val)
    rng.shuffle(train)
    assert len(set(train + val)) == len(ids) and len(val) >= n_fast
    return {
        "train": train,
        "val": val,
        "fast_val": val[:n_fast],
        "counts": {"train": len(train), "val": len(val), "fast_val": n_fast},
        "seed": seed,
    }


def masks_from_labels(seg):
    return np.stack([seg > 0, (seg == 1) | (seg == 3), seg == 3]).astype(np.float32)


def extract(a, center, patch):
    lo = np.asarray(center) - np.asarray(patch) // 2
    hi = lo + patch
    sl = tuple(slice(max(0, i), j) for i, j in zip(lo, hi))
    pad = [(0, 0)] * (a.ndim - 3) + [
        (max(0, -i), max(0, j - n)) for i, j, n in zip(lo, hi, a.shape[-3:])
    ]
    return np.pad(a[(...,) + sl], pad)


def write_csv(dest, ids, masks):
    temp = dest.with_suffix(".partial")
    with temp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Prediction"])
        for cid in ids:
            mask = np.asarray(nib.load(masks / (cid + ".nii.gz")).dataobj)
            if mask.shape != pre.SHAPE or not np.isin(mask, [0, 1, 2, 3]).all():
                raise ValueError(cid)
            text = encode(mask)
            if not np.array_equal(unroll(text), mask):
                raise ValueError("RLE mismatch " + cid)
            writer.writerow([cid, text])
    temp.replace(dest)


def dispatch(ids, workers, fn, check):
    # One dedicated queue per device, at most one active case per queue.
    from contextlib import ExitStack

    with ExitStack() as stack:
        pools = [stack.enter_context(ThreadPoolExecutor(1)) for _ in range(workers)]
        jobs = [
            pools[i % workers].submit(fn, i % workers, cid) for i, cid in enumerate(ids)
        ]
        try:
            results = []
            for i, job in enumerate(jobs, 1):
                results.append(job.result())
                check()
                if i == 1 or i % 5 == 0 or i == len(ids):
                    print(fn.__name__, i, "/", len(ids), flush=True)
            return results
        finally:
            for job in jobs:
                job.cancel()
