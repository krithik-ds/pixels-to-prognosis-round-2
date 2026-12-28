"""Private CPU-only preparation of labelled competition patients."""

import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from . import audit
from . import preprocess as pre
from .config import load_config, save_json
from .shared import dispatch, make_splits, manifests
from .state5 import digest, source_key


def validate(m):
    if (
        tuple(m["orig_shape"]) != pre.SHAPE
        or not np.allclose(m["zooms"], 1, atol=0.001)
        or m["policy"] == "low_trust"
        or not all(m["availability"])
    ):
        raise ValueError("Review geometry or modalities " + m["case_id"])


def pack(out, cid, item):
    seg = item["seg"]
    cc, n = ndi.label(seg > 0, ndi.generate_binary_structure(3, 3))
    centers = []
    for k, sl in enumerate(ndi.find_objects(cc), 1):
        coords = np.argwhere(cc[sl] == k)
        nearest = np.argmin(np.square(coords - coords.mean(axis=0)).sum(1))
        centers.append([int(j + s.start) for j, s in zip(coords[nearest], sl)])
    counts = np.bincount(seg.ravel(), minlength=4)
    # Prefixes of this compact index are ET, TC and WT respectively.
    item["voxels"] = np.concatenate([
        np.flatnonzero(seg == label).astype(np.int32) for label in (3, 1, 2)
    ])
    path = out / (cid + ".npz")
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for key in ("img", "seg", "voxels"):
            with z.open(key + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, item[key], allow_pickle=False)
    return {
        "WT": int(counts[1:].sum()),
        "TC": int(counts[1] + counts[3]),
        "ET": int(counts[3]),
        "centers": centers,
        "audit": audit.describe(item, cc, centers),
        "lesions": n,
        "raw_bytes": item["img"].nbytes + seg.nbytes + item["voxels"].nbytes,
        "sha": digest(path),
        "source": item["meta"]["source_sha256"],
    }


def run():
    if torch.cuda.device_count():
        raise ValueError("Turn accelerator off for CPU preparation")
    cfg = load_config()
    root = pre.find_participants_root()
    ids = pre.load_train_ids(root)
    out = Path("/kaggle/working/scratch_data")
    out.mkdir()
    shutil.copyfile(
        Path(__file__).with_name("attribution.txt"), out / "attribution.txt"
    )

    def preprocess(worker, cid):
        item = pre.process_case(root, "train", cid, cfg)
        validate(item["meta"])
        return pack(out, cid, item)

    stats = dict(zip(ids, dispatch(ids, 2, preprocess, lambda: None)))
    split = make_splits(
        ids,
        {i: stats[i]["ET"] > 0 for i in ids},
        cfg.data.val_frac,
        cfg.data.fast_val_patients,
        cfg.seed,
    )
    audit.write(out, stats, split)
    save_json(
        out / "scratch_data.json",
        {
            "code": source_key(),
            "manifests": manifests(root),
            "split": split,
            "patients": stats,
        },
    )
    print("Private training cache complete", split["counts"])
