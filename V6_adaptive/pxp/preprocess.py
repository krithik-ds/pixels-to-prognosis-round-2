"""Resolve files, audit spatial metadata and construct reversible case caches."""

import csv
import hashlib
import itertools
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel import orientations as ori
from nibabel.processing import resample_from_to

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
SHAPE = (240, 240, 155)


def find_participants_root(root="/kaggle/input"):
    hits = [
        p.parent
        for p in Path(root).rglob("train_manifest.csv")
        if (p.parent / "test_case_ids.csv").exists() and (p.parent / "train").is_dir()
    ]
    if len(hits) != 1:
        raise ValueError(f"Expected one competition root, found {hits}")
    print("Competition", hits[0])
    return hits[0]


def _ids(root, train, strict=True):
    root = Path(root)
    with (root / ("train_manifest.csv" if train else "test_case_ids.csv")).open(
        encoding="utf-8-sig"
    ) as f:
        ids = [r["case_id"].strip() for r in csv.DictReader(f)]
    actual = {
        p.name
        for p in (root / ("train" if train else "test_inputs")).iterdir()
        if p.is_dir() and (not strict or p.name.startswith("R2-"))
    }
    if (
        not ids
        or (strict and len(ids) != (457 if train else 115))
        or len(set(ids)) != len(ids)
        or set(ids) != actual
    ):
        raise ValueError((len(ids), set(ids) ^ actual))
    return ids


def load_train_ids(participants_dir):
    return _ids(participants_dir, True)


def load_test_ids(participants_dir, strict=True):
    return _ids(participants_dir, False, strict)


def resolve_modality(case_dir, case_id, suffix):
    found = []
    for ext in (".nii", ".nii.gz"):
        p = Path(case_dir) / f"{case_id}_{suffix}{ext}"
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(
                x
                for x in p.iterdir()
                if x.is_file() and x.name.endswith((".nii", ".nii.gz"))
            )
    if len(found) != 1:
        raise FileNotFoundError((case_id, suffix, found))
    return found[0]


def case_files(participants_dir, split, case_id):
    train = split == "train"
    d = Path(participants_dir) / ("train" if train else "test_inputs") / case_id
    return {
        m: resolve_modality(d, case_id, m)
        for m in MODALITIES + (("seg",) if train else ())
    }


def audit_paths(root, strict=True):
    tr, te = _ids(root, True, strict), load_test_ids(root, strict)
    assert not set(tr) & set(te)
    for ids, split in [(tr, "train"), (te, "test")]:
        print(
            split,
            len(ids),
            "nested",
            sum(
                any(p.parent.name != i for p in case_files(root, split, i).values())
                for i in ids
            ),
        )
    return tr, te


def load_nifti(path, is_label=False):
    n = nib.load(path)
    a = n.get_fdata(dtype=np.float32)
    if a.ndim != 3:
        raise ValueError(f"Expected a 3D volume: {path} {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite {path}")
    if is_label:
        if (
            not np.allclose(a, np.rint(a), rtol=0, atol=1e-5)
            or not np.isin(np.rint(a), [0, 1, 2, 3]).all()
        ):
            raise ValueError(f"Invalid labels {path}")
        a = np.rint(a).astype(np.int32)
    return a, n.affine, n.header.copy()


def valid(a):
    return (
        a is not None and np.isfinite(a).all() and abs(np.linalg.det(a[:3, :3])) > 1e-8
    )


def close(a, b):
    return valid(a) and valid(b) and np.allclose(a, b, atol=1e-3, rtol=0)


def overlap(a, b):
    return (
        2
        * np.count_nonzero((a != 0) & (b != 0))
        / max(1, np.count_nonzero(a) + np.count_nonzero(b))
    )


def inspect_affines(case_files, arrays, case_id=None, threshold=0.85):
    cases = {}
    problems = []
    for k, p in case_files.items():
        n = nib.load(p)
        h = n.header
        q, qc = h.get_qform(coded=True)
        s, sc = h.get_sform(coded=True)
        if qc and sc and not close(q, s):
            problems.append(k + " qform/sform disagree")
        if not (qc or sc):
            problems.append(k + " uncoded geometry")
        a = n.affine
        cases[k] = {
            "qform": q,
            "sform": s,
            "qcode": int(qc),
            "scode": int(sc),
            "chosen": "s" if sc else "q" if qc else "fallback",
            "affine": a,
            "det": float(np.linalg.det(a[:3, :3])) if valid(a) else None,
            "axes": nib.aff2axcodes(a) if valid(a) else None,
            "zooms": h.get_zooms(),
        }
    consistent = all(close(d["affine"], cases["t1n"]["affine"]) for d in cases.values())
    if not consistent:
        problems.append("inconsistent affines")
    pairs = {
        a + "-" + b: overlap(arrays[a], arrays[b])
        for a, b in itertools.combinations(MODALITIES, 2)
        if arrays[a].shape == arrays[b].shape
    }
    if not 0 <= threshold <= 1:
        raise ValueError("overlap_warn_threshold must be between 0 and 1")
    case_id = case_id or next(
        p.name
        for p in Path(case_files["t1n"]).parents
        if not p.name.endswith((".nii", ".nii.gz"))
    )
    low = {pair: value for pair, value in pairs.items() if value < threshold}
    for pair, value in low.items():
        problems.append(
            f"{case_id} low foreground overlap {pair}: {value:.4f} < {threshold:.4f}. Review extent and alignment."
        )
    return {
        "overlap_warn_threshold": threshold,
        "low_overlap_pairs": low,
        "cases": cases,
        "consistent": consistent,
        "problems": problems,
        "overlaps": pairs,
    }


def integrity_checks(imgs, seg, affines, info):
    problems = list(info["problems"])
    for k, v in info["cases"].items():
        a = seg if k == "seg" else imgs[k]
        if a.shape != SHAPE:
            problems.append(k + " unexpected shape")
        if not np.allclose(v["zooms"], 1, atol=1e-3):
            problems.append(k + " spacing")
        if not np.isfinite(a).all():
            problems.append(k + " nonfinite")
    if seg is not None and not np.isin(seg, [0, 1, 2, 3]).all():
        problems.append("invalid labels")
    return problems


def canonicalize(imgs, seg, affines, problems=None):
    if problems is None:
        problems = []
    ref = next((k for k in MODALITIES if valid(affines[k])), "none")
    a = affines.get(ref, np.eye(4))
    shape = imgs.get(ref, imgs["t1n"]).shape
    orig = ori.io_orientation(a)
    ras = ori.axcodes2ornt("RAS")
    tr = ori.ornt_transform(orig, ras)
    if ref == "none":
        problems.append("array_order_low_trust")

    def align(k, x):
        b = affines[k]
        if not close(a, b) or x.shape != shape:
            if valid(b) and ref != "none":
                y = np.asarray(
                    resample_from_to(
                        nib.Nifti1Image(x, b), (shape, a), order=0 if k == "seg" else 1
                    ).dataobj
                )
                if k == "seg":
                    good = not x.any() or (
                        y.any()
                        and np.count_nonzero((y != 0) & (imgs[ref] != 0))
                        / np.count_nonzero(y)
                        > 0.95
                        and abs(np.count_nonzero(y) / np.count_nonzero(x) - 1) < 0.05
                    )
                else:
                    good = overlap(y, imgs[ref]) > 0.9
                if good:
                    problems.append(k + " affine_resampled_review")
                    x = y
                else:
                    problems.append(k + " affine_mismatch_low_trust")
            else:
                problems.append(k + " affine_mismatch_low_trust")
        if x.shape != shape:
            raise ValueError("Unusable geometry " + k)
        return ori.apply_orientation(x, tr)

    out = {k: align(k, x) for k, x in imgs.items()}
    label = None if seg is None else align("seg", seg)
    rec = {
        "orig_shape": shape,
        "canonical_shape": out["t1n"].shape,
        "ornt": tr,
        "inv_ornt": ori.ornt_transform(ras, orig),
        "orig_affine": a,
        "orig_axcodes": nib.aff2axcodes(a),
        "affine_source": ref,
        "zooms": nib.affines.voxel_sizes(a)[np.argsort(tr[:, 0])],
    }
    return out, label, rec


def restore_orientation(labels, orig_shape, orient_record):
    a = ori.apply_orientation(labels, np.asarray(orient_record["inv_ornt"]))
    assert a.shape == tuple(orig_shape)
    return np.ascontiguousarray(a)


def zscore_nonzero(vol, eps=1e-6):
    m = vol != 0
    out = np.zeros_like(vol, dtype=np.float32)
    x = vol[m].astype(np.float32)
    if not len(x) or x.std() < eps:
        return out, False
    out[m] = (x - x.mean()) / x.std()
    return out, True


def slices(box):
    return tuple(slice(i, j) for i, j in zip(box[::2], box[1::2]))


def crop_to_bbox(imgs, seg, pad=8):
    mask = np.any(imgs != 0, axis=0)
    # Use image support alone for both validation and test.
    box = []
    for i, n in enumerate(mask.shape):
        v = np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i)))
        box.extend(
            [max(0, int(v[0]) - pad), min(n, int(v[-1]) + pad + 1)]
            if v.size
            else [0, n]
        )
    sl = slices(box)
    return imgs[(...,) + sl], None if seg is None else seg[sl], tuple(box)


def uncrop(labels_cropped, crop_box, out_shape=SHAPE):
    a = np.zeros(out_shape, dtype=labels_cropped.dtype)
    a[slices(crop_box)] = labels_cropped
    return a


def process_case(participants_dir, split, case_id, cfg):
    files = case_files(participants_dir, split, case_id)
    imgs = {}
    aff = {}
    raw_hash = hashlib.sha256()
    for k, p in files.items():
        imgs[k], aff[k], _ = load_nifti(p, k == "seg")
        raw_hash.update(k.encode())
        raw_hash.update(imgs[k].ravel(order="F").view(np.uint8))
        raw_hash.update(aff[k].tobytes())
    seg = imgs.pop("seg", None)
    info = inspect_affines(files, imgs, case_id, cfg.data.overlap_warn_threshold)
    problems = integrity_checks(imgs, seg, aff, info)
    imgs, seg, meta = canonicalize(imgs, seg, aff, problems)
    positive_before_crop = np.count_nonzero(seg) if seg is not None else 0
    raw, seg, box = crop_to_bbox(np.stack(list(imgs.values())), seg, cfg.data.crop_pad)
    if seg is not None and np.count_nonzero(seg) != positive_before_crop:
        raise ValueError("Label lost in crop " + case_id)
    norm, flags = zip(*(zscore_nonzero(x) for x in raw))
    fg = raw != 0
    for k, f in enumerate(flags):
        if not f:
            problems.append(MODALITIES[k] + " unavailable")
    img = np.stack(norm).astype(np.float16)
    if not np.isfinite(img).all():
        raise ValueError(case_id)
    meta.update(
        cache_version=2,
        source_sha256=raw_hash.hexdigest(),
        split=split,
        raw_shape=meta["orig_shape"],
        policy="low_trust"
        if any("low_trust" in p for p in problems)
        else "resampled"
        if any("resampled" in p for p in problems)
        else "shared_grid",
        case_id=case_id,
        crop_box=box,
        availability=list(map(int, flags)),
        problems=problems,
        audit=info,
        nested_source={k: p.parent.name != case_id for k, p in files.items()},
        intensity=[[float(x.min()), float(x.max())] for x in img],
        crop_shape=img.shape[1:],
    )
    return {
        "img": img,
        "seg": None if seg is None else seg.astype(np.uint8),
        "fg": fg,
        "meta": meta,
    }
