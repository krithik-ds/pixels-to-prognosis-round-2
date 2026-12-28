"""Round 2, patient-wise scoring on the 1 mm grid."""

import hashlib

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .eval import dice, regions_from_labels

POINTS = {"WT": 20, "TC": 20, "ET": 25}
CONN = ndi.generate_binary_structure(3, 3)


def surface(x):
    return np.argwhere(x ^ ndi.binary_erosion(x))


def distances(p, g):
    if not p.any() or not g.any():
        # Capped distance for scoring only.
        value = 100.0 if p.any() != g.any() else 0.0
        return value, value
    a, b = surface(p), surface(g)
    ab, ba = cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]
    return float(max(np.percentile(ab, 95), np.percentile(ba, 95))), float(
        np.percentile(np.concatenate([ab, ba]), 95)
    )


def lesions(p, g, components=None):
    truth, n = components if components is not None else ndi.label(g, CONN)
    hits = int(np.count_nonzero(np.unique(truth[p])))
    pred, k = ndi.label(p, CONN)
    missed = np.ones(k + 1, bool)
    missed[0] = False
    missed[pred[g]] = False
    fp = float(np.bincount(pred.ravel(), minlength=k + 1)[missed].sum()) / 1000
    return {
        "gt_lesions": n,
        "hit_lesions": hits,
        "fp_ml": fp,
        "sensitivity_points": 10 * hits / n if n else 10.0,
        "fp_points": 10 * max(0.0, 1 - fp / 10),
    }


class Patient:
    """Cache identical region scores only within a single patient."""

    def __init__(self, truth):
        if truth.ndim != 3 or not np.isin(truth, [0, 1, 2, 3]).all():
            raise ValueError("Invalid truth")
        self.truth = regions_from_labels(truth)
        self.components = ndi.label(self.truth["WT"], CONN)
        self.cache = {}

    def score(self, pred):
        if (
            pred.shape != self.truth["WT"].shape
            or not np.isin(pred, [0, 1, 2, 3]).all()
        ):
            raise ValueError("Invalid prediction")
        out = {}
        for name, p in regions_from_labels(pred).items():
            key = (name, hashlib.sha256(np.packbits(p)).digest())
            if key not in self.cache:
                g = self.truth[name]
                d = float(dice(p, g))
                row = {"dice_" + name: d}
                for suffix, h in zip(("", "_pooled"), distances(p, g)):
                    row["capped_hd95_" + name + suffix] = min(100.0, h)
                    row[name + suffix] = POINTS[name] * (
                        0.7 * d + 0.3 * max(0.0, 1 - h / 100)
                    )
                if name == "WT":
                    row.update(lesions(p, g, self.components))
                self.cache[key] = row
            out.update(self.cache[key])
        for suffix in ("", "_pooled"):
            out["total" + suffix] = (
                sum(out[k + suffix] for k in POINTS)
                + out["sensitivity_points"]
                + out["fp_points"]
            )
        return out
