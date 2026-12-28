import numpy as np

HD95_PENALTY_MM = 373.13


def regions_from_labels(seg):
    return {"WT": seg > 0, "TC": (seg == 1) | (seg == 3), "ET": seg == 3}


def dice(pred, gt, eps=1e-6):
    n = np.count_nonzero(pred) + np.count_nonzero(gt)
    return 2 * np.count_nonzero(np.logical_and(pred, gt)) / n if n else 1.0
