"""Fit decisions exclusively on held-out training patients."""

import numpy as np
from scipy import ndimage as ndi

from .postprocess import labels_from_masks, prune
from .score85 import CONN


def decode(prob, thresholds, filter_weak):
    wt, tc, et = [p >= t for p, t in zip(prob, thresholds)]
    if filter_weak:
        cc, n = ndi.label(wt, CONN)
        if n > 1:
            sizes = np.bincount(cc.ravel())[1:]
            # Preserve dominant and confident satellites. Threshold follows case sizes.
            relative = float(np.sqrt(np.median(sizes) / sizes.max()))
            wt = prune(wt, np.maximum.reduce(prob), relative)
    tc &= wt
    et &= tc
    return labels_from_masks(wt, tc, et)
