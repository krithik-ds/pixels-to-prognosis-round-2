import numpy as np
from scipy import ndimage as ndi


def assert_nesting(wt, tc, et):
    assert not (et & ~tc).any() and not (tc & ~wt).any()


def labels_from_masks(wt, tc, et):
    assert_nesting(wt, tc, et)
    out = np.zeros(wt.shape, np.uint8)
    out[wt] = 2
    out[tc] = 1
    out[et] = 3
    return out


def prune(mask, confidence, relative):
    # Only remove weak satellites much smaller than the largest focus.
    components, n = ndi.label(mask, ndi.generate_binary_structure(3, 3))
    if n < 2:
        return mask
    size = np.bincount(components.ravel())[1:]
    peaks = ndi.maximum(confidence, components, index=np.arange(1, n + 1))
    keep = (size >= relative * size.max()) | (peaks >= np.median(confidence[mask]))
    return np.r_[False, keep][components]
