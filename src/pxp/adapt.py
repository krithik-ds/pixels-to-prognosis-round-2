"""Bounded training heuristics. Fit exclusively on the training partition."""
import numpy as np
from .preprocess import MODALITIES

def imbalance(patient):
    # Total variation between uniform lesion draws and uniform WT voxel draws.
    sizes = np.asarray([c['voxels'] for c in patient['audit']['components']], dtype=float)
    if not len(sizes):
        return 0.0
    if np.any(sizes <= 0) or sizes.sum() != patient['WT']:
        raise ValueError('Inconsistent component volumes')
    return float(np.abs(sizes / sizes.sum() - 1 / len(sizes)).sum() / 2)

def probabilities(base, patient):
    # Move at most 10 percentage points from WT to component draws.
    delta = min(base.WT, 0.10 * imbalance(patient))
    return [base.component + delta, base.ET, base.TC, base.WT - delta, base.random]

def fit(cfg, meta):
    rows = [meta['patients'][i] for i in meta['split']['train']]
    scales, offsets = [], []
    for name in MODALITIES:
        q = np.asarray([r['audit']['scans'][name]['normalized_p01_p50_p99'] for r in rows])
        if not np.isfinite(q).all() or (np.diff(q, axis=1)<0).any():
            raise ValueError('Invalid intensity percentiles')
        width = q[:,2] - q[:,0]
        def iqr(x):
            return float(np.percentile(x,75)-np.percentile(x,25))
        scales.append(float(np.clip(iqr(width)/max(float(np.median(width)),1e-6),0.05,0.15)))
        offsets.append(float(np.clip(iqr(q[:,1]),0.02,0.07)))
    cfg.train.intensity = [scales, offsets]
    cfg.train.mean_component_probability = float(np.mean([
        probabilities(cfg.train.sample_probs, r)[0] for r in rows]))
    return cfg
