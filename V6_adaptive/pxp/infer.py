from itertools import product

import numpy as np
import torch


def starts(n, p, overlap):
    last = max(n, p) - p
    s = list(range(0, last + 1, max(1, int(p * (1 - overlap)))))
    if s[-1] != last:
        s.append(last)
    return s


def gaussian_weight(patch, sigma):
    w = np.ones(patch, np.float32)
    for axis, p in enumerate(patch):
        shape = [1] * 3
        shape[axis] = p
        w *= np.exp(-0.5 * ((np.arange(p) - (p - 1) / 2) / (sigma * p)) ** 2).reshape(
            shape
        )
    return np.maximum(w, 1e-6)


@torch.inference_mode()
def sliding_window(model, img, cfg, device=None, scores=None):
    model.eval()
    device = torch.device(device or next(model.parameters(), torch.empty(0)).device)
    patch = tuple(getattr(cfg.infer, "patch", cfg.train.patch))
    shape = img.shape[1:]
    padded = tuple(map(max, shape, patch))
    w = gaussian_weight(patch, cfg.infer.gaussian_sigma)
    total = np.zeros((3, *padded), "f")
    den = np.zeros(padded, "f")
    grid = [starts(n, p, cfg.infer.overlap) for n, p in zip(padded, patch)]
    for idx in product(*grid):
        sl = tuple(slice(i, i + p) for i, p in zip(idx, patch))
        tile = np.array(img[(...,) + sl], dtype="f", order="C", copy=True)
        if tile.shape[1:] != patch:
            tile = np.pad(
                tile, [(0, 0)] + [(0, p - n) for n, p in zip(tile.shape[1:], patch)]
            )
        with torch.autocast(
            device.type, enabled=device.type == "cuda", dtype=torch.float16
        ):
            out = model(torch.from_numpy(tile[None]).to(device))
            logits = out["main"]
        if scores is not None and "presence" in out:
            scores.append(float(out["presence"].float().sigmoid().item()))
        total[(...,) + sl] += logits[0].float().sigmoid().cpu().numpy() * w
        den[sl] += w
    if den.min() <= 0 or not np.isfinite(total).all():
        raise ValueError("Invalid window coverage or logits")
    total /= den
    return total[(...,) + tuple(slice(n) for n in shape)]


def predict_volume(model, img, cfg, tta=("id",), presence=None):
    result = np.zeros((3, *img.shape[1:]), "f")
    for name in tta:
        axes = {"id": (), "fx": (1,), "fy": (2,), "fxy": (1, 2)}[name]
        models = model if isinstance(model, list) else [model]
        for member in models:
            scores = [] if presence is not None else None
            result += np.flip(
                sliding_window(member, np.flip(img, axes), cfg, scores=scores), axes
            )
            if scores:
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid presence score")
                presence.append(max(scores))
    return result / (len(tta) * len(models))
