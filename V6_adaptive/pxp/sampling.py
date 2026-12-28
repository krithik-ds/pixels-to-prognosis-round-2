import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .adapt import probabilities
from .shared import dispatch, extract
from .state5 import digest, write_item


def stage(folder, tmp, meta, check):
    ids = meta["split"]["train"]
    expand = (
        shutil.disk_usage(tmp).free
        > sum(meta["patients"][i]["raw_bytes"] for i in ids) + 3e9
    )

    def verify(worker, cid):
        check()
        path = folder / (cid + ".npz")
        if digest(path) != meta["patients"][cid]["sha"]:
            raise ValueError("Damaged cache " + cid)
        if expand:
            with np.load(path, allow_pickle=False) as z:
                write_item(tmp / cid, z)

    dispatch(ids, 2, verify, check)
    return tmp if expand else folder


def draw(voxels, count, shape, rng):
    if count == 0:
        return None
    return np.asarray(np.unravel_index(voxels[rng.integers(count)], shape))


class Patients(Dataset):
    def __init__(self, folder, meta, cfg):
        self.folder = folder
        self.stats = meta["patients"]
        self.ids = meta["split"]["train"]
        self.cfg = cfg
        self.probs = [probabilities(cfg.train.sample_probs, self.stats[i]) for i in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, pair):
        index, serial = pair
        rng = np.random.default_rng([self.cfg.seed, int(serial)])
        cid = self.ids[index]
        if (self.folder / cid).is_dir():
            x, y, voxels = [
                np.load(
                    self.folder / cid / (k + ".npy"), mmap_mode="r", allow_pickle=False
                )
                for k in ("img", "seg", "voxels")
            ]
        else:
            with np.load(self.folder / (cid + ".npz"), allow_pickle=False) as z:
                x, y, voxels = z["img"], z["seg"], z["voxels"]
        p = np.asarray(self.cfg.train.patch)
        centers = self.stats[cid]["centers"]
        kind = rng.choice(5, p=self.probs[index])
        if kind == 0 and centers:
            center = np.asarray(centers[rng.integers(len(centers))])
        elif kind == 1:
            center = draw(voxels, self.stats[cid]["ET"], y.shape, rng)
        elif kind == 2:
            center = draw(voxels, self.stats[cid]["TC"], y.shape, rng)
        elif kind == 4:
            center = rng.integers(y.shape)
        else:
            center = draw(voxels, len(voxels), y.shape, rng)
        if center is None:
            center = draw(voxels, len(voxels), y.shape, rng)
        if center is None:
            center = np.asarray(y.shape) // 2
        center = np.clip(
            center + rng.integers(-p // 4, p // 4 + 1), 0, np.array(y.shape) - 1
        )
        img = extract(x, center, p)
        seg = extract(y, center, p)
        # Carry one interior voxel per WT component through the same spatial transforms.
        # Bit 2 is internal to the patch loader and is removed before label conversion.
        if centers:
            points = np.asarray(centers) - center + p // 2
            points = points[((points >= 0) & (points < p)).all(axis=1)]
            if len(points):
                idx = tuple(points.T)
                if not np.all(seg[idx] > 0):
                    raise ValueError("Invalid component centre")
                seg[idx] |= 4
        for axis in range(3):
            if rng.random() < 0.5:
                img, seg = np.flip(img, axis + 1), np.flip(seg, axis)
        if rng.random() < 0.5:
            img, seg = img.swapaxes(1, 2), seg.swapaxes(0, 1)
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(
            np.ascontiguousarray(seg)
        )


class Order:
    def __init__(self, n, seed, start):
        self.n = n
        self.seed = seed
        self.start = start

    def __iter__(self):
        epoch, start = divmod(self.start, self.n)
        while True:
            ids = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            for k in range(start, self.n):
                yield ids[k], epoch * self.n + k
            epoch += 1
            start = 0


def loader(folder, meta, cfg, start=0):
    ds = Patients(folder, meta, cfg)
    b = cfg.train.batch_size
    w = cfg.train.workers
    return iter(
        DataLoader(
            ds,
            batch_size=b,
            sampler=Order(len(ds), cfg.seed, start * b),
            num_workers=w,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(cfg.seed),
            **({"prefetch_factor": 1} if w else {}),
        )
    )


def augment(batch, device, seed, attempt, intensity=None):
    x, y = [v.to(device, non_blocking=True) for v in batch]
    x = x.float()
    # Deterministic, per-modality MRI perturbations. Keep zeros outside the image.
    gen = torch.Generator(device=device).manual_seed(seed + attempt)
    shape = (*x.shape[:2], 1, 1, 1)

    def rand():
        return torch.rand(shape, device=device, generator=gen)

    fg = x != 0
    scale, shift = (0.15, 0.07) if intensity is None else torch.as_tensor(
        intensity, device=device, dtype=x.dtype).view(2, 1, 4, 1, 1, 1).unbind(0)
    x = x * (1 + scale * (2 * rand() - 1)) + shift * (2 * rand() - 1)
    x = x + torch.randn(x.shape, device=device, generator=gen) * (0.07 * rand())
    x = x.masked_fill_(~fg, 0)
    anchors = y >= 4
    y = y & 3
    target = torch.stack([y > 0, (y == 1) | (y == 3), y == 3], 1).float()
    return x, target, anchors
