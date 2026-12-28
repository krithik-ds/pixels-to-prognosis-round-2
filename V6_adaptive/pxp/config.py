import json
import random
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import yaml

REGIONS = ("WT", "TC", "ET")


def namespace(d):
    if isinstance(d, dict):
        return NS(**{k: namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return list(map(namespace, d))
    return d


def plain(o):
    if isinstance(o, NS):
        return {k: plain(v) for k, v in vars(o).items() if k != "_raw"}
    if isinstance(o, (list, tuple)):
        return list(map(plain, o))
    return o


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x),
        )
    )
    tmp.replace(path)


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path=DEFAULT_CONFIG):
    raw = yaml.safe_load(Path(path).read_text())
    c = namespace(raw)
    c._raw = raw
    for key in ("lr", "lr_min", "weight_decay", "grad_clip", "warmup_frac"):
        setattr(c.train, key, float(getattr(c.train, key)))
    fields = (c.model.channels, c.train.patch, c.train.batch_size)
    if any(v is not None for v in fields) and (
        any(v is None for v in fields)
        or len(c.model.channels) not in (4, 5)
        or len(c.train.patch) != 3
        or len(set(c.train.patch)) != 1
        or any(p < 32 or p % 16 for p in c.train.patch)
        or c.train.batch_size < 1
    ):
        raise ValueError("Invalid encoder size, patch or batch")
    for obj in (c.loss.region_weights, c.train.sample_probs):
        assert np.isclose(sum(vars(obj).values()), 1)
    return c


def save_resolved_config(cfg, path):
    path = Path(path)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(plain(cfg), sort_keys=False))
    tmp.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
