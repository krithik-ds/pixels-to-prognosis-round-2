import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure


def summary(rows, volumes, index, seed):
    sizes = np.asarray(volumes)
    edges = np.quantile(sizes, [1 / 3, 2 / 3])
    groups = np.searchsorted(edges, sizes, side="left")
    by_size = {}
    for g, name in enumerate(["small", "medium", "large"]):
        ids = np.flatnonzero(groups == g)
        if not len(ids):
            continue
        by_size[name] = {
            "count": len(ids),
            "min_ml": float(sizes[ids].min() / 1000),
            "max_ml": float(sizes[ids].max() / 1000),
        }
        for label, j in [("base", 0), ("candidate", index)]:
            by_size[name][label] = {
                k: float(np.mean([rows[i][j][k] for i in ids]))
                for k in (
                    "total",
                    "total_pooled",
                    "sensitivity_points",
                    "fp_points",
                    "dice_WT",
                    "dice_TC",
                    "dice_ET",
                )
            }
    dif = np.array([r[index]["total"] - r[0]["total"] for r in rows])
    dist = np.random.default_rng(seed).choice(dif, (10000, len(rows))).mean(1)
    return {
        "by_validation_WT_tertile": by_size,
        "paired_gain": float(dif.mean()),
        "paired_bootstrap_95": np.quantile(dist, [0.025, 0.975]).tolist(),
        "warning": "Scenario only. The validation data were reused for selection. This interval describes validation differences, not leaderboard uncertainty.",
    }


def overlay(path, item, base, alt, cid):
    gt = item["seg"]
    z = int(np.argmax(np.count_nonzero(gt, axis=(0, 1))))
    image = item["img"][3, :, :, z].T.astype(float)
    cmap = ListedColormap(["#f2b947", "#1cc6de", "#f64f7e"])
    fig = Figure(figsize=(12, 4), dpi=110, facecolor="#101929")
    FigureCanvasAgg(fig)
    for ax, title, mask in zip(
        fig.subplots(1, 4),
        ["FLAIR", "Reference", "EMA baseline", "Candidate"],
        [None, gt, base, alt],
    ):
        ax.imshow(image, cmap="gray", origin="lower", vmin=-2, vmax=3)
        if mask is not None:
            sl = mask[:, :, z].T
            ax.imshow(
                np.ma.masked_equal(sl, 0),
                origin="lower",
                cmap=cmap,
                vmin=1,
                vmax=3,
                alpha=0.57,
                interpolation="nearest",
            )
        ax.set_title(title, color="white")
        ax.axis("off")
    fig.suptitle(f"{cid}   |   axial slice {z} in image crop", color="white")
    fig.text(
        0.5,
        0.04,
        "Amber  core      •      Cyan  edema      •      Pink  enhancing",
        ha="center",
        color="white",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(path)
    fig.clear()
