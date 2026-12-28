import torch
import torch.nn.functional as F

from .config import REGIONS


def weights(x, w):
    if hasattr(w, "WT"):
        w = [getattr(w, k) for k in REGIONS]
    if isinstance(w, dict):
        w = [w[k] for k in REGIONS]
    return torch.as_tensor(w, device=x.device, dtype=torch.float32)


def batch_soft_dice(logits, target, region_w, eps=1.0, prob=None):
    p = logits.float().sigmoid() if prob is None else prob
    y = target.float()
    axes = (0, 2, 3, 4)
    n = y.sum(axes)
    d = (2 * (p * y).sum(axes) + eps) / (p.sum(axes) + n + eps)
    w = weights(p, region_w) * (n > 0)
    stats = {f"dice_{k}": v.detach() for k, v in zip(REGIONS, d)}
    stats.update({f"skip_{k}": v for k, v in zip(REGIONS, n == 0)})
    return ((1 - d) * w).sum() / w.sum().clamp_min(1e-8), stats


def boundary_band(gt, k=3):
    return F.max_pool3d(gt, k, 1, k // 2) + F.max_pool3d(-gt, k, 1, k // 2)


def boundary_bce(logits, target, region_w, lam=0.0):
    loss = F.binary_cross_entropy_with_logits(
        logits.float(), target.float(), reduction="none"
    )
    if lam:
        loss = loss * (1 + lam * boundary_band(target.float()))
    return (loss.mean((0, 2, 3, 4)) * weights(loss, region_w)).sum()


def nesting_penalty(p):
    return ((p[:, 1] - p[:, 0]).relu() + (p[:, 2] - p[:, 1]).relu()).mean()


def ds_loss(outputs, target, cfg):
    w = cfg.loss.region_weights
    total = target.new_zeros(())
    for z in outputs:
        y = F.max_pool3d(target.float(), 2, 2)
        total = (
            total
            + batch_soft_dice(z, y, w)[0]
            + boundary_bce(z, y, w, cfg.loss.boundary_bce_lambda)
        )
    return total


def surface_loss(prob, truth):
    # Half-resolution soft boundary overlap, ignoring absent target regions.
    a, b = [boundary_band(F.max_pool3d(v, 2, 2)) for v in (prob, truth)]
    axes = (2, 3, 4)
    valid = (b.sum(axes) > 0).float()
    overlap = (2 * (a * b).sum(axes) + 1) / ((a.square() + b.square()).sum(axes) + 1)
    return ((1 - overlap) * valid).sum() / valid.sum().clamp_min(1)


def component_loss(logits, anchors):
    # Positive focal loss on WT centres. Average within patient first.
    z = logits[:, 0].float()
    loss = F.softplus(-z) * torch.sigmoid(-z).square()
    count = anchors.sum((1, 2, 3))
    patient = (loss * anchors).sum((1, 2, 3)) / count.clamp_min(1)
    return patient.sum() / (count > 0).sum().clamp_min(1)


def total_loss(out, target, cfg, anchors):
    with torch.autocast(target.device.type, enabled=False):
        x = out["main"].float()
        y = target.float()
        w = cfg.loss.region_weights
        prob = x.sigmoid()
        d, log = batch_soft_dice(x, y, w, prob=prob)
        b = boundary_bce(x, y, w, cfg.loss.boundary_bce_lambda)
        n = nesting_penalty(prob)
        s = ds_loss(out["ds"], y, cfg)
        loss = d + b + cfg.model.lambda_nest * n + cfg.model.deep_supervision[1] * s
        surface = surface_loss(prob, y)
        presence = F.binary_cross_entropy_with_logits(
            out["presence"].float(), y[:, 2].amax((1, 2, 3))
        )
        loss = (
            loss
            + cfg.loss.surface_weight * surface
            + cfg.loss.presence_weight * presence
        )
        component = component_loss(x, anchors)
        loss = loss + cfg.loss.component_weight * component
        log.update(
            component=component.detach(),
            presence=presence.detach(),
            surface=surface.detach(),
            loss=loss.detach(),
            dice_loss=d.detach(),
            bce=b.detach(),
            nest=n.detach(),
            ds=s.detach(),
        )
        return loss, log
