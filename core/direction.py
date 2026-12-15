"""Frozen S37 rule. Operates on candidate logits, with no labels or fitted state."""

import torch


def _gaps(current_top2, previous_at_current_top2, delta):
    if not isinstance(delta, (int, float)) or not delta > 0:
        raise ValueError("delta must be a positive scalar depth difference")
    if current_top2.ndim < 1 or current_top2.shape[-1] != 2:
        raise ValueError("Expected [..., 2] with current winner then runner-up")
    g = current_top2[..., 0].float() - current_top2[..., 1].float()
    if previous_at_current_top2 is None:
        return g, None
    if current_top2.shape != previous_at_current_top2.shape:
        raise ValueError("Previous logits must align with current winner and runner-up")
    prev = (
        previous_at_current_top2[..., 0].float()
        - previous_at_current_top2[..., 1].float()
    )
    return g, (g - prev) / delta


def priority_from_aligned(current_top2, previous_at_current_top2, delta=1):
    """Timing path. With previous=None, return current logit-margin fallback."""
    gap, slope = _gaps(current_top2, previous_at_current_top2, delta)
    return -gap if slope is None else -gap - slope.clamp_max(0)


def from_aligned(current_top2, previous_at_current_top2, delta=1):
    """Score only the same two IDs on consecutive depths, with diagnostics."""
    gap, slope = _gaps(current_top2, previous_at_current_top2, delta)
    if slope is None:
        return dict(
            direction=-gap,
            half_step=-gap,
            logit_margin=-gap,
            gap=gap,
            slope=None,
            projected_gap=gap,
            used_previous=False,
        )
    negative = slope.clamp_max(0)
    return dict(
        direction=-gap - negative,
        half_step=-gap - 0.5 * negative,
        logit_margin=-gap,
        gap=gap,
        slope=slope,
        projected_gap=gap + slope,
        used_previous=True,
    )


def scores(current, previous, valid=None, delta=1):
    """Reference path across common candidate IDs for current and previous depths."""
    if current.ndim < 1 or current.shape[-1] < 2:
        raise ValueError("At least two common candidates are required")
    if previous is not None and current.shape != previous.shape:
        raise ValueError(
            "Current and previous candidates must share the same order and shape"
        )
    z = current
    if valid is not None:
        z = z.masked_fill(~valid, -torch.inf)
    # argmax resolves exact ties in candidate order. Use the same winner as the base exit.
    a = z.argmax(dim=-1, keepdim=True)
    b = z.scatter(-1, a, -torch.inf).argmax(dim=-1, keepdim=True)
    index = torch.cat((a, b), dim=-1)
    first = z.gather(-1, index)
    old = previous.gather(-1, index) if previous is not None else None
    return dict(from_aligned(first, old, delta), top2_ids=index)


def topk(priority, quota=0.30):
    """Select exactly floor(n * quota) for a cell. Score ties follow panel order."""
    if priority.ndim != 1 or not 0 <= quota <= 1:
        raise ValueError("Expected a one-dimensional priority and a quota in [0,1]")
    n = len(priority)
    k = int(n * quota + 1e-10)
    take = torch.argsort(priority, descending=True, stable=True)[:k]
    return torch.zeros(n, dtype=torch.bool, device=priority.device).scatter_(
        0, take, True
    )
