"""One more recurrent step. Higher score always means continue first."""

import torch
from torch.nn import functional as F

METHODS = (
    "risk",
    "forecast",
    "margin",
    "entropy",
    "top1",
    "logit_gap",
    "kl",
    "logit_l2",
    "hidden_l2",
    "cosine",
    "pabee",
    "consistency",
)
PHASE = {
    m: (
        2
        if m == "risk"
        else (
            1
            if m in ("kl", "logit_l2", "pabee")
            else 3 if m in ("cosine", "hidden_l2") else 0
        )
    )
    for m in METHODS
}


def fit_consistency(states, samples):
    # Train stability via its complement, the BCE for a disagreement label.
    X = torch.cat(states).float()
    y = torch.cat(
        [(z.argmax(-1) != late.argmax(-1)).float() for z, old, late, gold in samples]
    )
    mu = X.mean(0)
    scale = X.std(0).clamp_min(0.001) * X.size(1) ** 0.5
    X = (X - mu) / scale
    # Fixed hyperparameters, independent of calibration or test accuracy.
    w = torch.zeros(X.size(1), device=X.device)
    b = torch.logit(y.mean().clamp(0.001, 0.999))
    for _ in range(120):
        error = (X @ w + b).sigmoid() - y
        w = w - (3.5 / len(y)) * (X.T @ error + 0.1 * w)
        b = b - 3.5 * error.mean()
    assert torch.isfinite(w).all() and torch.isfinite(b)
    return w / scale, b - mu @ (w / scale)


def external(m, z, old, h, o, clf):
    if m == "top1":
        return -z.softmax(1).amax(1)
    if m == "logit_gap":
        a, b = z.topk(2).values.unbind(1)
        return b - a
    if m == "logit_l2":
        return (z - old).norm(dim=1)
    if m == "kl":
        return (z.softmax(1) * (z.log_softmax(1) - old.log_softmax(1))).sum(1)
    if m == "pabee":
        return (z.argmax(1) != old.argmax(1)).float()
    if m == "cosine":
        return -F.cosine_similarity(h.float(), o.float(), dim=1)
    if m == "hidden_l2":
        return (h.float() - o.float()).norm(dim=1)
    if m == "consistency":
        return h.float() @ clf[0] + clf[1]
    raise ValueError(m)
