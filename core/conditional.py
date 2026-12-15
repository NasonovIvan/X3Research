"""One shared pairwise ranker over observed transitions, trained only on S47."""

import torch


def features(margin, entropy, event, prior):
    # All transformations are label-free within a batch. Features exclude prompt, task and model IDs.
    x = torch.stack((margin, entropy, event, prior), 1)
    center = x.mean(0)
    z = ((x - center) / x.std(0, unbiased=False).clamp_min(0.01)).clamp(-4, 4)
    a, b, c, d = z.unbind(1)
    return torch.cat(
        (
            x,
            z,
            torch.stack(
                (
                    a * b,
                    b * c,
                    a * c,
                    c * d,
                    a * d,
                    b * d,
                    a * a,
                    b * b,
                    c * c,
                    d * d,
                    b * center[0],
                    b * center[1],
                    b * center[2],
                    a * center[2],
                    d * center[2],
                ),
                1,
            ),
        ),
        1,
    )


def inputs(margin, entropy, fix, harm):
    event = fix + harm
    prior = fix / event.clamp_min(1e-10)
    return features(margin, entropy, event, prior)


def evaluate(margin, entropy, fix, harm, weights):
    F = inputs(margin, entropy, fix, harm)
    p = torch.sigmoid(F @ weights[1:] + weights[0])
    common = fix + harm
    return common * p, common * (1 - p), p
