"""Matched time analysis. All accuracy differences in percentage points."""

from report import R, S, H, load, np, json, METHODS, base

import math, importlib.util, csv
from collections import Counter

B = 10000
PRIMARY = ["risk-" + m for m in METHODS if m != "risk"]
SECONDARY = []


def sign(x):
    a, b = int(sum(x > 1e-9)), int(sum(x < -1e-9))
    n = a + b
    return dict(
        counts=[a, b, len(x) - n],
        p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n),
    )


def ci(x, tests=1):
    return np.quantile(x, [0.025 / tests, 1 - 0.025 / tests]).tolist()


def timed(cells, rep=1, mode="common", quota=32):
    rows = {}
    skipped = []
    shifted = 0
    for c in cells:
        curves = c["runs"][rep]
        v = curves["margin"].times[quota // 8]
        if mode == "pair":
            v = curves["forecast"].times[4]
            curves = {m: curves[m] for m in ["forecast", "risk"]}
        if mode == "common":
            left = max(x.times[0] for x in curves.values())
            right = min(x.times[-1] for x in curves.values())
            if left > right:
                skipped.append([c["tag"], c["task"]])
                continue
            u = np.clip(v, left, right)
            shifted += int(u != v)
            v = u
        opts = {m: x.fixed() if mode == "fixed" else x.at(v) for m, x in curves.items()}
        if any(x.status != "supported" for x in opts.values()):
            skipped.append([c["tag"], c["task"]])
            continue
        rows[c["tag"], c["task"]] = (c, opts, v)
    return rows, skipped, shifted


def run(cells, rep=1, mode="common", keys=PRIMARY, seed=5709, heavy=False, quota=32):
    panels = sorted(set(x["task"] for x in cells))
    tasks = sorted(set(t.rsplit("_", 1)[0] for t in panels))
    J = len(panels) // len(tasks)
    assert len(panels) == len(tasks) * J
    rows, skipped, shifted = timed(cells, rep, mode, quota)
    fam = {x["tag"]: x["family"] for x in cells}
    count = Counter((k, t.rsplit("_", 1)[0]) for k, t in rows)
    tags = sorted(k for k in fam if all(count[k, t] for t in tasks))
    full = [i for i, k in enumerate(tags) if all((k, p) in rows for p in panels)]
    names = sorted({fam[k] for k in tags})
    family = np.array([[fam[k] == f for k in tags] for f in names], float)
    grp = family / family.sum(1, keepdims=True)
    mask = np.array(
        [
            [J / count[k, p.rsplit("_", 1)[0]] if (k, p) in rows else 0 for p in panels]
            for k in tags
        ]
    )

    def matrix(m):
        return (
            np.array(
                [
                    [
                        rows[k, p][1][m].answer if (k, p) in rows else np.zeros(96)
                        for p in panels
                    ]
                    for k in tags
                ]
            )
            * mask[:, :, None]
        )

    methods = sorted({m for key in keys for m in key.split("-")})
    A = {m: matrix(m) * 100 for m in methods}
    rng = np.random.default_rng(seed)
    if heavy:
        W = rng.multinomial(96, np.ones(96) / 96, size=(B, len(panels))).reshape(
            B, -1
        ) / (96 * len(panels))
        gw = (
            rng.multinomial(len(names), np.ones(len(names)) / len(names), size=B)
            @ family
        )
        gw /= gw.sum(1, keepdims=True)
    out = dict(
        used=len(rows),
        skipped=skipped,
        shifted=shifted,
        full=[tags[i] for i in full],
        excluded=sorted(set(fam) - set(tags)),
        accuracy={m: float(v.mean()) for m, v in A.items()},
        mean_n={
            m: float(np.mean([o[m].n for c, o, v in rows.values()])) for m in methods
        },
        avg_cap_ms=(
            None
            if mode == "fixed"
            else float(np.mean([v for c, o, v in rows.values()]))
        ),
        tests={},
    )
    boot = {}
    for key in keys:
        a, b = key.split("-")
        d = (A[a] - A[b]).reshape(len(tags), -1)
        x = d.mean(1)
        avg = x.mean()
        g = grp @ x
        vals = dict(
            mean=avg,
            median=np.median(x),
            **sign(x),
            equal_group=g.mean(),
            groups=dict(zip(names, g)),
            leave_out={f: x[family[i] == 0].mean() for i, f in enumerate(names)},
            complete=dict(mean=x[full].mean() if full else None, **sign(x[full])),
            tags=dict(zip(tags, x)),
            tasks=dict(zip(tasks, d.reshape(len(x), len(tasks), -1).mean((0, 2)))),
        )
        if heavy:
            z = W @ d.T
            boot[key] = z
            vals.update(
                ci95=ci(z.mean(1)),
                simultaneous=ci(z.mean(1), 10),
                group_ci95=ci((z @ grp.T).mean(1)),
                joint95=ci((z * gw).sum(1)),
                noink95=ci(z[:, np.array(tags) != "ink"].mean(1)),
                per_ci={k: ci(z[:, i]) for i, k in enumerate(tags)},
                per_adjusted={k: ci(z[:, i], len(tags)) for i, k in enumerate(tags)},
            )
            keep = np.array([fam[t] not in ("ink", "ouro") for t in tags])
            vals.update(other17=x[keep].mean(), other17ci=ci(z[:, keep].mean(1)))
            if key in PRIMARY + SECONDARY:
                # Budget accounting and observed repairs/damage selected, per 100 questions.
                breakdown = {}
                for m in (a, b):
                    breakdown[m] = {}
                    for attr in ("fix", "harm"):
                        value = 0.0
                        for i, k in enumerate(tags):
                            for j, p in enumerate(panels):
                                if (k, p) not in rows:
                                    continue
                                c, o, _ = rows[k, p]
                                value += mask[i, j] * np.mean(o[m].chosen * c[attr])
                        breakdown[m][attr] = value * 100 / (len(tags) * len(panels))
                vals["parts"] = breakdown
        out["tests"][key] = vals
    return out, boot


from collections import defaultdict


def intervals(tagseries, fams):
    tags = sorted(tagseries)
    x = np.stack([tagseries[k] for k in tags])
    y = x.mean(0)
    names = sorted({fams[t] for t in tags})
    family = np.array([[fams[k] == f for k in tags] for f in names], float)
    rng = np.random.default_rng(591)
    gw = (
        rng.multinomial(len(names), np.ones(len(names)) / len(names), size=len(y) - 1)
        @ family
    )
    gw /= gw.sum(1, keepdims=True)
    noink = x[np.array(tags) != "ink"].mean(0)
    return dict(
        mean=y[0],
        ci2=ci(y[1:], 2),
        ci95=ci(y[1:]),
        joint95=ci((x[:, 1:].T * gw).sum(1)),
        noink=noink[0],
        noink95=ci(noink[1:]),
        **sign(x[:, 0]),
        tags=dict(zip(tags, x[:, 0])),
        leave_out={f: x[family[i] == 0, 0].mean() for i, f in enumerate(names)},
    )


def panel_boot(cells, keys):
    rows, _, _ = timed(cells)
    tags = sorted(set(k for k, t in rows))
    tasks = sorted(set(t for k, t in rows))
    tags = [k for k in tags if all((k, t) in rows for t in tasks)]
    if not tags:
        return {}
    rng = np.random.default_rng(569)
    J = len(tasks) // 4
    w = rng.multinomial(J, [1 / J] * J, size=(B, 4)).reshape(B, -1) / len(tasks)
    out = {}
    for k in keys:
        a, b = k.split("-")
        arr = np.array(
            [
                np.mean(
                    [
                        100
                        * (rows[tag, t][1][a].answer - rows[tag, t][1][b].answer).mean()
                        for tag in tags
                    ]
                )
                for t in tasks
            ]
        )
        out[k] = dict(mean=arr.mean(), ci95=ci(w @ arr), n=len(tags))
    return out
