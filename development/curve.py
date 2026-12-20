"""Linear interpolation between consecutive measured quotas."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

K_FIXED, N, CHUNK, N_CHUNKS = 32, 96, 8, 8


def read(path):
    return json.loads(Path(path).read_bytes())


def candidate(value, numeric):
    if numeric:
        assert (
            isinstance(value, list)
            and len(value) <= 8
            and all(type(i) == int and i >= 0 for i in value)
        )
        return tuple(value)
    assert type(value) == int and value >= 0
    return value


@dataclass
class Outcome:
    answer: np.ndarray
    chosen: np.ndarray
    n: float
    status: str


@dataclass
class Curve:
    early: np.ndarray
    answers: np.ndarray
    chosen: np.ndarray
    times: np.ndarray
    order: tuple
    raw_early: tuple
    raw_late: tuple

    def fixed(self):
        i = K_FIXED // CHUNK
        return Outcome(self.answers[i], self.chosen[i], float(K_FIXED), "supported")

    def at(self, cap):
        times = self.times
        tolerance = 1e-10 * max(1, float(times[-1]), float(cap))
        if cap < times[0] - tolerance:
            return Outcome(None, None, None, "below_early")
        if cap > times[-1] + tolerance:
            return Outcome(None, None, None, "above_measured")
        u = float(np.interp(cap, times, np.arange(len(times))))
        lo = int(u)
        hi = min(lo + 1, len(times) - 1)
        p = u - lo
        return Outcome(
            (1 - p) * self.answers[lo] + p * self.answers[hi],
            (1 - p) * self.chosen[lo] + p * self.chosen[hi],
            CHUNK * u,
            "supported",
        )


def make_curve(rec, correct, numeric):
    e = tuple(candidate(v, numeric) for v in rec["early"])
    late = tuple(candidate(v, numeric) for v in rec["late"])
    order = tuple(rec["order"])
    assert len(e) == N and len(late) == len(order) == CHUNK * N_CHUNKS
    assert len(set(order)) == len(order) and all(
        type(k) == int and 0 <= k < N for k in order
    )
    chunks = np.asarray(rec["chunk_ms"], dtype=float)
    start = float(rec["early_ms"])
    assert (
        chunks.shape == (N_CHUNKS,)
        and np.all(np.isfinite(chunks))
        and np.all(chunks > 0)
    )
    assert np.isfinite(start) and start > 0
    early = np.asarray([correct(i, v) for i, v in enumerate(e)], dtype=float)
    l = np.asarray(
        [correct(i, v) for i, v in zip(order, late, strict=True)], dtype=float
    )
    selected = np.zeros((N_CHUNKS + 1, N), dtype=float)
    outcomes = np.repeat(early[None, :], N_CHUNKS + 1, axis=0)
    for k in range(1, N_CHUNKS + 1):
        ids = list(order[: k * CHUNK])
        selected[k, ids] = 1
        outcomes[k, ids] = l[: k * CHUNK]
    t = start + np.r_[0, np.cumsum(chunks)]
    assert np.all(np.diff(t) > 0)
    return Curve(early, outcomes, selected, t, order, e, late)

import hashlib
class Bootstrap:
    def __init__(self,groupmap,repeats=5000):
        self.packs={}
        same={}
        self.repeats=repeats
        for task,g in groupmap.items():
            group,ix=np.unique(g,return_inverse=True)
            keys=tuple(group.tolist())
            if keys not in same:
                seed=370937+int.from_bytes(hashlib.sha256('\n'.join(keys).encode()).digest()[:4],'big')
                rng=np.random.default_rng(seed)
                same[keys]=rng.multinomial(len(group),np.ones(len(group))/len(group),repeats).astype(float)
            mult=same[keys]
            counts=np.bincount(ix,minlength=len(group))
            self.packs[task]=(ix,mult,mult@counts)

    def simulate(self,task,matrix):
        ix,mult,n=self.packs[task]
        totals=np.zeros((mult.shape[1],matrix.shape[1]))
        np.add.at(totals,ix,matrix)
        assert np.all(n>0)
        return (mult@totals)/n[:,None]
