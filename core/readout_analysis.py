"""Exploratory paired accuracy check. No time measurement is available for combined."""

from pathlib import Path
import gzip
import io
import json
from zipfile import ZipFile

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]


def analyse(series):
    src = Path(sys.argv[1])
    labels = json.loads((ROOT / "data/labels.json").read_text())
    groups = json.loads((src / "families.json").read_text())
    tags, batches = sorted(groups), sorted(labels)
    assert len(tags) == 22 and len(batches) == 80
    inner = (Path(sys.argv[2]) / "raw.zip").read_bytes()
    # early, RFR under the original time protocol, direct logit sum, full step, comparator
    scores = np.zeros((22, 80, 96, 5))
    valid = np.zeros((22, 80), bool)
    ids = {}
    comparator = "top1" if series == 64 else "forecast"
    with ZipFile(io.BytesIO(inner)) as raw:
        for i, tag in enumerate(tags):
            tasks = json.loads(gzip.decompress(raw.read(tag + "_trajectory")))["data"][
                "value"
            ]["tasks"]
            for j, b in enumerate(batches):
                v = tasks[b]
                assert ids.setdefault(b, v["ids"]) == v["ids"]
                gold = np.array([labels[b][q]["gold"] for q in v["ids"]])
                early, late, combined = [
                    np.array(v[k]) == gold for k in ("early", "late", "combined")
                ]
                runs = v["runs"][1]
                time = {
                    k: r["early_ms"] + np.r_[0.0, np.cumsum(r["chunk_ms"])]
                    for k, r in runs.items()
                }
                lo = max(t[0] for t in time.values())
                hi = min(t[-1] for t in time.values())
                if lo > hi:
                    continue
                valid[i, j] = True
                cap = np.clip(time["margin"][4], lo, hi)

                def outcome(key):
                    u = np.interp(cap, time[key], np.arange(9))
                    prob = np.zeros(96)
                    prob[runs[key]["order"]] = np.clip(u - np.arange(64) // 8, 0, 1)
                    return (1 - prob) * early + prob * late

                scores[i, j] = np.stack(
                    (early, outcome("risk"), combined, late, outcome(comparator)),
                    axis=-1,
                )
    print("Common support", valid.sum())
    for task in range(4):
        assert (
            len({b.rsplit("_", 1)[0] for b in batches[task * 20 : (task + 1) * 20]})
            == 1
        )
    counts = valid.reshape(22, 4, 20).sum(2).repeat(20, 1)
    assert counts.min() > 0
    values = scores * (100 * 20 / counts)[:, :, None, None]
    avg = values.mean((0, 1, 2))
    if series == 57:
        scores_by_model = values.mean((1, 2))[:, [0, 3, 1]]
        names = {
            "huginn_related": "Huginn related",
            "muon": "Muon",
            "loopus": "LoopUS",
            "ouro": "Ouro",
            "ink": "Inkling",
            "recsmol": "Recursive SmolLM",
            "small": "LaughLM",
        }
        print("Group / count / early / full / RFR / full minus early / RFR minus early")
        for group, name in names.items():
            selected = scores_by_model[[groups[t] == group for t in tags]]
            start, end, rfr = selected.mean(0)
            print(
                name,
                len(selected),
                *(f"{v:.6f}" for v in (start, end, rfr, end - start, rfr - start)),
            )
        no_ink_ouro = scores_by_model[[groups[t] not in ("ink", "ouro") for t in tags]]
        print("Other 17", no_ink_ouro.mean(0))
    print(f"S{series} early / RFR / combined / all / {comparator} (%)", avg.round(5))
    # The same bootstrap question indices for all checkpoints and policies in each batch.
    delta = (values[..., 1] - values[..., 2]).mean(0)
    rng = np.random.default_rng(5709)
    samples = []
    for _ in range(100):
        weights = rng.multinomial(96, np.ones(96) / 96, size=(100, 80))
        samples.extend((weights * delta).mean((1, 2)))
    print(
        "RFR minus combined (pp)",
        delta.mean(),
        "pointwise 95%",
        np.quantile(samples, [0.025, 0.975]),
    )
    print(
        "By task (pp)",
        dict(zip(batches[::20], delta.reshape(4, -1).mean(1).round(4).tolist())),
    )
    print("Share of the summed checkpoint gain from Inkling and Ouro")
    gain = (values[..., 1] - values[..., 4]).mean((1, 2))
    print(
        sum(x for tag, x in zip(tags, gain) if groups[tag] in ("ink", "ouro"))
        / sum(gain)
    )


if __name__ == "__main__":
    analyse(int(Path(sys.argv[1]).name[1:]))
