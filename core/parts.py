"""Resume only whole, fully timed batches from this exact run."""

import gzip
import json
import runtime


def restore(tag):
    seal = runtime.SEAL + runtime.MODEL_HASH
    folder = runtime.OUT / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = {}
    for path in folder.glob(tag + "__*.gz"):
        row = json.loads(gzip.decompress(path.read_bytes()))
        assert row["seal"] == seal and row["tag"] == tag
        assert path.name == tag + "__" + row["task"] + ".gz"
        tasks[row["task"]] = row["record"]
    return seal, folder, tasks


def save(tag, task, record, seal, folder):
    path = folder / (tag + "__" + task + ".gz")
    data = json.dumps(
        dict(tag=tag, task=task, record=record, seal=seal), allow_nan=False
    )
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(data.encode(), mtime=0))
    tmp.replace(path)
