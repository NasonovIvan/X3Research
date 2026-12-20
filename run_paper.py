"""Serial orchestration of the local paper protocols. All paths are local."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "paper/experiment"
SRR = ROOT / "paper/data/srr"
MODELS = json.loads((EXP / "payload.json").read_bytes())["models"]
DEPTH = json.loads((EXP / "depth.json").read_bytes())["tags"]
PROTOCOLS = ("main", "probe", "quartz", "depth", "repeat", "options", "diagnostic", "calibration")


def call(script, *args):
    print(script.name, *args, flush=True)
    subprocess.run([sys.executable, "-B", script, *args], check=True)


def prepare(args, hashes):
    available = {}
    for path in sorted(args.tokenizers.rglob("*.json")):
        with path.open("rb") as stream:
            available[hashlib.file_digest(stream, "sha256").hexdigest()] = path
    missing = hashes - set(available)
    if missing:
        raise SystemExit(f"Tokenizer JSON missing for {sorted(missing)}")
    for h in sorted(hashes):
        base = args.inputs / h
        call(EXP / "prepare.py", args.sources, available[h], base)
        if args.protocol == "quartz":
            call(EXP / "quartz.py", args.sources / "quartz.jsonl",
                 available[h], base, args.inputs / "quartz" / h)


def score(args, folder):
    mode = args.protocol
    if mode in ("main", "repeat", "options"):
        call(EXP / "keys.py", args.sources, folder)
    if mode == "options":
        call(EXP / "score_options.py", folder)
    elif mode == "main":
        call(EXP / "score.py", folder)
    elif mode == "quartz":
        (folder / "gold.json").write_bytes((args.inputs / "quartz/gold.json").read_bytes())
        call(EXP / "followup_score.py", folder)
    elif mode in ("depth", "probe"):
        call(EXP / "followup_score.py", folder, args.out / "main")
    elif mode == "repeat":
        call(EXP / "followup_score.py", folder)
    elif mode == "calibration":
        dest = args.out / "srr"
        call(EXP / "build_srr.py", args.out / "repeat", folder, args.inputs, dest)
        call(SRR / "srr.py", dest)
        call(SRR / "replay.py", dest)
    else:
        raise SystemExit("The diagnostic writes changes.json during the run.")
    if mode in ("main", "repeat"):
        call(ROOT / "paper/data/fresh/replay.py", folder / "analysis/observations.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "score"))
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS))
    for key, default in [("inputs", "inputs/prepared"), ("sources", "inputs/sources"),
                         ("tokenizers", "inputs/tokenizers"), ("weights", "weights"),
                         ("out", "runs/paper")]:
        parser.add_argument("--" + key, type=Path, default=ROOT / default)
    args = parser.parse_args()
    mode = args.protocol
    cohort = DEPTH if mode == "depth" else ["m055"] if mode == "diagnostic" else sorted(MODELS)
    tags = args.models or cohort
    if len(set(tags)) != len(tags) or not set(tags).issubset(cohort):
        parser.error(f"Choose distinct checkpoints from {cohort}")
    dest = args.out / mode
    if args.action == "prepare":
        prepare(args, {MODELS[t]["tokenizer_hash"] for t in tags})
    elif args.action == "score":
        if args.models:
            parser.error("Score the entire cohort without --models.")
        score(args, dest)
    else:
        for tag in tags:
            base = args.inputs / "quartz" if mode == "quartz" else args.inputs
            paths = [args.weights / tag, base / MODELS[tag]["tokenizer_hash"], dest]
            if mode == "diagnostic":
                call(EXP / "diagnostic.py", *paths)
            elif mode in ("main", "options"):
                entry = "launch.py" if mode == "main" else "launch_options.py"
                call(EXP / entry, tag, *paths)
            else:
                call(EXP / "followup.py", mode, tag, *paths)


if __name__ == "__main__":
    main()
