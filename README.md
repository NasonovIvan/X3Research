# Repair-First Routing

**Which questions deserve one more recurrent step?** A model can correct a mistake or spoil a correct choice. Repair-First Routing (RFR, policy key `risk`) prioritizes likely repairs within a shared time budget. It keeps the same answer readout at depth d or d+1.

## Method and evidence

[The router](core/predict.py) estimates repair and damage from the early answer state, answer logits and option states. A held-group Platt calibration sets the priority boundary at repair odds of 1.35. The ranking adds the within-batch ranks of signed gain and transition mass, with a penalty of two rank units below the boundary. Sorting uses stable tie handling. The selection quota comes from the time comparison.

The local port uses the original frozen [coefficients](core/coef.json) and [family-disjoint heads](core/heads.json). Each model fits its own calibration components on the same 1,728 examples in `core/train.json`. Earlier development runs that produced the frozen heads and threshold are outside this release. The experiments start from those fitted artifacts. The test forward path reads pretokenized questions and option positions in `core/prompts.json`. Test answers in `data/labels.json` are used in scoring.

[Study S57](studies/s57/PLAN.md) compares nine component variants. [Study S64](studies/s64/PLAN.md) measures RFR, Forecast and ten [adapted exit rules](core/rules.py) on the same examples in a separate timing pass. Both include 22 checkpoints from seven provenance groups and 1,920 questions each from MMLU test, HellaSwag train, Social IQa train and WinoGrande XL train. These are multiple-choice experiments. The train-split questions may be familiar from pretraining.

### Recorded H100 results

| Study | Reference | RFR accuracy | Reference accuracy | Paired gain (pp) | 95% interval (pp) |
|---|---|---:|---:|---:|---:|
| S57 | Forecast | 42.3694% | 42.2429% | +0.126 | +0.050 to +0.203 |
| S64 | Top-1 | 42.3793% | 42.0967% | +0.283 | +0.153 to +0.406 |
| S64 | Probability gap | 42.3793% | 42.0937% | +0.286 | +0.160 to +0.409 |
| S64 | Entropy | 42.3793% | 42.0280% | +0.351 | +0.224 to +0.481 |
| S64 | Forecast | 42.3793% | 42.2245% | +0.155 | +0.079 to +0.231 |

[Full historical contrasts](reference/) include per-model effects. Forecast is an internal baseline. S64 external-rule intervals use Bonferroni correction across ten comparisons, Forecast intervals are pointwise. Question resampling conditions on this checkpoint collection. RFR beat Top-1 on 18 checkpoints, lost on three and tied on one. Excluding Inkling and Ouro leaves a mean +0.079 pp. The S57 advantage over Mix was +0.009 pp (−0.027 to +0.046). The data do not establish that the gate alone explains the full improvement.

Each model has 80 batches of 96 questions. The second of three timed passes is primary. The target is the measured probability-gap time for 32 continuations, clamped to the shared support of all rules. Linear interpolation between timed quotas of 0 to 64 in increments of eight estimates accuracy at equal expected time. The historical runs each retained 1,757 of 1,760 batches. Early processing, ranking and cached continuation are timed. Calibration is recorded separately. A direct combined readout is exploratory and has no matched timing.

## Standalone execution

Use Python 3.11 or 3.12 and a PyTorch build for your machine. The original measurements used one NVIDIA H100 80 GB, PyTorch 2.14.1+cu130 and CUDA 13.0. The dependency ranges below allow other builds. Model execution and timing can change with hardware, drivers and kernels. This standalone port has been reviewed statically. It has not been run end to end.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python local.py list
```

The public checkpoint locations, local filenames, sizes and available SHA-256 digests are in [weights.json](weights.json). Only `fetch` accesses the network. For offline use, put each original file under `weights/<tag>/<name>` or pass the same `--weights /path/to/weights` to both commands. The two projects can share this directory. Huginn and Parcae require deterministic conversion. The loader builds and verifies the converted files when needed. For restricted or unavailable downloads, supply the matching files yourself under the provider's terms.

Inkling is the one exception to historical SHA-256 verification. Its original manifest records the file size but lacks a public immutable revision and digest. The download points at the public main branch. Check the provenance of that file before comparing results. New runs record the digest of every loaded file.

Run one model first if storage is limited. The full download is large and includes multi-shard checkpoints. Commands below run models sequentially. `--device cpu` selects a CPU path for development if the installed PyTorch build supports the required operations and dtypes. It is untested and can be very slow. Use a single visible CUDA device for the paper protocol. Do not mix devices or environments within a run.

```bash
python local.py fetch --models ouro
python local.py run --study 57 --models ouro --device cuda
```

For both studies on a dedicated machine, keep other GPU workloads idle during the timing passes.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python local.py fetch --models all
for study in 57 64; do
  python local.py run --study "$study" --models all --device cuda || exit 1
  python local.py score --study "$study" || exit 1
done
```

`run` saves completed batches in `runs/sNN/parts/` and complete per-model results in `runs/sNN/checkpoints/`. Repeat a command to resume. Use a fresh `--out` directory if you change the software, device or protocol, and pass the same directory to scoring. For publication-quality timings use one uninterrupted pass per study. Timing noise can change the shared support and the measured gain.

`score` requires all 22 trajectories. It creates `raw.zip`, `comparison.txt` and `results.json` in the study output directory. Inspect `primary.accuracy`, `primary.tests`, `primary.skipped` and `primary.shifted`. The `fixed` field is the equal-quota sensitivity analysis. The direct readout comparison is printed in `comparison.txt`. S64 also writes `models.csv` and `REPORT64.md`. Reference results are never used as scoring inputs.

See [NOTICE.md](NOTICE.md) for model, data and third-party code terms.
