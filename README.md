# Repair-First Routing

**Which questions deserve one more recurrent step?** A model can correct a mistake or spoil a correct choice. Repair-First Routing (RFR, policy key `risk`) prioritizes likely repairs within a shared time budget. It keeps the same answer readout at depth d or d+1.

## Reproducing the study

| Goal | Entry point | Inputs |
|---|---|---|
| Regenerate tables, intervals and figures on CPU | [paper/scripts/rebuild.py](paper/scripts/rebuild.py) | Bundled anonymous observations |
| Measure new routing decisions and timings | [run_paper.py](run_paper.py) | One CUDA device, weights and original data |
| Run the initial comparisons and development studies | [local.py](local.py) | Local checkpoints and bundled token sequences |

### Main results

The fresh evaluation (S82) covers 22 checkpoints from seven groups. Four tasks contribute 1,920 questions each. Cosmos QA contributes another 1,920 and is reported separately. At equal **expected** GPU time the four-task accuracy is 42.569% for RFR. Each row below gives the RFR difference in percentage points with a paired, pointwise 95% interval conditional on these models.

| Comparator | Accuracy | Difference | Interval |
|---|---:|---:|---:|
| Top-1 confidence | 42.200% | +0.370 | [0.279, 0.460] |
| Forecast | 42.390% | +0.179 | [0.103, 0.255] |
| DirectGain | 42.355% | +0.215 | [0.133, 0.293] |
| Mix | 42.524% | +0.046 | [0.008, 0.084] |

The Top-1 comparison uses 1,756 of 1,760 model–batch pairs on common time support. RFR made fewer repairs and spoiled fewer correct answers. The reduction in damage was larger. The Top-1 gap was +0.264 pp on Cosmos QA and +0.080 pp on QuaRTz (95% interval −0.087 to +0.244). Transfer varies across checkpoints. Direct changes the readout and reached 42.620% on the four-task panel. It is a separate alternative to routing.

At **32 continuations per 96 questions**, the repeat run used for [Signed Rescue Routing](paper/data/srr/README.md) (S95, adapted) yielded 71,951 correct RFR decisions and 71,219 for SRR out of 168,960. The paired gain was +0.433 pp [0.337, 0.532], with 14 wins, one tie and seven losses across checkpoints. SRR latency was not measured. The repeat uses the same questions as S82 and must not be pooled with it. See [fresh results](paper/data/fresh/results.json), [fixed-quota results](paper/data/srr/results.json) and [the paired ablation](paper/data/options/README.md).

### Offline replay

Use a working copy because the replay writes generated tables and figures in place. Python 3.11 and NumPy 2.4.6 were used for the numerical package. No weights are needed.

```bash
(cd paper && python -B scripts/rebuild.py)
```

[The replication guide](paper/experiment/README.md) maps each analysis to its inputs and identifies reported summaries that cannot be rebuilt from individual trials. The [data guide](paper/data/README.md) documents the stored decisions. The optional SRR refit requires PyTorch. The repository does not include raw test logits from the original run.

## Initial method and evidence


[The router](core/predict.py) estimates repair and damage from the early answer state, answer logits and option states. A held-group Platt calibration sets the priority boundary at repair odds of 1.35. The ranking adds the within-batch ranks of signed gain and transition mass, with a penalty of two rank units below the boundary. Sorting uses stable tie handling. The selection quota comes from the time comparison.

The local port uses the original frozen [coefficients](core/coef.json) and [family-disjoint heads](core/heads.json). Each model fits its own calibration components on the same 1,728 examples in `core/train.json`. The two initial comparisons start from these fitted artifacts. The development runs and optional refit are documented below. The test forward path reads pretokenized questions and option positions in `core/prompts.json`. Test answers in `data/labels.json` are used in scoring.

[Study S57](studies/s57/PLAN.md) compares nine component variants. [Study S64](studies/s64/PLAN.md) measures RFR, Forecast and ten [adapted exit rules](core/rules.py) on the same examples in a separate timing pass. Both include 22 checkpoints from seven provenance groups and 1,920 questions each from MMLU test, HellaSwag train, Social IQa train and WinoGrande XL train. These are multiple-choice experiments. The train-split questions may be familiar from pretraining.

### Initial H100 results

| Study | Reference | RFR accuracy | Reference accuracy | Paired gain (pp) | 95% interval (pp) |
|---|---|---:|---:|---:|---:|
| S57 | Forecast | 42.3694% | 42.2429% | +0.126 | +0.050 to +0.203 |
| S64 | Top-1 | 42.3793% | 42.0967% | +0.283 | +0.153 to +0.406 |
| S64 | Probability gap | 42.3793% | 42.0937% | +0.286 | +0.160 to +0.409 |
| S64 | Entropy | 42.3793% | 42.0280% | +0.351 | +0.224 to +0.481 |
| S64 | Forecast | 42.3793% | 42.2245% | +0.155 | +0.079 to +0.231 |

[Full historical contrasts](reference/) include per-model effects. Forecast is an internal baseline. S64 external-rule intervals use Bonferroni correction across ten comparisons, Forecast intervals are pointwise. Question resampling conditions on this checkpoint collection. RFR beat Top-1 on 18 checkpoints, lost on three and tied on one. Excluding Inkling and Ouro leaves a mean +0.079 pp. The S57 advantage over Mix was +0.009 pp (−0.027 to +0.046). The data do not establish that the gate alone explains the full improvement.

Each model has 80 batches of 96 questions. The second of three timed passes is primary. The target is the measured probability-gap time for 32 continuations, clamped to the shared support of all rules. Linear interpolation between timed quotas of 0 to 64 in increments of eight estimates accuracy at equal expected time. The historical runs each retained 1,757 of 1,760 batches. Early processing, ranking and cached continuation are timed. Calibration is recorded separately. A direct combined readout is exploratory and has no matched timing.

## Installation and initial experiments

Use Python 3.11 or 3.12 and a PyTorch build for your machine. The original measurements used one NVIDIA H100 80 GB, PyTorch 2.14.1+cu130 and CUDA 13.0. The dependency ranges below allow other builds. Model execution and timing can change with hardware, drivers and kernels. This standalone port has been reviewed statically. It has not been run end to end.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python local.py list
```

The public checkpoint locations, local filenames, sizes and available SHA-256 digests are in [weights.json](weights.json). Only `fetch` accesses the network. For offline use, put each original file under `weights/<tag>/<name>` or pass the same `--weights /path/to/weights` to both commands. The two projects can share this directory. Huginn and Parcae require deterministic conversion. The loader builds and verifies the converted files when needed. For restricted or unavailable downloads, supply the matching files yourself under the provider's terms.

The replication pin for Inkling is public revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`. The loader checks its SHA-256. The original binary was unavailable for a byte-for-byte historical comparison.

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



## Running the follow-up experiments

The measured worker checks for PyTorch 2.14.1+cu130, CUDA 13.0 and more than 76 GB of device memory. Use one visible H100 for the original timing protocol. The broader dependency ranges in requirements.txt cover the other workflows. The model-facing ports were inspected statically. A fresh GPU run can differ in kernel selection, ties and latency.

1. Fetch weights as above or populate `weights/<tag>/`. The launcher accepts both the downloader's shard names and the names in [payload.json](paper/experiment/payload.json).
2. Follow the [source checklist](paper/experiment/README.md#model-inputs) for `inputs/sources/`. Place the 11 tokenizer JSON files anywhere under `inputs/tokenizers/`. Matching uses SHA-256. Each input is reconstructed in `inputs/prepared/<tokenizer_hash>/`.
3. Run commands from the repository root. Preparation validates prompts, calibration examples and warm-up records. The test forward path receives no answer key. Scoring reconstructs labels separately.

```bash
set -e
python run_paper.py prepare main
python run_paper.py run main
python run_paper.py score main
```

Run one checkpoint with `--models ouro` on prepare and run. Scoring requires all protocol checkpoints. The wrapper runs one checkpoint per process. Use a fresh `--out` for a new experiment, consistently across its dependencies. Running a model again replaces its trajectory. The default destination is `runs/paper/<protocol>/`.

| Protocol | Series | What changes | Prerequisite |
|---|---|---|---|
| main | S82 | Fresh four-task panel and Cosmos QA, three timing passes | Prepared main inputs |
| probe | S86 | Separate extraction of early logits and probe corrections. Stops on endpoint disagreement | Scored main |
| quartz | S87 | 1,920 QuaRTz questions with two options | Prepare quartz separately |
| depth | S88 | Shift both exits by ±1, refit local components, retain group calibration | Scored main, [17 checkpoints and 20 batches](paper/experiment/depth.json) |
| repeat | S89 | Measure all methods together and record logits for the Direct coefficient sweep | Prepared main inputs |
| options | S91–S93 | Paired removal of option evidence, including Inkling and RecSmol recovery | Prepared main inputs |
| diagnostic | S94 | Four fresh processes test attention reproducibility on m055, without labels | Prepared main inputs, run only |
| calibration | S95 | Recompute calibration only, fit adapted SRR on CPU and compare frozen ranks | Scored repeat |

```bash
set -e
for mode in depth repeat options calibration; do
  python run_paper.py run "$mode"
  python run_paper.py score "$mode"
done
python run_paper.py run diagnostic
```

For QuaRTz, export all three splits in the [source manifest](paper/data/panel_sources.json) to `inputs/sources/quartz.jsonl` with id, question, choices (label and text), and answerKey. The frozen selection is checked against prompt and token digests.

```bash
python run_paper.py prepare quartz
python run_paper.py run quartz
python run_paper.py score quartz
```

For Direct use `repeat/analysis/direct_results.json` and `curve.csv`. The 21-point sweep separates held-out coefficient selection from descriptive interpolation at matched damage. The optional S86 diagnostic can be run with `run probe` followed by `score probe` using the same wrapper. Keep local outputs private because they may contain labels, predictions and logits. The new SRR scores and contrasts go to `runs/paper/srr/`.

## Development history

S45, S47 and S49 test successive direction and transition predictors. S50 and S52 introduce and transfer option evidence. S53 is a permutation control and reads the S50 and S52 outputs. S54–S56 study generalization, group calibration and decision rules. Use the same `local.py run` and `score` interface as S57. Run in numeric order with one common output root. The optional [development refit](development/refit.py) reads the four earlier calibration runs. Keep regenerated parameters separate from the frozen heads used for evaluation.

```bash
set -e
for study in 45 47 49 50 52 53 54 55 56; do
  python local.py run --study "$study" --models all
  python local.py score --study "$study"
done
python development/refit.py runs/s56
python studies/s56/analysis/calibration.py runs/s56
python development/risk_fit.py runs/s56
```

See [NOTICE.md](NOTICE.md) and [source access notes](paper/experiment/README.md#sources-and-access) for dataset, weight and third-party code terms.
