# Repair-First Routing | implementation and replication

The accompanying data directory supports a CPU replay without any model downloads. To rebuild the tabulated results and figures, use scripts/rebuild.py in the full project. This folder adds the model-facing code for the main five-benchmark experiment. No external scheduler, cloud API, credentials or private paths are required. The model-facing entry point is a local adaptation of the measured worker. It has not been re-timed on new hardware.

## CPU checks

Use Python 3.11 and NumPy 2.4.6. Run python -B refit.py from this directory. The script re-estimates each pair of logistic parameters from conditional scores and repair indicators for earlier transitions, holding out each model group in turn. It verifies all 14 coefficient pairs against heads.json at absolute tolerance 1e-8. For the same 9,134 historical transitions, score is the full direction probability and score_no_option is the control probability. The control uses (1 + forecast / instability) / 2 from the historical signed gain and positive total transition score without option evidence. Refit uses identical group exclusions and repair labels in both arms. The historical records cover only checkpoints with observed transitions. Model-level exclusions and coefficients are recorded under sources, platt and no_option for each target group. The file calibration.npz omits unchanged examples because their weight in this fit is zero. The earlier threshold search is described in Appendix A.

## Model inputs

Acquire the datasets from their original providers under their respective terms. No natural-language example text, test keys, pretrained weights or tokenizer files are redistributed here. The manifest contains IDs, prompt hashes and batch assignment. The synthetic training examples are stored as token sequences. calibration_ids.json references natural training examples by ID, order and tokenizer-specific option positions. The three historical seed strings are part of the permutation algorithm. Use UTF-8 and the original source order. The fingerprints cover ordered training, evaluation and warm-up inputs for each of the 11 tokenizers. All were checked before packaging.

Place the following files together in a source directory. Use one JSON object per line for JSONL.

- hellaswag.jsonl uses HellaSwag train with ind, ctx, endings, label.
- social.jsonl uses Social IQa train with context, question, answerA/B/C and the one-based label joined onto each row.
- wino.jsonl uses WinoGrande XL train with sentence, option1, option2 and one-based answer.
- mmlu.jsonl uses the combined MMLU test split, with question, choices, subject and zero-based answer.
- cosmos.csv uses the validation file from https://github.com/wilburOne/cosmosqa/blob/b6eb99cca4e2a51dd28a9a6f562534872d851639/data/valid.csv.
- openbookqa.zip is the OpenBookQA September 2018 distribution containing the Main training split. csqa_train.jsonl is CommonsenseQA train. sciq_test.json is the SciQ test array. piqa_dev.jsonl and piqa_dev-labels.lst are PIQA validation inputs and labels.

See sources.json for file digests. The SHA-256 of the tokenizer JSON must match tokenizer_hash in payload.json. Select the corresponding tokenizer from the model distribution. For each distinct tokenizer, install tokenizers and run

    python -B prepare.py SOURCE_FOLDER TOKENIZER_JSON INPUT_FOLDER

Use one INPUT_FOLDER per tokenizer. The script stops on any fingerprint mismatch. Test labels are excluded from the model inputs. The warm-up uses an unused Cosmos example. Retain the same model variant, dtype, token order and padding.

## GPU reproduction

The measured environment used one NVIDIA H100 80 GB, PyTorch 2.14.1+cu130 and CUDA 13.0. Use the same software versions for the worker. payload.json maps model tags to checkpoint identifiers, configurations, tokenizer digests, expected local weight names and, where available, content hashes or revisions. Tags are also used in data/fresh/checkpoint_scale.csv. Files are loaded locally. Place the original weight shards under the listed relative filenames in a separate WEIGHT_FOLDER per checkpoint. For replication, use thinkingmachines/Inkling-2-Mini at 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c. The public LFS SHA-256 for model-00001-of-00001.safetensors is 65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1. The archived config, weight index, tokenizer hash and weight size agree. The original binary was not retained for a byte comparison. See the upstream notices on the Inkling implementation and LICENSE-Apache-2.0.txt. This package grants no rights to external datasets or weights. Use only checkpoints and datasets you are permitted to use.

    python -B launch.py TAG WEIGHT_FOLDER INPUT_FOLDER RUN_FOLDER

Run once per tag, serially, sharing RUN_FOLDER. The original process checkpointing and distributed export machinery have been removed. tasks.py profiles three repeats, resumes cached states and checks output letters. predict.py implements the forecast, option probe, rank combination and calibrated priority. The final route function dispatches risk (RFR), mix and the internal comparators. gain.py implements nested fitting of DirectGain. rules.py supplies the external score definitions from the initial study. The early readout, Top-1, full continuation and Direct are in tasks.py. A different GPU or execution environment can change latency and ties.

## Scoring and replay

After inference, reconstruct the keys from the same authorized sources, separately from the forward pass.

    python -B keys.py SOURCE_FOLDER RUN_FOLDER
    python -B score.py RUN_FOLDER
    python -B ../data/fresh/replay.py RUN_FOLDER/analysis/observations.npz

The last command writes statistics to the directory containing the numeric file. Use a copy of the complete project to substitute newly measured inputs for a new analysis. The replay in the delivered package uses the original observations. Earlier component and exit-rule samples support numerical replay only. For a continuous coefficient sweep on fresh logits see [the repeat protocol](../../README.md#running-the-follow-up-experiments). The randomized readout control is a mixture of two output decisions. It does not reconstruct missing per-option logits or simulate an intermediate probe coefficient.

## Initial and QuaRTz panel verification

Run python -B experiment/panels.py SOURCE_DIR from the extracted root. Export the Parquet files in data/panel_sources.json to JSON Lines in the original row order, one file per task named mmlu.jsonl, hellaswag.jsonl, social.jsonl, wino.jsonl and quartz.jsonl. Concatenate the three QuaRTz splits for quartz.jsonl, retaining id, question and choices. Other splits use the fields in panels.py. Labels are unnecessary. In data/panel_index.csv, source_id is the zero-based row for MMLU, Social IQa and WinoGrande, ind for HellaSwag and id for QuaRTz. Resolve nonunique ind by the prompt digest. Read option_order as a string of zero-based indices, including leading zeros. The script checks all 100 batches of 96 prompts. Both initial comparisons use the same questions.

## Coverage of the offline replay

* For the 32-slot SRR column of Table 2 and Tables 41–43 run python -B scripts/srr_tables.py from the package root. The stored reference decisions are from the repeat run. See data/srr/README.md for input definitions, bootstrap settings, and the optional refit on CPU.

* Algorithm 1 is verified by scripts/verify_order.py from data/option_scores.npz (F, H and the separately summed T in float32) and saved probabilities in data/component/observations.npz. The three recorded repetitions have the same ordering for RFR. The replay stores one shared prefix per model and batch.
* Figure 1 uses scripts/method_example.py. Figures 2, 3 and 4 use the fresh panel. Figure 5 uses scripts/joint_analysis.py.
* Tables 1 and 19–21 and all but the SRR column of Table 2 use data/fresh. Table 3 describes formatting. Tables 4–18 use the two initial studies in data/component and data/exit, including fixed design and descriptive entries. Table 14 is reported only. The initial arrays omit Direct correctness. Runs 1 and 3 of Table 5, the prediction metrics in Table 12 and the intervals in Table 18 use stored summaries. The CPU checks do not regenerate those statistics from raw trials.
* Tables 22–27 use scripts/analysis_extra.py and scripts/acl_analysis.py. Tables 28–29 use scripts/depth_analysis.py. Tables 30–32 use scripts/joint_analysis.py. Tables 33–35 use scripts/sensitivity_acl.py and the recorded run durations.
* The replay rebuilds generated table bodies, not manually typeset descriptions. It conditions on saved scores and recorded candidate decisions. Development inputs and group-disjoint fits are provided separately in the [root workflow](../../README.md#development-history). The repeat-run coefficient sweep uses the saved correctness indicators at each coefficient. Raw logits are not distributed.
* Tables 36–38 use data/options/tables.py. See data/options/README.md for the dedicated ablation observations and the separate diagnostic summaries.

## Paired option ablation and group sensitivity

From the project root, run these checks on CPU. Keep the software and data trees together.

    python -B experiment/refit.py
    python -B experiment/verify_options.py
    python -B data/options/tables.py
    python -B scripts/leave_groups.py

The main and ablation runs use the same questions. Each comparison uses outcomes and timings from its own run. The two sets of answers are never pooled. The last command builds Table 39 and data/figures/leave_groups.csv from data/fresh and data/options. Each row drops one group at aggregation time, holding calibrators, predictions and the eligible time range fixed. The first three contrasts in each panel are against Top-1, Mix and DirectGain at matched expected time. The final contrast uses the two separate ablation arms at exactly 32 of 96.

Table 40 and data/figures/paired_calibration.csv use the same script and the verified fits from experiment/refit.py. The main and control columns use the same exclusion mask.

For a new H100 run use the prepared inputs described above. For each of the 22 tags, replace the main launch command with the first line below, using a separate output directory shared across ablation tags. Run the final two commands only after the workers finish.

    python -B experiment/launch_options.py TAG WEIGHT_FOLDER INPUT_FOLDER ABLATION_FOLDER
    python -B experiment/keys.py SOURCE_FOLDER ABLATION_FOLDER
    python -B experiment/score_options.py ABLATION_FOLDER

The new results go to ABLATION_FOLDER/analysis. The original measurements remain in data/options. option_predict.py implements the two direction models. option_tasks.py fits the common forecast, computes both rankings and times each prefix. For Inkling and Recursive SmolLM the paired_tasks.py path also reads the answer position separately in both arms using probe_rows.py, option_ink.py and option_external_net.py. These two adapters preserve the original forward computation for the recurrent block. The adaptation for local file I/O was checked statically. Fresh hardware measurements may differ. The scoring program rejects disagreement in per-run order or cached answers. Use an isolated output directory for each replication and keep keys and generated trajectories private.

## Sources and access

access.json lists the model and dataset repositories, license metadata and access references. Model tags match payload.json. Card revisions identify the metadata inspected for documentation. For the actual inputs use file hashes in payload.json, sources.json, data/panel_sources.json and the prompt fingerprints. A dataset mirror's license field alone does not establish rights to underlying items. Check original provider terms, including any inherited restrictions. SciQ is marked CC BY-NC 3.0, QuaRTz CC BY 4.0 and the recurrent Llama checkpoint carries Llama 3.2 terms. For resources marked unspecified, confirm terms with the provider before use. The CPU replay only needs the supplied derived arrays, indices, summaries and code.

For Recursive SmolLM, start with the [Mixture-of-Recursions repository](https://github.com/raymin0223/mixture_of_recursions) and look for the authors’ rec4 middle-cycle checkpoint. Before loading it, verify the names, byte counts and SHA-256 digests of all four files against weights.recsmol.released_files in experiment/access.json. The package excludes the weights. The CPU analysis of saved decisions works offline even if the release changes.
