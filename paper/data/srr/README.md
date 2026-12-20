# Signed Rescue Routing on adjacent exits

We adapt Wang et al., [Signed Rescue Routing](https://arxiv.org/abs/2609.07786v1), Sections 4–6. See the 32-slot column in Table 2 and Tables 41–43 in Appendix J. In their main experiment, Wang et al. route between two models and sample calibration data from each target task. They also report leave-one-task-out transfer in Table 4. Here both exits belong to one model. Only local calibration was recomputed on the accelerator. The evaluation reuses the second repetition of the repeat run in Appendix H.1, including the original question order, model depths, and both predictions. These questions also occur in the main test. Do not pool the runs. We have no latency measurements for SRR.

## Fixed-decision replay

Extract both submission archives into one directory, or use the complete project. Work in a copy. Python 3.11 and NumPy 2.4.6 suffice. From the project root run

    python -B scripts/rebuild.py

For just this comparison, with the original Table 2 columns already generated, run

    python -B scripts/srr_tables.py

The second command checks the input digests, aligns the reference ranks, early and late outcomes, model groups and tasks with data/joint/repeat/observations.npz, reruns the bootstrap and verifies every count by sorting independently. It writes results.json, eight CSV files and four TeX fragments. The original columns in Table 2 come from the earlier timed experiment. The additional column uses the fixed quota.

To reproduce only the statistics, change to data/srr and run

    python -B replay.py
    python -B validate_replay.py

Results use the unrounded difference of correct counts. The main four-task contrast is (71,951 − 71,219) / 168,960 × 100 = 0.433239 percentage points. Rounding the two accuracies first can change the last displayed digit. On Cosmos QA, the corresponding calculation is (16,074 − 15,648) / 42,240 × 100. The first panel is A, the second is B1. Counts refer to model–question pairs.

## Optional refit on CPU

In a separate copy of data/srr, with PyTorch 2.15.0, NumPy 2.4.6 and Python 3.11, run

    python -B srr.py
    python -B replay.py
    python -B validate_replay.py

The first command replaces frozen.npz and frozen.json. The reference checksums belong to the original files. The refit reads calibration.npz and test_inputs.npz only. This distribution starts from derived numeric features. The features() function documents the transformation from valid option logits. Raw logits, prompts, keys, question IDs and weights are excluded. The code used a single CPU thread and float32. Different numerical libraries may change rankings. Check the arrays directly before comparing aggregate values.

* calibration.npz contains numeric and category matrices for 22 models × 1,728 examples and signed outcome targets (+1 repair, −1 damage, 0 otherwise). Each of the three panels contains six batches of 96 in the order chain, CommonsenseQA, cycle, OpenBookQA, PIQA and SciQ.
* test_inputs.npz contains the same two feature matrices for 22 models × 9,600 questions. The numeric columns are the leading probability, the top-two margin, entropy in nats, unpadded length in tokens, and population standard deviations of probabilities and log probabilities over valid options. The remaining columns encode the leading letter (A–E) and the six local tasks. None of the five evaluation tasks appears in local training, so its task indicators are all zero. Standardization uses only the training subset of each fold.
* frozen.npz stores scores and zero-based ranks for seeds 42, 17, 73, 101 and 2026 in model, batch, question order for each seed. Ties follow input order. The model-specific epoch selected at seed 42 is reused for every seed. frozen.json stores the validation results, training configuration and array digests.
* observations.npz stores the model and group names, task, correctness at d and d+1, and ranks of RFR, Mix, DirectGain and Top-1 in that order. Each model sees the same 100 batches of 96. Calibration and evaluation arrays use the same model order. The SRR scorer has no access to the evaluation outcomes.

## Interpretation

All five routers choose exactly 32 questions per batch for the main comparison here. Early and Full use zero and 96. The original primary comparison in Table 1 matches expected inference time. RFR uses historical calibration across other model groups in addition to the local labels shared with Mix and SRR. The contrast between Mix and SRR controls for local sample size. Neither comparison isolates the option features. The separate paired ablation in Tables 36–38 addresses that question.

The paired percentile intervals condition on the trained routers and fixed ranks. Draw questions within each task 10,000 times with seed 20261220. Whole-batch resampling uses seed 20261221. Group multiplicities use seed 20261222 and preserve model weights. A joint draw with no retained model is omitted, with the effective count recorded in contrasts.csv. The four-task advantage at 32 slots is the designated RFR–SRR comparison. Task, model, group, seed and quota breakdowns are descriptive.

The tables panels, tasks, groups and models give rates per 100 questions and absolute counts. The overlap table counts common slots and the net contribution of the two exclusive sets. The contrasts table includes question, batch and joint intervals. The quotas and seeds tables vary one setting at a time. checksums.json also records the original results.json digest for comparison.
