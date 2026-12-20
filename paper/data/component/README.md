# Reproducing Table 17b

This bundle covers the component study (S57). The exit-rule comparison in Table 17a uses S64.

Unzip the bundle and run `python3 replay.py` with NumPy (tested with 2.3.5).
The script needs no model weights, network, GPU, benchmark text or answer keys.
It reproduces the primary run from recorded scores, timings and correctness.
It does not train a predictor or measure new inference times.

The first two axes of observations.npz are the 22 checkpoint codes in tags and
80 aligned batches in tasks. The same 96 questions occupy the same positions
for every checkpoint within a batch. All indices start at zero.

- correct is the early correctness indicator. change is later correctness minus early correctness.
- prob is the conditional repair probability. rank_sum is the sum of the two normalized ranks.
- order gives the first 64 question indices per policy in methods.
- times gives cumulative milliseconds for quotas 0, 8, ..., 64 per policy.
  The first value includes early inference and ranking.

The script verifies RFR and Mix orders, matches the time of 32 Margin steps
within common support, and interpolates between measured quotas. Steps are
averaged across retained batches. Accuracy and event rates weight tasks equally
within checkpoint and checkpoints equally within the panel. Differences use
unrounded values. Intervals fix the panel, selection and timings and resample
questions within each batch with shared indices for all systems (10,000 draws,
NumPy default_rng seed 5709). The reported 99% interval is for RFR versus
Forecast in the family of five comparisons against Forecast.

Figure 2 uses the fresh panel. For the initial component comparison, this script computes early and fully continued accuracies
on the same 1,757 eligible batches. The net share uses a ratio of differences
of means. Continued fractions use equal task and checkpoint weights, whereas
the Table 17b step count averages the retained batches directly. The paired
interval uses the same question draws as the primary comparison. The
equal-quota check uses all 1,760 batches with the first 32 selections of
each ordering. These comparisons use the existing records only.

The checkpoint codes, in sorted order, correspond to the following names.

- `hs` — IFM/LoopedLM-P2-huginn-s-huginn-linear
- `huginn` — tomg-group-umd/huginn-0125
- `ink` — Inkling-2-Mini
- `llama` — irafm-llm/Recurrent-Llama-3.2-1B
- `loopq` — Thrillcrazyer/Qwen3_1.7B_LoopUS
- `loopt` — Thrillcrazyer/TinyLlama_v1.1_LoopUS
- `m055` — Mihara-bot/LoopLM-Llama3Arch-0_5x3_5-Muon
- `m161` — Mihara-bot/LoopLM-Llama3Arch-1_3x6_1-Muon
- `m290` — Mihara-bot/LoopLM-Llama3Arch-2_2x9_0-Muon
- `mortho` — IFM/LoopedLM-P2-huginn-m-orthoinj
- `mpar` — IFM/LoopedLM-P2-huginn-m-parcae
- `muon` — Mihara-bot/LoopLM-Llama3Arch-2_3x6_0-Muon
- `olmo` — smcleish/Recurrent-OLMo-2-0425-train-recurrence-8
- `ortho` — IFM/LoopedLM-P2-huginn-s-orthoinj
- `ouro` — ByteDance/Ouro-1.4B
- `ouro26` — ByteDance/Ouro-2.6B
- `parsmall` — SandyResearch/parcae-140m
- `ps` — IFM/LoopedLM-P2-huginn-s-parcae
- `recsmol` — Recursive SmolLM rec4 middle-cycle
- `small` — Dhiraj45/laughlm-loop-135m-pilot
- `think` — ByteDance/Ouro-1.4B-Thinking
- `think26` — ByteDance/Ouro-2.6B-Thinking

Table 16 uses the same archived probabilities and rank sums. The script replays all seven thresholds at fixed quotas 16, 32 and 48, plus uniform selection in expectation.
