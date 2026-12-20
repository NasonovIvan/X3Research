# Additional readout and transfer checks

These are two separate analyses. The repeat shares all questions with the main evaluation.
Do not pool them. The original run determines the primary result.

From the extracted project root, run the following in a working copy with Python 3.11 and
NumPy 2.4.6. The first two commands regenerate the router intervals and raw numeric tables.
The last regenerates the readout comparison, supporting-sentence analysis, Figure 5 and
Tables 30–32. The main rebuild script uses the saved router summaries and runs the last step.

    python -B data/joint/repeat/replay.py data/joint/repeat/observations.npz
    python -B data/joint/quartz/replay.py data/joint/quartz/observations.npz
    python -B scripts/joint_analysis.py

In both observation files, correct indexes Early, Direct and Full. Timing and rank arrays
index RFR, Top-1, Margin, Forecast, Mix and DirectGain. The internal names risk and
gain_ridge correspond to RFR and DirectGain. See the parent data documentation for axes.
The alpha grid in repeat/grid.npz contains only boolean correctness, ordered by checkpoint,
batch, coefficient (index divided by 20) and item. It is sufficient for the reported comparisons.
Raw float32 logits, probe increments, answer keys, question IDs and text are excluded.
The endpoints were verified against original letters before export. The portable replay
checks both endpoints against correctness. Folds use the numeric batch suffix modulo five.

In direct_results.json, A covers four tasks, B1 is Cosmos QA, time uses RFR at matched
expected router time, and k32 fixes RFR at 32 slots. Direct is outside both router budgets.
The three outputs are accuracy, repairs and damage per 100. Intervals condition on the
chosen policy. For descriptive mixtures the interval also conditions on the fitted weight.
any_pair checks all two-point mixtures at RFR's mean damage, optimizing on evaluation data.

QuaRTz is an external, separately scored sample from Tafjord et al. (2019), English release
https://huggingface.co/datasets/allenai/quartz at 28c1dbb56caf81799296cb17892fa73402e23464
under https://creativecommons.org/licenses/by/4.0/ . Sampling, whitespace, option order and
formatting were adapted. No supporting sentence was provided to the model. Numeric cluster
IDs identify shared sources. The public_train mask allows the test and validation analysis.
