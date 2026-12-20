# Starting depth

Run python -B scripts/depth_analysis.py from the project root using NumPy 2.4.6.
The script checks the reference subset against data/fresh/observations.npz.
It regenerates tables/depth_main.tex, tables/depth_k32.tex and the CSV files here.

The three files early, nominal and late use the same schema as the fresh sample.
They correspond to starts d-1, d and d+1, each followed by exactly one optional step.
The tasks field gives the selected batch identifiers. The models field gives the common
checkpoints. The task counts are 4 batches per task, each of size 96, for 5 tasks.
The audit file stores binary disagreement masks indexed by checkpoint, shared exit
(d then d+1), batch and item. It also holds one separate 20 by 6 matrix of fixed-quota
accuracies for the checkpoint with only a lower transition, in the order of the six routers.
Recreating the masks themselves requires original answer letters, omitted from this release.

In policies.csv, risk denotes RFR, gain_ridge denotes DirectGain and early denotes stopping
at the row's start. The main condition matches expected time within a start among the first
six policies. The k32 condition allocates 32 slots per 96 questions. The three standalone
readouts are evaluated at their own cost throughout. The changes file always uses 32 slots.
A change subtracts the nominal RFR-minus-comparator gap from the shifted gap.
The concordant sensitivity check keeps ranks and excludes model-item pairs with different
answers at either shared exit. It retains equal weight per batch and checkpoint.
Intervals are pointwise paired percentile intervals over 10,000 resamples of batches
within each task, conditional on the checkpoints. Accuracy is a percentage, repair and
damage rates are counts per 100 inputs, and gaps and changes are in percentage points.
