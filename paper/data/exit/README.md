# Exit-rule comparisons on CPU

Use Python 3 and NumPy. Unpack the archive and run `python3 replay64.py`.
No model weights, texts, labels, network access or GPU are needed.
The replay covers Tables 17a, 10, 11 and 15. It reconstructs policy outcomes from
recorded orderings and timings. Training, native binary PABEE and the modified
answer readout are separate analyses outside this archive.

The axes of early correctness and signed correctness change are 22 checkpoints,
80 batches and 96 aligned question positions. Each of four tasks contributes 20 batches.
The three repeats of order and times also carry a policy axis. The first 64 indices
of each ordering correspond to eight groups of eight. Cumulative times start at
zero continuations after the early pass and ranking. Checkpoint and group codes
are stored in tags and families. The internal risk key denotes RFR, margin denotes
probability gap, consistency denotes the linear probe, and pabee denotes quota filling.

The primary evaluation uses repeat 2 and the time of 32 Margin continuations,
clipped to the common support of all 12 rules. The replay linearly interpolates
between measured quotas and applies equal task and checkpoint weights for accuracy
and event rates. Step counts use the mean over supported batches. Intervals use
10,000 paired within-batch question resamples with NumPy default_rng seed 5709,
fixing scores and times. The ten external comparisons receive Bonferroni correction.
Forecast uses an ordinary paired 95% interval. The sensitivity rows use the first
and third repeats, alternative reference quotas 16 and 48, fixed quota 32, and
the primary comparison excluding Inkling and Ouro.
