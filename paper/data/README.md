# Repair-First Routing | Numerical replay
Python 3.11 and NumPy 2.4.6. No network, accelerator, model weights, raw prompts or answer keys.
Run the commands below from the data directory, in order.

    python fresh/replay.py
    python fresh/confirmation.py
    python component/replay.py
    python exit/replay64.py

The first command recreates results.json and CSV tables in fresh/. The second checks their
agreement and writes Tables 1 and 19-21 and the original columns of Table 2
(direct_split.tex) under ../tables/. It also prints the additional Mix contrasts.
The last two commands replay the initial studies. See the local READMEs.

To finish Table 2, return to the project root after running fresh/confirmation.py
from data/ and run

    python -B scripts/srr_tables.py

This reads tables/direct_split.tex and the saved SRR decisions, adds the fixed-quota
column and writes tables/srr_tasks.tex, the file used in Table 2. It also generates
Tables 41-43. To rebuild all tables and figures in one pass, run
python -B scripts/rebuild.py from the project root in a working copy.

A denotes the four-task confirmation panel. B1 denotes Cosmos QA. Direct is combined,
DirectGain is gain_ridge, and risk is RFR. Scores are in percent, contrasts in percentage
points, times in milliseconds unless marked as seconds. The initial studies share items.
The archive supports statistical replay. It does not refit models or rerun GPU timing.
