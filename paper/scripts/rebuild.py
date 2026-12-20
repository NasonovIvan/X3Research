from pathlib import Path
import sys, subprocess
root=Path(__file__).resolve().parents[1]
for script in ['scripts/verify_order.py','scripts/method_example.py','scripts/details.py','scripts/external_tables.py','scripts/sensitivity_tables.py','data/fresh/replay.py','data/fresh/confirmation.py','scripts/analysis_extra.py','scripts/plot_fresh.py','scripts/acl_analysis.py','scripts/depth_analysis.py','scripts/joint_analysis.py','scripts/sensitivity_acl.py','data/options/tables.py','scripts/leave_groups.py','scripts/srr_tables.py','experiment/verify_options.py','experiment/refit.py','scripts/present.py']:
    subprocess.run([sys.executable,'-B',str(root/script)],cwd=root,check=True)
