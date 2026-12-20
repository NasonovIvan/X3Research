"""Run the primary local analysis on a completed cohort."""
from pathlib import Path
import subprocess
import sys
folder=Path(__file__).resolve().parent
subprocess.run([sys.executable,folder/'evaluate56.py',sys.argv[1]],check=True)
