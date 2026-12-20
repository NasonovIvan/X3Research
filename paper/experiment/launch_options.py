"""Run one whole paired comparison in a dedicated output directory."""
from pathlib import Path
import sys
from launch import run

if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('launch_options.py TAG WEIGHT_FOLDER INPUT_FOLDER ABLATION_FOLDER')
    tag=sys.argv[1]
    if tag in ('recsmol','ink'):
        import paired_tasks as worker
    else:
        import option_tasks as worker
    run(tag,*map(Path,sys.argv[2:]),worker=worker)
