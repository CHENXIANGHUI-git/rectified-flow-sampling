"""Run from the Python environment described in README.md."""
import subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
def call(*args):
    subprocess.run([sys.executable,*args],cwd=root,check=True)
weights=next((p/'models/supra2/model_final_ema.pt' for p in [root,*root.parents[:3]] if (p/'models/supra2/model_final_ema.pt').is_file()),None)
if not weights:
    raise FileNotFoundError('Download model_final_ema.pt as described in README.md')
call('test_plan.py')
args=['run.py','--weights',str(weights),'--out','replicate']
call(*args)
call(*args,'--bench')
call('evaluate.py','replicate')
call('verify_results.py','replicate')
