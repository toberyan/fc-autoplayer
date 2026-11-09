import json
import os
from pathlib import Path
import subprocess
import sys

out = Path(__file__).resolve().parent
rows = []
for label in ('one','default','default','one','one','default'):
    env = dict(os.environ)
    env['PYTHONPATH'] = 'src'
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        env.pop(k,None)
    if label == 'one':
        env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1'
    proc = subprocess.run([sys.executable,str(out/'bench_infer.py')],env=env,capture_output=True,text=True,timeout=30)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    r=json.loads(proc.stdout);r['label']=label;rows.append(r)
(out/'infer_repetitions.json').write_text(json.dumps(rows,indent=2))
for label in ('default','one'):
    selected=[r for r in rows if r['label']==label]
    print(json.dumps({'label':label,'p50_ms':[r['p50_ms'] for r in selected],
                      'p99_ms':[r['p99_ms'] for r in selected],
                      'cpu_s':[r['cpu_s'] for r in selected]}),flush=True)
