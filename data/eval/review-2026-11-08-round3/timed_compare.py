import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
cmd = [sys.executable, 'scripts/compare_eval.py',
       '--baseline', 'models/fc_smb_local_policy_aug.npz',
       '--candidate', 'models/fc_smb_local_policy_dynamic.npz',
       '--suite', 'data/eval/smb_1-1_sealed_seed20261109.json',
       '--workers', '4', '--out', str(out / 'compare_dynamic.json')]
t0 = time.perf_counter()
r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
with (out / 'compare_dynamic.log').open('w') as f:
    p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=240,
                       env=dict(os.environ))
r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
report = {'command': cmd, 'exit_code': p.returncode,
          'wall_s': time.perf_counter() - t0,
          'child_cpu_user_s': r1.ru_utime - r0.ru_utime,
          'child_cpu_system_s': r1.ru_stime - r0.ru_stime,
          'max_single_child_rss_kib': r1.ru_maxrss,
          'note': 'CPU covers completed child process tree; RSS is largest single child, not aggregate memory.'}
(out / 'compare_resources.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
