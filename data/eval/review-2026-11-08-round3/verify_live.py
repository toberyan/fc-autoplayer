import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
cmd = [sys.executable, 'scripts/play_local.py', '--model', 'models/fc_smb_local_policy_dynamic.npz',
       '--strict', '--max-frames', '2200', '--quiet']
start = time.perf_counter()
with (out / 'live_dynamic.log').open('w') as f:
    p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=80, env=dict(os.environ))
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
report = {'command': cmd, 'exit_code': p.returncode, 'wall_s': time.perf_counter()-start,
          'child_cpu_user_s': usage.ru_utime, 'child_cpu_system_s': usage.ru_stime,
          'max_single_child_rss_kib': usage.ru_maxrss,
          'note': 'Core .venv314 launches both controller and emulator; no visual renderer. RSS is maximum single child.'}
(out / 'live_resources.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
