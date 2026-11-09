import json
import os
from pathlib import Path
import subprocess
import sys

out = Path('/tmp/fca-review2-20261108-_mef865k')
results = {}
for name in ('aug', 'recovery', 'recovery_all'):
    command = [sys.executable, 'scripts/eval_local_policy.py', '--quick', '--workers', '4',
               '--model', 'models/fc_smb_local_policy_' + name + '.npz']
    result = subprocess.run(command, capture_output=True, text=True, timeout=150, env=dict(os.environ))
    (out / (name + '_legacy24.log')).write_text(result.stdout + result.stderr)
    results[name] = {'command': command, 'exit_code': result.returncode,
                     'summary': [s for s in result.stdout.splitlines() if s.startswith(('SUMMARY', 'REGION'))]}
    (out / 'fresh_eval_summary.json').write_text(json.dumps(results, indent=2))
    print(json.dumps({name: results[name]}), flush=True)
