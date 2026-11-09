import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fca.config import load_profile
from fca.decide.local_model import LocalPolicy
from fca.route import load_level_entry
from fca.teacher import RecoveryRollout

ROOT = Path('/home/toberyan/workspace/fc-autoplayer')
OUT = Path('/tmp/fca-review2-20261108-_mef865k')

def module(name):
    spec = importlib.util.spec_from_file_location('audit_' + name, ROOT / 'scripts' / (name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

solver = module('solve_level')
root_report = {}
class CapturedRoot(Exception):
    pass
def capture_search(env, snap, **kw):
    rv = [int(v) for v in env.ram_values([0x3AD, 0x3B8, 0x75A, 0x75F, 0x760])]
    root_report.update({'requested_level': '1-2', 'configured_expected_marker': load_level_entry('supermario', '1-2')['expected_level'],
                        'actual_root_marker': (rv[3] << 4) | (rv[4] & 15),
                        'actual_xy': rv[:2], 'lives': rv[2], 'goal_x': kw['goal_x'],
                        'target_level': kw['target_level'], 'method': 'real NESEnv boot; intercepted search entry before expansion'})
    raise CapturedRoot()
solver.search_level = capture_search
stderr = io.StringIO()
with contextlib.redirect_stderr(stderr):
    try:
        solver.main(['--game', 'supermario', '--level', '1-2', '--beam', '4', '--retry', '1',
                     '--max-minutes', '.01', '--max-frames', '20', '--out', str(OUT / 'unused-route.json')])
    except CapturedRoot:
        pass
root_report['cli_stderr'] = stderr.getvalue()
(OUT / 'solve_1-2_root.json').write_text(json.dumps(root_report, indent=2))
print('SOLVE_ROOT ' + json.dumps(root_report), flush=True)

rel = module('relabel_recovery')
rel.PROFILE = load_profile('supermario')
rel.POLICY = LocalPolicy(ROOT / 'models/fc_smb_local_policy_aug.npz')
rel.ARGS = SimpleNamespace(model=str(rel.POLICY.path), prefix=None, game='supermario', level='1-1',
    start_marker=-1, start_x=None, start_y=None, max_wait=1800, goal_x=2900, target_level=1,
    beam=32, step=2, max_frames=4000, stride=1, fingerprint='dynamic',
    parts_dir=str(OUT / 'cache_parts'), max_seconds=300., retry_failures=False)
rel.RUN_TAG = rel._run_tag(rel.ARGS, rel.PROFILE.rom)
teacher_calls = [0]
def fake_teacher(*a, **kw):
    teacher_calls[0] += 1
    return RecoveryRollout(ok=False, reason='search_failed', stuck_x=123)
rel.recover_from_snapshot = fake_teacher
case = {'frame': 50, 'bits': 0x80, 'frames': 1}
checks = []
def check(name, expect_cached):
    result = rel._run_case(case)
    checks.append({'case': name, 'cached': result['cached'], 'expected_cached': expect_cached,
                   'teacher_calls': teacher_calls[0], 'query_sha': result['rec']['query_sha'],
                   'passed': result['cached'] == expect_cached})
    if not result['cached']:
        rel._save_part(rel._part_path(case), result['rec'])
    return result['rec']
check('initial_miss', False)
check('same_identity_and_budget_reuses_failure', True)
old = rel._load_part(rel._part_path(case))
old['query_sha'] = 'deliberately_wrong_query'
rel._save_part(rel._part_path(case), old)
check('changed_query_hash_invalidates', False)
rel.ARGS.max_seconds = 400.
check('larger_budget_retries_failure', False)
rel.ARGS.retry_failures = True
check('retry_failures_retries', False)
rel.ARGS.retry_failures = False
tag0 = rel.RUN_TAG
rel.ARGS.model = str(ROOT / 'models/fc_smb_local_policy_recovery.npz')
rel.POLICY = LocalPolicy(rel.ARGS.model)
rel.RUN_TAG = rel._run_tag(rel.ARGS, rel.PROFILE.rom)
check('changed_student_invalidates', False)
cache_report = {'method': 'real student rollout + real worker cache handling; mocked teacher to avoid redundant searches',
                'automatic_tag_changed': rel.RUN_TAG != tag0,
                'checks': checks, 'all_passed': all(c['passed'] for c in checks)}
(OUT / 'cache_worker.json').write_text(json.dumps(cache_report, indent=2))
print('CACHE_WORKER ' + json.dumps(cache_report), flush=True)

campaign = module('play_campaign')
campaign.send_bits = lambda *a, **kw: campaign.SEND_STALE
stdout = io.StringIO()
with contextlib.redirect_stdout(stdout):
    code = campaign.main(['--manifest', str(ROOT / 'configs/campaigns/supermario.json'),
                          '--strict', '--quiet', '--max-frames', '10'])
strict_report = {'method': 'real kernel/boot + injected SEND_STALE on first policy submission',
                 'exit_code': code, 'result': json.loads(stdout.getvalue().splitlines()[-1])}
(OUT / 'campaign_stale_injected.json').write_text(json.dumps(strict_report, indent=2))
print('CAMPAIGN_STALE ' + json.dumps(strict_report), flush=True)
