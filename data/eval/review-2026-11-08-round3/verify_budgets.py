import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import fca.search as search
from tests.fake_env import FakeEnv

OUT = Path(__file__).resolve().parent
clock = [0.]
real_monotonic = search.time.monotonic
class MeteredEnv(FakeEnv):
    def step(self, bits):
        clock[0] += .001
        return super().step(bits)

rows = []
try:
    search.time.monotonic = lambda: clock[0]
    for macros in (False, True):
        clock[0] = 0.
        env = MeteredEnv([{'x':40, 'y':176, 'scroll':0, 'lives':2, 'level0':0, 'level1':0}])
        events = []
        res = search.search_level(env, env.dump_state(), target_level=1, goal_x=-1,
                                  beam=1, step=1, max_frames=20, actions=(0,),
                                  macro_rewind=macros, stall_trigger=1, rewind=1,
                                  deadline=.010,
                                  on_event=lambda kind, **kw: events.append({'kind':kind, **kw}))
        rows.append({'macros':macros, 'budget_s':.010, 'elapsed_virtual_s':clock[0],
                     'env_steps':env.steps, 'reported_elapsed_s':res.elapsed_s,
                     'expanded':res.expanded, 'events':events})
finally:
    search.time.monotonic = real_monotonic
(OUT/'deadline_probe.json').write_text(json.dumps({'method':'deterministic FakeEnv; each simulated emulator frame costs 1 ms of virtual monotonic time; no real sleep', 'results':rows},indent=2))
print('DEADLINE',json.dumps(rows),flush=True)

spec = importlib.util.spec_from_file_location('relabel_audit', 'scripts/relabel_recovery.py')
rel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rel)
rel.PROFILE = rel.load_profile('supermario')
rel.POLICY = rel.LocalPolicy('models/fc_smb_local_policy_aug.npz')
args = rel._parse(['--model',str(rel.POLICY.path),'--suite','data/eval/smb_1-1_fail7.json','--level','1-2'])
level = rel.load_level_entry('supermario','1-2')
for key in ('prefix','start_marker','start_x','start_y','target_level'):
    setattr(args,key,level[key])
args.goal_x=-1
args.parts_dir=str(OUT/'empty_parts')
rel.ARGS=args
rel.RUN_TAG=rel._run_tag(args,rel.PROFILE.rom)
called = {}
def spy_teacher(env,snap,**kw):
    called.update(kw)
    from fca.teacher import RecoveryRollout
    return RecoveryRollout(ok=False,reason='not_executed_audit')
rel.recover_from_snapshot=spy_teacher
rel._run_case({'frame':0,'bits':0,'frames':1})
configured = [int(a,0) for a in level['actions']]
passed = list(called.get('actions',search.DEFAULT_ACTIONS))
action_report={'method':'actual 1-2 worker initialization and query; intercepted teacher call before search',
               'level_actions':configured,'teacher_explicit_actions':called.get('actions'),
               'effective_teacher_actions':passed,'missing_level_actions':sorted(set(configured)-set(passed))}
(OUT/'teacher_actions.json').write_text(json.dumps(action_report,indent=2))
print('ACTIONS',json.dumps(action_report),flush=True)
