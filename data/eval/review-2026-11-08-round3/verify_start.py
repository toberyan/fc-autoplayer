import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import time

import numpy as np
from nes_py.nes_env import NESEnv
from fca.config import load_profile
from fca.replay import apply_boot, replay_route
from fca.route import load_route

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('solve_audit', 'scripts/solve_level.py')
solve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solve)
roots = []
class StopAtSearch(Exception):
    pass
def spy(env, snap, **kw):
    r = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
    roots.append({'marker': (int(r[0x75f]) << 4) | (int(r[0x760]) & 15),
                  'x': int(r[0x3ad]), 'y': int(r[0x3b8]), 'lives': int(r[0x75a]),
                  'world_x': int(r[0x3ad])+int(r[0x71c])+256*int(r[0x71a]),
                  'ram_sha256': hashlib.sha256(r.tobytes()).hexdigest(),
                  'goal_x': kw['goal_x'], 'target_level': kw['target_level'],
                  'actions': list(kw['actions']),
                  'remaining_search_s_at_entry': kw['deadline']-time.monotonic()})
    raise StopAtSearch()
solve.search_level = spy
for frontier in (None, str(OUT / 'source_frontier.json')):
    args = ['--game', 'supermario', '--level', '1-2', '--max-minutes', '.01',
            '--retry', '1', '--out', str(OUT/'unused_route.json')]
    if frontier:
        args.extend(['--resume-frontier', frontier])
    log = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stderr(log):
        try:
            solve.main(args)
        except StopAtSearch:
            pass
    roots[-1].update({'frontier': frontier, 'prepare_wall_s': time.perf_counter()-t0,
                      'stderr': log.getvalue()})

profile = load_profile('supermario')
route = load_route(str(OUT / 'source_frontier.json'))
env = NESEnv(profile.rom, render_mode='rgb_array')
try:
    t0 = time.perf_counter()
    report = replay_route(env, route, profile.boot)
    ram = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
    replay = {'wall_s': time.perf_counter()-t0, 'report': report.__dict__,
              'final_xy': [int(ram[0x3ad]), int(ram[0x3b8])],
              'marker': (int(ram[0x75f]) << 4)|(int(ram[0x760])&15),
              'ram_sha256': hashlib.sha256(ram.tobytes()).hexdigest()}
    replay['matches_resumed_cli_root'] = replay['ram_sha256'] == roots[1]['ram_sha256']
    # Render a fresh image of the existing frontier for exit geometry inspection.
    from PIL import Image
    Image.fromarray(env.screen).save(OUT/'frontier.png')
except ImportError:
    pass
finally:
    env.close()
result = {'method': 'real CLI initialization and frontier resume; intercepted search before expansion; full replay on real emulator',
          'roots': roots, 'frontier_replay': replay}
(OUT/'start_and_resume.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
