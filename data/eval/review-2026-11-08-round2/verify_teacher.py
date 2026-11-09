import hashlib
import json
from pathlib import Path
import time

import numpy as np
from nes_py.nes_env import NESEnv
from fca.config import load_profile
from fca.decide.local_model import LocalPolicy
from fca.replay import apply_boot
from fca.teacher import recover_from_snapshot, DIAG_ADDRS

OUT = Path('/tmp/fca-review2-20261108-_mef865k')
profile = load_profile('supermario')
policy = LocalPolicy('models/fc_smb_local_policy_aug.npz')
env = NESEnv(profile.rom, render_mode='rgb_array')
try:
    env.reset()
    apply_boot(env, profile.boot)
    for _ in range(50):
        env.step(policy.predict(np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)))
    env.step(0x80)
    snap = env.dump_state()
    ram0 = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
    query = {'frame': 50, 'bits': 128, 'frames': 1,
             'ram_sha256': hashlib.sha256(ram0.tobytes()).hexdigest(),
             'diag': [int(v) for v in env.ram_values(DIAG_ADDRS)]}
    data = np.load('data/local_policy/smb_1-1_recovery_50_80_dynamic.npz', allow_pickle=False)
    matches = 0
    mismatch = None
    lives0 = int(env.ram_values([profile.lives_addr])[0])
    life_lost = False
    for i, action in enumerate(data['y']):
        actual = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
        if not np.array_equal(actual, data['X'][i]):
            mismatch = {'frame': i, 'different_bytes': int(np.count_nonzero(actual != data['X'][i]))}
            break
        matches += 1
        env.step(int(action))
        life_lost = life_lost or int(env.ram_values([profile.lives_addr])[0]) < lives0
    final_diag = [int(v) for v in env.ram_values(DIAG_ADDRS)]
    replay = {'query': query, 'samples': len(data['y']), 'matched_ram_frames': matches,
              'mismatch': mismatch, 'life_lost': life_lost, 'final_diag': final_diag,
              'level_marker': (final_diag[5] << 4) | (final_diag[6] & 15)}
    (OUT / 'dynamic_saved_replay.json').write_text(json.dumps(replay, indent=2))
    print('SAVED_REPLAY ' + json.dumps(replay), flush=True)
    def progress(layer, best_x, beam_n, elapsed):
        if layer % 100 == 0:
            print(json.dumps({'layer': layer, 'best_x': best_x, 'beam': beam_n, 'elapsed': round(elapsed, 2)}), flush=True)
    rollout = recover_from_snapshot(env, snap, target_level=1, goal_x=2900,
                                    beam=32, step=2, max_frames=4000,
                                    deadline=time.monotonic() + 300,
                                    fingerprint='dynamic', progress=progress)
    report = {key: getattr(rollout, key) for key in
              ('ok', 'reason', 'frames', 'end_x', 'lives_start', 'lives_final',
               'elapsed_s', 'expanded', 'layers', 'stuck_x', 'search_elapsed_s', 'error')}
    report['query'] = query
    report['settings'] = {'beam': 32, 'step': 2, 'max_frames': 4000, 'seconds': 300, 'fingerprint': 'dynamic'}
    (OUT / 'dynamic_teacher_fresh.json').write_text(json.dumps(report, indent=2))
    if rollout.ok:
        np.savez_compressed(OUT / 'dynamic_teacher_fresh.npz', **rollout.dataset())
    print('FRESH_SEARCH ' + json.dumps(report), flush=True)
finally:
    env.close()
