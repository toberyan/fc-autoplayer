import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from fca.decide.local_model import LocalPolicy

model = LocalPolicy('models/fc_smb_local_policy_aug.npz')
data = np.load('data/local_policy/smb_1-1_expert.npz', allow_pickle=False)['X']
for row in data[:20]:
    model.predict(row)
wall0 = time.perf_counter()
cpu0 = time.process_time()
times = []
for row in data[:250]:
    t = time.perf_counter_ns()
    model.predict(row)
    times.append((time.perf_counter_ns() - t) / 1e6)
try:
    from threadpoolctl import threadpool_info
    pool = threadpool_info()
except ImportError:
    pool = None
report = {'python': sys.version.split()[0], 'numpy': np.__version__,
          'threads_env': {k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
          'threadpool': pool, 'n': len(times),
          'p50_ms': float(np.percentile(times, 50)), 'p99_ms': float(np.percentile(times, 99)),
          'max_ms': max(times), 'wall_s': time.perf_counter() - wall0,
          'cpu_s': time.process_time() - cpu0,
          'rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'weights_nbytes': sum(w.nbytes+b.nbytes for w,b in model.weights),
          'macs_per_prediction': sum(w.size for w,b in model.weights)}
print(json.dumps(report), flush=True)
