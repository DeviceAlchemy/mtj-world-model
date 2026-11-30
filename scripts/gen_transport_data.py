"""
Generate a quantum transport dataset for training.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---
Example run: python scripts/gen_transport_data.py 512 0 data/transport_train.npz
"""

import sys, time, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, ".")
from mtjwm.transport_dataset import sample_designs, run_one, V_GRID, REF_AREA

if __name__ == "__main__":
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    X = sample_designs(n, seed)
    t0 = time.time()
    Y, EQ = [], []
    with Pool(os.cpu_count()) as pool:
        for i, (y, eq) in enumerate(pool.imap(run_one, list(X), chunksize=1)):
            Y.append(y); EQ.append(eq)
            if (i + 1) % 20 == 0 or i + 1 == n:
                print(f"{i+1}/{n} designs  {time.time()-t0:.0f}s", flush=True)
                np.savez(out, X=X[:i+1], Y=np.array(Y), EQ=np.array(EQ), V=V_GRID, area=REF_AREA)