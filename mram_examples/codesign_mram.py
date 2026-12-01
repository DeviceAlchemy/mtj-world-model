"""
Co-design a 1 Gb MRAM chip: optimize the MTJ, transistor and voltages, then check
each design at chip level with both transistor engines.

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
-------------------------------------------
Run:  python mram_examples/codesign_mram.py [tob|mvs] [n_fin ...]
Example runs:
    python mram_examples/codesign_mram.py tob 3          # physics transistor, 3 fins (~15 min)
    python mram_examples/codesign_mram.py tob 2 3 4      # 2, 3 and 4 fins (~45 min)
    python mram_examples/codesign_mram.py mvs 3          # compact transistor, 3 fins
    python mram_examples/codesign_mram.py                # defaults: tob, fins 2 3 4
"""

import sys, json, time, math
import torch
sys.path.insert(0, ".")
from mtjwm.transport_surrogate import load_ensemble
from mramwm.transistor import make_fet, FETTable
from mtjwm.worldmodel import Magnet
from mramwm.cell import MTJTable, Cell
from mramwm.chip import ArrayConfig, Variation, Operation, sample_inputs, run_exact, train_emulator, chip_quadrature
from mramwm.codesign import ChipSpec, init_raw, unpack, codesign
from mtjwm.params import DESIGN_KEYS

engine = sys.argv[1] if len(sys.argv) > 1 else "tob"
fins = [int(a) for a in sys.argv[2:]] or [2, 3, 4]
ens = load_ensemble("models/transport_ensemble.pt")
tables = {k: FETTable(make_fet(k)) for k in ("tob", "mvs")}
arr, var, spec = ArrayConfig(), Variation(), ChipSpec()
start = dict(x=[0.1604, 0.8686, 0.9142, 10.75, 1.8470, 0.9549], Ku=4.2033e6, t_free=1.1347, alpha=0.006656,
             V_WL=1.1, V_p2ap=0.66, V_ap2p=0.35, V_read=0.1) 
iT = DESIGN_KEYS.index("tox_A")

def chip_check(D, n_fin, eng, n_train=4096):
    """Full-chip statistics with the exact coupled cell (n_grid 120) through a fresh emulator."""
    area = math.pi * (spec.diameter_nm * 1e-9 / 2) ** 2
    with torch.no_grad():
        mtj = MTJTable(ens.transport, D["x"])
    mag = Magnet(Ku=float(D["Ku"]), t_free_nm=float(D["t_free"]), Ms=spec.Ms, alpha=float(D["alpha"]))
    cell = Cell(mtj, tables[eng], mag, area, n_fin=n_fin, V_WL=float(D["V_WL"]))
    op = Operation(V_p2ap=float(D["V_p2ap"]), V_ap2p=float(D["V_ap2p"]), t_write_ns=spec.t_write_ns,
                   V_read=float(D["V_read"]), t_read_ns=spec.t_read_ns, V_WL=float(D["V_WL"]))
    U = sample_inputs(n_train, 0)
    em = train_emulator(U, run_exact(cell, arr, var, op, U, verbose=False), epochs=2000, verbose=False)
    q = chip_quadrature(cell, em, arr, var, op)
    return {k: v / arr.bits for k, v in q.items()}

results = []
for n_fin in fins:
    print(f"\n=== co-design with {n_fin}-fin access transistor ({engine}) ===", flush=True)
    t0 = time.time()
    raw = init_raw(spec, **start)
    best, _ = codesign(raw, ens, tables[engine], n_fin, arr, var, spec, steps=90, lr=0.03, n_gh=3)
    # oxide thickness lives on a 0.25 A lattice: snap it and re-optimize the rest
    D = unpack(raw, spec)
    tox = round(float(D["x"][iT]) * 4) / 4
    best2, _ = codesign(raw, ens, tables[engine], n_fin, arr, var, spec, steps=40, lr=0.015, n_gh=3,
                        fixed_x={"tox_A": tox})
    best = best2 or best
    if best is None:
        print("   no feasible design found", flush=True)
        results.append(dict(n_fin=n_fin, feasible=False))
        continue
    Dbest, rec = best
    print(f"   optimized in {time.time() - t0:.0f} s; verifying at chip level ...", flush=True)
    chk = {e: chip_check(Dbest, n_fin, e) for e in ("tob", "mvs")}
    out = dict(n_fin=n_fin, feasible=True, engine=engine, E_pJ=rec["E_pJ"], Delta=rec["Delta"],
               design={k: float(v) for k, v in zip(DESIGN_KEYS, Dbest["x"])},
               magnet=dict(Ku=float(Dbest["Ku"]), t_free_nm=float(Dbest["t_free"]), alpha=float(Dbest["alpha"])),
               operation={k: float(Dbest[k]) for k in ("V_WL", "V_p2ap", "V_ap2p", "V_read")},
               worst_position=rec, chip_ber=chk)
    results.append(out)
    print(json.dumps({k: out[k] for k in ("n_fin", "E_pJ", "operation", "chip_ber")}, indent=1), flush=True)
    json.dump(results, open(f"figures/codesign_{engine}.json", "w"), indent=1)