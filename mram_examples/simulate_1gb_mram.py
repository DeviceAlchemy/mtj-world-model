"""
Simulate a 1 Gb STT-MRAM chip: MTJ world model + transistor world model + variation.

Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
-------------------------------------------
Run:  python mram_examples/simulate_1gb_mram.py                       # chip statistics in seconds
      python mram_examples/simulate_1gb_mram.py --every-bit           # also simulate all 2^30 bits one by one
      python mram_examples/simulate_1gb_mram.py --engine mvs          # compact transistor model instead of physics
      python mram_examples/simulate_1gb_mram.py --codesign figures/codesign_tob.json --fins 3   # chip statistics of the codesigned MRAM chip (designed using codesign_mram.py)
"""
import sys, json, time, argparse
import torch
sys.path.insert(0, ".")
from mtjwm.transport_surrogate import load_ensemble
from mtjwm.worldmodel import Magnet
from mramwm.transistor import make_fet, FETTable, figures_of_merit
from mramwm.cell import MTJTable, Cell
from mtjwm.params import DESIGN_KEYS
from mramwm.chip import (ArrayConfig, Variation, Operation, OUT, sample_inputs, run_exact, train_emulator,
                        simulate_chip, chip_quadrature, ecc_word_fail, latency)

# ============================ MY MRAM CHIP ============================
cfg = {
    "design": dict(mI=0.1604, mFM=0.8686, barrier_height=0.9142, tox_A=10.75, Ef=1.8470, delta_ratio=0.9549),
    "magnet": dict(Ku=4.2033e6, t_free_nm=1.1347, Ms=1100.0, alpha=0.006656),   # Ku in erg/cc
    "diameter_nm": 40.0,      # MTJ pillar
    "n_fin": 3,               # access transistor fins
    "operation": dict(V_p2ap=0.66, V_ap2p=0.35, t_write_ns=10.0,     # write pulse
                      V_read=0.1, t_read_ns=5.0, V_WL=1.1),          # read pulse
}
# ======================================================================
ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="tob", choices=["tob", "mvs"], help="transistor: physics (tob) or compact (mvs)")
ap.add_argument("--every-bit", action="store_true", help="also run the literal per-bit Monte Carlo of all bits")
ap.add_argument("--codesign", help="load a design from codesign_mram.py output")
ap.add_argument("--fins", type=int, default=3, help="which co-designed fin count to load")
args = ap.parse_args()
engine = args.engine
if args.codesign:
    r = next(r for r in json.load(open(args.codesign)) if r["n_fin"] == args.fins and r["feasible"])
    m = r["magnet"]
    cfg = {"design": r["design"], "magnet": dict(Ku=m["Ku"], t_free_nm=m["t_free_nm"], Ms=1100.0, alpha=m["alpha"]),
           "diameter_nm": 40.0, "n_fin": args.fins,
           "operation": dict(V_p2ap=r["operation"]["V_p2ap"], V_ap2p=r["operation"]["V_ap2p"], t_write_ns=10.0,
                             V_read=r["operation"]["V_read"], t_read_ns=5.0, V_WL=r["operation"]["V_WL"])}
torch.set_num_threads(max(torch.get_num_threads(), 1))
t_all = time.time()

# -------------------------------- build the cell ----------------------------------
ens = load_ensemble("models/transport_ensemble.pt")
x = torch.tensor([cfg["design"][k] for k in DESIGN_KEYS], dtype=torch.float64)
mag = Magnet(**cfg["magnet"])
area = 3.141592653589793 * (cfg["diameter_nm"] * 1e-9 / 2) ** 2
with torch.no_grad():
    mtj = MTJTable(ens.transport, x)
fet = make_fet(engine)
cell = Cell(mtj, FETTable(fet), mag, area, n_fin=cfg["n_fin"], V_WL=cfg["operation"]["V_WL"])
arr, var, op = ArrayConfig(), Variation(), Operation(**cfg["operation"])
print(f"Engine: {engine}   transistor per fin: " +
      ", ".join(f"{k}={v:.3g}" for k, v in figures_of_merit(fet).items()))
print(f"Chip: {arr.bits / 2**30:.0f} Gb = {arr.n_sub} subarrays x {arr.rows} rows x {arr.cols} columns")

# -------------------------------- exact cells -> emulator ----------------------------------
print("1) Exact coupled-cell simulations (transport surrogate + transistor + Fokker-Planck)")
U_tr, U_te = sample_inputs(8192, 0), sample_inputs(1024, 7)
Y_tr = run_exact(cell, arr, var, op, U_tr)
Y_te = run_exact(cell, arr, var, op, U_te, verbose=False)
print("2) Training the chip emulator")
em = train_emulator(U_tr, Y_tr)
with torch.no_grad():
    err = (em(U_te) - Y_te).abs()
print("   Held-out cells, median / 99th-percentile error:")
units = ["dec", "dec", "dec", "uA", "uA", "pJ", "pJ", "V"]
for k, name in enumerate(OUT):
    mask = Y_te[:, k] > -20 if k < 3 else torch.ones(len(Y_te), dtype=torch.bool)   # where it matters
    e = err[mask, k]
    print(f"     {name:10s} {e.median():.3f} / {e.quantile(0.99):.3f} {units[k]}")

# -------------------------------- the chip ----------------------------------
print("3) Whole-chip statistics (Gauss-Hermite quadrature over variation x array positions)")
t_q = time.time()
quad = chip_quadrature(cell, em, arr, var, op)
t_q = time.time() - t_q
if args.every_bit:
    print("4) Every bit of the chip, one by one, through the emulator")
    res = simulate_chip(cell, em, arr, var, op)
else:
    res = None

N = arr.bits
print(f"\n================ 1 Gb MRAM ({engine}) ================")
print(f"Chip statistics in {t_q:.1f} s;  total run {time.time() - t_all:.0f} s")
if res:
    print(f"Every bit: {res['bits']:,} bits in {res['seconds']:.0f} s ({res['bits'] / res['seconds'] / 1e6:.1f} M bits/s)")
print(f"{'Expected failing bits':28s} {'quadrature':>12s} {'every bit':>12s} {'raw BER':>10s}")
for k in quad:
    mc = f"{res['expected_fails'][k]:12.4g}" if res else f"{'-':>12s}"
    print(f"  {k:26s} {quad[k]:12.4g} {mc} {quad[k] / N:10.2e}")
if res:
    print(f"Weak bits (write error > 1e-3): P->AP {res['weak_bits']['write_P2AP']:,}   "
          f"AP->P {res['weak_bits']['write_AP2P']:,}   (need repair / redundancy)")
ber_w = 0.5 * (quad["write_P2AP"] + quad["write_AP2P"]) / N
ber_r = quad["read_error"] / N
print(f"\nRaw bit error rate: write {ber_w:.2e} per bit-write, read {ber_r:.2e} per bit-read")
for name, n, t in [("SECDED (72,64)", 72, 1), ("BCH t=2 (78,64)", 78, 2), ("BCH t=3 (85,64)", 85, 3)]:
    pw = ecc_word_fail(ber_w, n, t)
    print(f"  {name:16s} word-fail per write {pw:.2e}   failing words per full-chip write {pw * N / 64:.2e}")
with torch.no_grad():
    nom = em(torch.tensor([[0.5, 0.5, 0, 0, 0, 0]], dtype=torch.float64))[0]
lat = latency(arr, op, float(nom[3]), float(nom[4]))
if res:
    print(f"\nWrite energy (supply, mean of both directions): {res['E_mean_pJ']:.3f} pJ/bit")
    print(f"Max voltage across any MTJ: {res['V_mtj_max']:.3f} V")
else:
    print(f"\nWrite energy (supply, nominal bit, mean of both directions): {0.5 * float(nom[5] + nom[6]):.3f} pJ/bit")
print(f"Nominal read currents: P {float(nom[3]):.1f} uA, AP {float(nom[4]):.1f} uA")
print(f"Latency: write {lat['write_ns']:.1f} ns, read {lat['read_ns']:.2f} ns "
      f"(WL {lat['wl_delay_ns']:.2f} + BL {lat['bl_develop_ns']:.2f} + SA)")
torch.save({"em": em.state_dict(), "cfg": cfg, "engine": engine}, f"models/chip_emulator_{engine}.pt")