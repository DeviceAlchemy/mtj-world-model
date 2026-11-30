"""
Train the quantum transport surrogate ensemble.
Copyright (c) 2026 DeviceAlchemy LLC
Developed by: DeviceAlchemy.ai
Code author: Shehrin Sayed, Ph.D.
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
---
Example run: python scripts/train_transport_surrogate.py
"""

import sys, time
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from mtjwm.transport_surrogate import TransportSurrogate, Ensemble, targets_from_raw, save_ensemble

torch.manual_seed(0)
tr = np.load("data/transport_train.npz")
te = np.load("data/transport_test.npz")
Xtr, Ttr, Etr = targets_from_raw(tr["X"], tr["Y"], tr["EQ"], tr["V"], float(tr["area"]))
Xte, Tte, Ete = targets_from_raw(te["X"], te["Y"], te["EQ"], te["V"], float(te["area"]))
Xtr, Ttr, Etr = map(torch.tensor, (Xtr, Ttr, Etr))
Xte, Tte, Ete = map(torch.tensor, (Xte, Tte, Ete))
Dtr, Dte = torch.tensor(tr["X"]), torch.tensor(te["X"])
mu, sd = Ttr.mean(0), Ttr.std(0)
esd = Etr.std()
print("train points", len(Xtr), "test points", len(Xte))

N_MEMBERS, EPOCHS, BS = 5, 1500, 512
members = []
for k in range(N_MEMBERS):
    t0 = time.time()
    m = TransportSurrogate()
    m.t_mu.copy_(mu); m.t_sd.copy_(sd); m.e_sd.fill_(esd)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    g = torch.Generator().manual_seed(k)
    # bootstrap over designs for ensemble diversity
    boot = torch.randint(0, len(Dtr), (len(Dtr),), generator=g)
    nv = len(tr["V"])
    rows = (boot[:, None] * nv + torch.arange(nv)).reshape(-1)
    Xb, Tb = Xtr[rows], Ttr[rows]
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Xb), generator=g)
        for i in range(0, len(Xb), BS):
            idx = perm[i:i + BS]
            y, _ = m(Xb[idx, :-1], Xb[idx, -1])
            loss = (((y - Tb[idx]) / sd) ** 2).mean()
            _, eq = m(Dtr[boot], torch.zeros(len(boot), dtype=torch.float64))
            loss = loss + 0.2 * (((eq - Etr[boot]) / esd) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    members.append(m)
    with torch.no_grad():
        y, _ = m(Xte[:, :-1], Xte[:, -1])
        print(f"member {k}: train loss {loss.item():.2e}  test nRMSE {(((y-Tte)/sd)**2).mean(0).sqrt().numpy().round(4)}  {time.time()-t0:.0f}s", flush=True)

ens = Ensemble(members)
save_ensemble(ens, "models/transport_ensemble.pt")

# ---------------- evaluation in physical quantities ----------------
with torch.no_grad():
    Y, EQ = ens.raw(Xte[:, :-1], Xte[:, -1])
    y = Y.mean(0)
    _, eqp = ens.raw(Dte, torch.zeros(len(Dte), dtype=torch.float64))
    eqp = eqp.mean(0)
relG_P = (torch.exp(y[:, 0] - Tte[:, 0]) - 1).abs()
relG_AP = (torch.exp(y[:, 1] - Tte[:, 1]) - 1).abs()
tmr_t = torch.exp(Tte[:, 0] - Tte[:, 1]) - 1
tmr_p = torch.exp(y[:, 0] - y[:, 1]) - 1
print("\nHELD-OUT (unseen designs):")
print(f"  G_P   median rel err {relG_P.median():.3%}   95th pct {relG_P.quantile(.95):.3%}")
print(f"  G_AP  median rel err {relG_AP.median():.3%}   95th pct {relG_AP.quantile(.95):.3%}")
print(f"  TMR   median abs err {(tmr_p-tmr_t).abs().median()*100:.2f} %-pts   (TMR range {tmr_t.min()*100:.0f}..{tmr_t.max()*100:.0f}%)")
for j, nm in ((2, "eta_par"), (3, "eta_perp")):
    e = (y[:, j] - Tte[:, j]).abs()
    print(f"  {nm} median abs err {e.median():.4f}  95th {e.quantile(.95):.4f}  (range {Tte[:, j].min():.3f}..{Tte[:, j].max():.3f})")
print(f"  a_eq  R^2 = {1 - ((eqp-Ete)**2).sum()/((Ete-Ete.mean())**2).sum():.4f}")

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].loglog(torch.exp(Tte[:, 0]), torch.exp(y[:, 0]), ".", ms=2, label="P")
ax[0].loglog(torch.exp(Tte[:, 1]), torch.exp(y[:, 1]), ".", ms=2, label="AP")
ax[0].set_xlabel("NEGF  G/A [S/m²]"); ax[0].set_ylabel("surrogate"); ax[0].legend(); ax[0].set_title("Conductance")
ax[1].plot(tmr_t * 100, tmr_p * 100, ".", ms=2); ax[1].set_xlabel("NEGF TMR [%]"); ax[1].set_title("TMR")
ax[2].plot(Tte[:, 2], y[:, 2], ".", ms=2); ax[2].set_xlabel("NEGF a∥/I"); ax[2].set_title("Slonczewski efficiency")
ax[3].plot(Tte[:, 3], y[:, 3], ".", ms=2); ax[3].set_xlabel("NEGF a⊥/I"); ax[3].set_title("Field-like efficiency")
for a in ax[1:]:
    lim = [min(a.get_xlim()[0], a.get_ylim()[0]), max(a.get_xlim()[1], a.get_ylim()[1])]
    a.plot(lim, lim, "k--", lw=0.8)
ax[0].plot(ax[0].get_xlim(), ax[0].get_xlim(), "k--", lw=0.8)
plt.suptitle("Transport surrogate on held-out designs (never seen in training)")
plt.tight_layout(); plt.savefig("figures/surrogate_parity.png", dpi=130)
