# MTJ World Model and MRAM Chip Co-Design

A physics-based, differentiable world model for spin-transfer-torque magnetic tunnel junctions (STT-MTJs). It can be used to analyze MRAM memory bits as well as stochastic MTJs for probabilistic computing.

It combines a neural-network surrogate trained on **non-equilibrium Green's function (NEGF)** quantum-transport calculations with an exact **Fokker–Planck** model of thermally driven free-layer dynamics, validated against **stochastic Landau–Lifshitz–Gilbert (sLLG)** Monte Carlo.

It maps **stack design + free-layer magnet + bias waveform** to the **probability distribution of the free-layer state** over time. From that distribution it predicts R(t), TMR, RA, write error rate (WER), read disturb and thermal stability. Every step is differentiable, so stacks and write pulses can be optimized directly by gradient descent (inverse design).

The MTJ World Model is extended to an MRAM World Model (`mramwm`) by coupling it to a 16 nm-class FinFET world model. The MRAM World Model analyzes and co-designs full MRAM chips (1T-1MTJ cells, default 1 Gb, but applicable to any size).

```
 design x (mI, mFM, Ub, tox, Ef, Δ/Ef), V(t)
   │
   ├─[1] transport surrogate (NN ensemble, trained on NEGF) ── G_P, G_AP, a∥, a⊥, a_eq
   │
   ├─[2] exact reduction (axial symmetry) ───────────────────── r = i∥/α,  h = hz − i⊥,  Δ,  clock
   │
   └─[3] Fokker–Planck propagator (matrix_exp, PyTorch) ────── P(m_z, t)  →  WER, R(t), read disturb
                    every step differentiable  →  [4] inverse design + pulse planning
 ground truth:  NEGF (any angle)  +  3D stochastic LLG Monte Carlo
```

## Repository structure

```
mtjwm/                         the package
  params.py                    constants, device parameters, design-space bounds
  negf.py                      NEGF quantum transport (currents and spin torques)
  transport_dataset.py         Sobol sampling of the design space + NEGF runs
  transport_surrogate.py       neural-network ensemble trained on NEGF data
  fpe.py                       Fokker–Planck solver for m_z
  llg.py                       stochastic LLG (Monte Carlo) simulator
  worldmodel.py                MTJWorldModel and PhysicsOracle (exact NEGF)
  inverse_design.py            constrained inverse design and write-pulse planning
examples/                      start here
  everyday_questions.py        common device questions answered by the world model
  design_my_mtj.py             edit a wish list, get a stack recipe verified with exact NEGF
  hysteresis_loops.py          m vs current and m vs field loops
  stochastic_mtj.py            low-Δ (stochastic) MTJ: m vs time and switching statistics
mramwm/                        MRAM World Model, built on mtjwm
  transistor.py                FinFET world model: top-of-barrier (physics) and virtual-source (compact)
  cell.py                      1T-1MTJ cell: transistor and MTJ coupled at every m_z of the Fokker–Planck grid
  chip.py                      MRAM chip: array parasitics, per-bit variation, sensing, retention, ECC
  codesign.py                  co-design of MTJ, transistor and voltages against chip-level targets
mram_examples/
  transistor_iv.py             I–V curves of both transistor engines
  simulate_1gb_mram.py         analyze a 1 Gb MRAM chip (edit MY CHIP at the top)
  codesign_mram.py             co-design the MTJ, transistor and voltages for a 1 Gb chip
scripts/                       building and validating the model
  gen_transport_data.py        generate NEGF training/test data
  train_transport_surrogate.py train the neural-network ensemble
  test_negf.py                 fast NEGF solver vs dense-inverse reference
  validate_fpe.py              Fokker–Planck vs 3D stochastic LLG Monte Carlo
  check_fieldlike.py           field-like torque: full Keldysh integral vs bias-window shortcuts
data/                          NEGF training (512 devices) and test (64 devices) sets
models/                        trained ensemble weights (transport_ensemble.pt)
figures/                       output folder for plots
```

## Quick start

```bash
pip install numpy scipy torch matplotlib
python examples/everyday_questions.py
python examples/design_my_mtj.py               # ~1–5 min 
python examples/design_my_mtj.py --relaxed     # ~1–5 min (relaxed conditions)
python examples/hysteresis_loops.py
python examples/stochastic_mtj.py
python mram_examples/transistor_iv.py
python mram_examples/simulate_1gb_mram.py      # 1 Gb chip statistics, ~2–3 min
```

All commands are run from the repository root.

## Rebuilding the model from scratch

```bash
python scripts/gen_transport_data.py 512 0 data/transport_train.npz
python scripts/gen_transport_data.py 64 7 data/transport_test.npz
python scripts/train_transport_surrogate.py
python scripts/test_negf.py; python scripts/validate_fpe.py
```

Rerun this only after changing the NEGF physics, `DESIGN_BOUNDS` or the bias grid.

## Key physics choices

1. **Angular structure is exact, not learned.** In this model I(θ) = I₀ + I₁cos θ, and the transverse spin current is a∥(M − (m·M)m) + a⊥(m×M). NEGF is therefore only needed at θ = 0, π/2 and π.
2. **The field-like torque uses the full Keldysh integral.** Bias-window shortcuts give the correct damping-like torque but a wrong field-like torque. The bias-driven part is the full integral minus its V = 0 value; the V = 0 value is kept separately as interlayer exchange coupling (`a_eq`).
3. **The dynamics reduce exactly to 1D.** With the fixed layer, easy axis and field along z, m_z is a Markov process:
   du/ds = (1−u²)(r + u + h) + diffusion, with s = αγH_k t/(1+α²), r = i∥/α and h = h_z − i⊥.
   The Fokker–Planck solution reaches error rates (≈1e-9) that Monte Carlo cannot, and it is differentiable.
4. **Area scaling is analytic.** Currents scale exactly with area, so the network learns per-area quantities.
5. **Built-in trust check.** The spread of the 5-network ensemble estimates uncertainty. Inverse design penalizes it, and `PhysicsOracle` re-checks any design with exact NEGF.

## MRAM World Model

1. **FinFET world model.** Two n-FET engines calibrated to the same typical 16 nm-class FinFET targets (per fin: Ion 55 µA, Ioff 1 nA, SS 70 mV/dec, DIBL 50 mV/V): a ballistic top-of-barrier model (the NEGF ballistic limit, with backscattering and series resistance) and the MIT virtual-source compact model. Either is tabulated for fast, differentiable lookup.
2. **1T-1MTJ cell.** Because I(θ) = I₀ + I₁cos θ is exact, the transistor–MTJ current balance is solved at every m_z point of the Fokker–Planck grid. Switching therefore includes the transistor's on-resistance, word-line voltage, threshold mismatch and source degeneration.
3. **Chip.** Subarrays with bit-, source- and word-line parasitics, per-bit variation (MTJ diameter, RA, anisotropy, Pelgrom V_T), sense-amp offset, retention and ECC. The exact cell is run on a few thousand sampled bits, a small emulator learns it, and chip statistics follow by quadrature (seconds) or by evaluating every bit of a 1 Gb chip (minutes).
4. **Co-design.** MTJ stack, magnet, word-line, write and read voltages are optimized together against chip-level targets (`ChipSpec`), each checked at its worst array position.

```bash
python mram_examples/simulate_1gb_mram.py --every-bit     # also evaluate all 2^30 bits one by one
python mram_examples/simulate_1gb_mram.py --engine mvs    # compact transistor model instead of physics
python mram_examples/codesign_mram.py tob 3               # co-design a 3-fin cell (~15 min)
python mram_examples/simulate_1gb_mram.py --codesign figures/codesign_tob.json --fins 3
```

Array size, line parasitics and variation are typical values, set in `ArrayConfig` and `Variation` (`mramwm/chip.py`).

## Limitations

- The NEGF formalism assumes a single-band free-electron model.
- Domain nucleation and demagnetization (PMA assumed) haven't been incorporated in the macrospin free layer.
- Joule heating is not considered.
- Dielectric breakdown is handled only as a |V| cap.
- The network is valid inside `DESIGN_BOUNDS` and for |V| ≤ 0.6 V. Verify final designs with `PhysicsOracle`, as `examples/design_my_mtj.py` does.
- Oxide thickness uses a 0.25 Å lattice grid spacing; inverse design snaps it to the lattice and re-optimizes.
- WER below ~1e-10 is limited by float64 and grid resolution; check with `n_grid=240`.
- MRAM World Model: transistor parameters are representative, not a foundry PDK; no peripheral circuits beyond a sense-amp offset model; no self-heating or thermal crosstalk; constant-voltage pulses.

### Calibration to measured MRAM data
The default model is pure NEGF + macrospin Fokker–Planck. To enhance the accuracy for various figure-of-merits, including write-error-rate, enable the calibration fitted to IBM–Samsung CoFeB/MgO arrays (IEDM 2020):

    from mtjwm.worldmodel import MTJWorldModel, Magnet, TorqueCalibration, IBM2020
    wm  = MTJWorldModel(TorqueCalibration(ens, k_neg=IBM2020["k_neg"], k_pos=IBM2020["k_pos"], c_pos=IBM2020["c_pos"]))
    mag = Magnet(..., xi1=IBM2020["xi1"], xi2=IBM2020["xi2"])

It adds a bias-dependent anisotropy (VCMA + self-heating) and a bias correction to the NEGF spin torque.

## License

Copyright (c) 2026 DeviceAlchemy LLC. Developed by DeviceAlchemy.ai. Code author: Shehrin Sayed, Ph.D.

Released under the [PolyForm Noncommercial License 1.0.0](LICENSE). Free for research, academic and personal non-commercial use. Commercial use requires a separate license from DeviceAlchemy.ai.

## Citation

If you use this code in your research, please cite it (a paper is in preparation; citation details will be added here).
