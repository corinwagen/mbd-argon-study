# Liquid argon at 102 K

The 108-atom cell samples a compressed liquid at reduced temperature 0.85 and pressure 0.5 (21.1 MPa, about 208 atm). Every oscillator model retains the shifted Lennard–Jones pair interaction. The labels 3, 4, 5, 6 and 8 count powers of the dipole coupling in the cumulative energy. `full` sums all orders at the same 8.33 Å cutoff, and `nnp` predicts the total energy using the 6 Å [local network](../nnp).

## Replay the estimates

Run these commands from the repository root with the project environment active.

```bash
python experiments/liquid/npt.py
python experiments/liquid/transport.py
```

[Density](results/density.csv) and [RDF](results/rdf.csv) include two samples. The order comparison uses eight independent NPT replica groups (`all`). The neural comparison and the densities used to initialize every MD model use the same four held-out groups, seeds 4–7 (`heldout`). Reduced density is Nσ³/V, with σ = 3.4 Å. The mass-density column uses 39.948 g/mol. For the paired percentage, we compute each model’s fractional difference from full MBD within each group before averaging. The RDF uses an ideal-gas normalization with N(N − 1) ordered pairs. The reported half-widths use a pointwise 95% Student interval across replicas.

The order-2 liquid is 7.55% denser than full MBD across all eight groups, and the order-3 liquid is 2.48% less dense. On the four held-out groups, full MBD gives a reduced density of 0.707495 and the local network gives 0.706715.

[Transport](results/transport.csv) uses eight independent fixed-volume trajectories per model at the corresponding held-out mean density. Self-diffusion comes from one sixth of the slope of unwrapped mean-square displacement over 6.45–25.82 ps. Viscosity comes from the Green–Kubo integral of the stress autocorrelation. We average five components of the symmetric traceless pressure tensor and the running integral over 4.30–8.61 ps. The diffusion coefficients refer to this periodic box. Full MBD gives D = 4.41 ± 0.12 × 10⁻⁹ m²/s and η = 0.109 ± 0.007 mPa s. The local network gives 4.34 ± 0.11 and 0.112 ± 0.011 in the same units.

## Generate trajectories

The following commands require a C++17 compiler on Linux or macOS and the installed `mbd_argon_study` package. The first command selects one production replica. The second estimates its diffusion coefficient and viscosity. Seeds 100 through 107 are available for each model.

```bash
python experiments/liquid/md.py nnp 100 /tmp/argon-nnp-100.npz
python experiments/liquid/transport.py --trajectory /tmp/argon-nnp-100.npz
python experiments/liquid/npt.py --regenerate --data /tmp/argon-new-npt.npz --out /tmp/argon-new-results
```

The NPT generator melts an FCC seed for 1,200 sweeps, equilibrates for 3,000 sweeps, then saves every 32nd sweep over 12,000 production sweeps. Each group covers three LJ windows with an additional energy bN(ρ*)² and b = 0, 0.40, and 0.85. MBAR combines the windows before reweighting the frame energies to each target. The generator creates 9,000 structures and diagonalizes a 324 × 324 matrix for each. Monte Carlo sampling and long trajectories can differ between compilers and floating-point libraries.

The MD generator scales an archived MC frame to the assigned density, prepares velocities and thermostats the liquid for 33 ps. An independent eight-replica pilot calibrated the energy that gives a mean kinetic temperature of 102 K for each model. After resetting the kinetic energy and settling for 8 ps, production runs for 330 ps in NVE. The 8.61 fs inner step advances LJ forces and the 51.63 fs outer step updates each oscillator correction. The pure network uses velocity Verlet with its complete forces every 8.61 fs. Instantaneous pressure includes the kinetic tensor and the analytic configurational virial.

## Archived inputs

| File | Contents |
| --- | --- |
| [npt.npz](data/npt.npz) | Per-frame box lengths, unique-pair shell counts and total-energy differences from LJ in ε; axes are replica, bias window, frame, and shell or model. The NNP column is populated for the four held-out groups. |
| [md_starts.npz](data/md_starts.npz) | Unscaled Cartesian coordinates, cubic box length in σ, and source-frame index for each production seed. |
| [nve_targets.csv](data/nve_targets.csv) | Target density, calibrated energy per particle in ε, and pilot temperature range for each model. |
| [correlations.npz](data/correlations.npz) | All-origin mean-square displacement in σ² and stress autocorrelation multiplied by V/T* in reduced units, for every model and seed at the native lag spacing. Both arrays extend through the last lag needed by the estimator. |

The compact time correlations preserve the original displacement and stress estimators without distributing each full production trajectory. `md.py` writes a new trajectory with unwrapped displacements and all six pressure components, which `transport.py` reduces by the same procedure.
