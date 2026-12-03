# Phase equilibrium and crystalline argon

From the repository root:

```sh
uv run python experiments/equilibrium/run.py
uv run python experiments/equilibrium/virials.py --temperature .65 --output build/virials.csv
uv run python experiments/equilibrium/sampling/sample.py fcc_500_0_0 --output build/fcc
uv run python experiments/equilibrium/sampling/shear.py build/fcc/fcc_500_0_0.npz --frames 1 --out build/fcc/shear.npz
```

The first command reproduces the [coexistence temperatures](results/coexistence.csv), [phase curves](results/curves.csv), [vapor pressures](results/vapor-pressure.csv), and [crystal properties](results/crystal.csv) from the [archived samples](data). The other commands regenerate gas virials, a crystal trajectory, and its strain energies. The sampling driver accepts the named windows in [the manifest](data/sampling-windows.csv).

**Fusion.** Phase-restricted multistate Bennett acceptance ratio (MBAR) gives the free-energy changes in the FCC solid and liquid relative to an LJ coexistence point. The reference uses the shifted 2.5σ potential at reduced temperature 0.600 and pressure −0.212. Per-frame energies transfer that calibration to the study’s √6σ cutoff. Their Gibbs free-energy crossing gives the melting temperature. The order comparison pools five 256-atom replica groups. The NNP comparison averages four independent 500-atom crossing temperatures. [Pedersen, Table I](https://arxiv.org/abs/1303.5165)

**Vaporization.** The 108-atom liquid is calibrated to the 2.5σ LJ saturation pressure at reduced temperature 0.65, with the cutoff change included by free-energy perturbation. The liquid and vapor chemical potentials are equated using each model’s second and third gas virial coefficients. The normal boiling point is the 1-atm crossing. Four matched replicas define the diagram. Fusion and vaporization meet at the triple point, where the sublimation free energy is aligned with the vapor. [Vrabec et al., Eq. 3](https://doi.org/10.1080/00268970600556774)

**Solid.** At 56.4 K and 1 atm, density comes from mean volume, the bulk modulus from volume fluctuations, and volumetric expansion from the covariance of volume and enthalpy. The 500-atom shear moduli use positive and negative volume-preserving deformations of magnitude 0.003 in three cubic directions. The archived energies and strain differences allow reanalysis without redoing the eigensolves. Across-replica intervals describe sampling variation conditional on the reference calibration.
