# Many-Body Dispersion in Argon

Code, data, and figures for the argon study. Pairwise Lennard–Jones raises the model’s normal melting point by 10.83 K relative to full many-body dispersion (MBD). Including third order moves it 2.95 K below full MBD. A 241-parameter neural potential with a 6 Å cutoff reproduces the melting point to 0.08 K.

| Experiment | Contents |
| --- | --- |
| [Phase equilibrium and FCC solid](experiments/equilibrium) | Coexistence, vapor pressure, crystal density, elastic moduli, and volumetric thermal expansion |
| [Liquid](experiments/liquid) | Density, radial distribution functions, self-diffusion, and shear viscosity |
| [Local neural potential](experiments/nnp) | Training structures, weights, held-out errors, cluster energies, and cancellation between body orders |
| [Blog figures](figures) | Ten 300 dpi PNGs rendered from the experiment tables |

## Reproduce

Install [uv](https://docs.astral.sh/uv/) and a C++17 compiler for the neural descriptors and simulation drivers. From the checkout:

```sh
uv sync --locked
uv run pytest -q
uv run python experiments/nnp/train.py test
uv run python figures/render.py --out build/figures
```

The experiment directories give commands to analyze the archived samples and repeat the calculations. The source distribution contains the study and data. The Python wheel contains the oscillator evaluator.

## Model

All oscillator models use the same shifted 12–6 Lennard–Jones pair potential, with σ = 3.4 Å, ε/kB = 120 K, and a cutoff of √6 σ (8.33 Å). Each Ar site has an isotropic oscillator with polarizability 1.64 Å³. Its frequency matches the LJ dispersion coefficient. The oscillator’s second-order contribution is subtracted before its zero-point energy shift is added to LJ. Orders 3, 4, 5, 6, and 8 truncate this correction in powers of the dipole coupling. The separate cluster analysis counts distinct atoms. The neural potential learns total energies directly from local atomic neighborhoods.

Full MBD is the all-orders reference for this finite-range model. The crystal is FCC. The liquid comparison uses 102 K and 21.08 MPa. Training uses energies from 6,652 gas, liquid, and solid configurations, with separate replicas for validation and testing.
