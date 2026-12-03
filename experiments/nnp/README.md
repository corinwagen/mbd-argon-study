# A 6 Å network for model argon

This 241-parameter network learns the total oscillator-model energy from atomic positions. It uses 13 radial neighbor sums and 12 angular invariants. A linear readout and eight tanh units act on each atom’s normalized features. Summing their outputs gives the structure energy. Charges and message passing are absent. An isolated atom has zero energy. [Network](model.py) · [Descriptor implementation](descriptors.cpp)

## Run

From the repository root with `uv sync --frozen` and a C++17 compiler:

```sh
uv run python experiments/nnp/train.py test
uv run python experiments/nnp/train.py train --weights build/refit.npz
uv run python experiments/nnp/train.py test --weights build/refit.npz
uv run python experiments/nnp/liquid.py --verify-labels
uv run python experiments/nnp/clusters.py
uv run python experiments/nnp/clusters.py --rebuild build/argon-clusters
```

The cluster rebuild redraws the samples from the shipped coordinates and verifies their indices, weights and energies. For a quick check use `--rebuild build/argon-clusters-small --frames 4`. The CPU code builds its descriptor library in a temporary folder. The replay was tested on Apple Silicon. Setting `OPENBLAS_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1` reduces threading overhead.

For a batch of positions and box lengths in units of σ = 3.4 Å, `Potential().energy(positions, box)` returns total structure energies in ε = 0.238464511 kcal/mol. Zero box lengths select nonperiodic axes.

## Corpus

| Ensemble | Sites | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Gas, three NVT states | 32 | 1,440 | 240 | 480 |
| Liquid, 102 K NPT | 108 | 2,700 | 360 | 1,440 |
| Liquid, 75 K NVT | 108 | 720 | 120 | 480 |
| Liquid, melting windows | 256 | 896 | 256 | 512 |
| FCC, melting windows | 256 | 896 | 256 | 512 |
| **Total** | | **6,652** | **1,232** | **3,424** |

We split complete Monte Carlo replicas within each family. The three gas states used reduced temperature and density pairs (0.58, 0.0042), (0.70, 0.0035) and (0.80, 0.0125). The 75 K liquid was melted, cooled and sampled at reduced density 0.86. The 102 K simulations sampled 21.08 MPa with three density-bias windows. Eight windows per phase supplied the 256-atom FCC and liquid structures at 66–84 K. [Gas and 75 K sampler](sampling/generate.py) · [102 K sampler](../liquid/npt.py) · [Melting sampler](../equilibrium/sampling/sample.py)

```sh
uv run python experiments/nnp/sampling/generate.py gas --replica 0 --state 0 --out build/nnp-sampling
uv run python experiments/nnp/sampling/generate.py cold --replica 0 --out build/nnp-sampling
```

The [manifest](data/manifest.csv) maps trajectory names and replica numbers to contiguous rows of each NPZ. The fields are `positions_sigma`, `box_sigma`, `source_frame` and `energy_epsilon`. The 108-atom coordinates retain float64 precision. The 32- and 256-atom descriptor inputs were stored as float32 after labeling. Training recomputes the descriptors and fits all weights using energy-per-atom labels and damped Gauss–Newton steps. Validation RMSE selects the [checkpoint](weights.npz). The mixed-phase test RMSE is **0.000730 kcal/mol per atom**. [Errors by family](heldout.json)

## Liquid and isolated groups

The [liquid archive](data/liquid-1000.npz) contains 125 frames from each of eight separate full-MBD trajectories at 102 K, with coordinates and boxes in Å, replica and frame indices, times in ps, and labels in kcal/mol per atom. The network’s RMSE on these frames is **0.000872 kcal/mol per atom**. Exhaustive dimer energies give a mean signed NNP error of **+0.05274**. Subtracting all dimers from each total energy gives **−0.05266** for three and more sites combined. [Liquid analysis](liquid.py)

A triple or quartet lies within reach when one member has every other member within 6 Å. Inclusion–exclusion gives each isolated group’s connected energy. Its absolute magnitude, multiplied by its sampling weight, gives the group’s contribution to the reported energy share. **88.6%** of absolute triple energy and **67.2%** of absolute quartet energy lie within reach. The cluster archives store frame and atom indices, importance weights, mean pair distance and minimum member-centered radius in Å, and both connected energies in kcal/mol per group. [Triple measurements](data/clusters-3.npz) · [Quartet measurements](data/clusters-4.npz) · [Sampling and scoring](clusters.py)
