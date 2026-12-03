# A 6 Å neural potential trained on model argon

The network predicts the total energy of an argon configuration from the positions and periodic box. Its reference is shifted Lennard–Jones argon plus the all-orders coupled-dipole correction. The test RMSE is **0.000730 kcal/mol per atom** across gas, liquid and FCC structures. On a separate set of 1,000 full-MBD liquid snapshots at 102 K it is **0.000872 kcal/mol per atom**.

## Reproduction

Run these commands from the repository root after installing the project with `uv sync --frozen`. The CPU descriptor code builds in a temporary directory. A C++17 compiler (`c++` or `CXX`), Python, NumPy and SciPy are required. The code supports macOS and Linux. The replay was tested on Apple Silicon.

```sh
uv run python experiments/nnp/train.py test
uv run python experiments/nnp/train.py train --weights refit.npz
uv run python experiments/nnp/train.py test --weights refit.npz
uv run python experiments/nnp/liquid.py --verify-labels
uv run python experiments/nnp/clusters.py
uv run python experiments/nnp/clusters.py --rebuild build/argon-clusters
```

The first command scores all 3,424 test structures using the supplied [checkpoint](weights.npz). The next two fit every weight from scratch and score the selected checkpoint. The last command repeats the random group selection, importance weighting and subset energy calculations for all 1,000 liquid frames. It compares the new cluster indices, weights and energies with the published arrays. For a quick check, add `--frames 4`. Setting `OPENBLAS_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1` reduces threading overhead for these small matrices.

## Architecture and optimization

Each atom contributes 13 radial neighbor sums, using nine Gaussians and four inverse powers, and 12 angular invariants from contractions of vector and quadrupole moments over three radial channels. All 25 features switch smoothly to zero at 6 Å. Dividing them by their training RMS produces an atomic input vector $x_i$. A linear readout and eight tanh units give the energy

$$
E = \sum_i \left[x_i\cdot a + v\cdot\{\tanh(x_i W+b)-\tanh b\}\right].
$$

The 25 linear coefficients, 200 entries of $W$, eight biases and eight output weights total 241 trainable parameters. An isolated atom has zero energy. The model uses only atoms in the central site's neighborhood and carries no charges. The reference descriptor implementation checks every pair when finding those neighbors.

The training target is one total energy per structure divided by its atom count. Damped Gauss–Newton steps fit successively larger subsets with a small parameter penalty. The validation RMSE selects the checkpoint. Training uses energy labels alone. [Descriptor implementation](descriptors.cpp) · [Potential](model.py) · [Training procedure](train.py) · [Held-out errors by trajectory family](heldout.json)

For inference from this directory, `Potential.energy` accepts a batch of positions in units of σ = 3.4 Å and box lengths in the same units. It returns total energies in ε = 0.238464511 kcal/mol.

```python
import numpy as np
from model import Potential

positions_A = np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
energy_epsilon = Potential().energy(positions_A / 3.4, box=0.0)[0]
```

## Corpus

| Family | Sites | Training | Validation | Test |
|---|---:|---:|---:|---:|
| Gas, three NVT states | 32 | 1,440 | 240 | 480 |
| Liquid, three 102 K NPT windows | 108 | 2,700 | 360 | 1,440 |
| Liquid, 75 K at fixed density | 108 | 720 | 120 | 480 |
| Liquid, melting windows | 256 | 896 | 256 | 512 |
| FCC, melting windows | 256 | 896 | 256 | 512 |
| **Total** | | **6,652** | **1,232** | **3,424** |

The split follows complete Monte Carlo replicas within each trajectory family. For gas and 108-atom liquid, replicas 0–2 supply training, replica 3 validation and the higher-numbered replicas the test set. For the melting ensembles replicas 0–1 supply training, replica 2 validation and replicas 3–4 the test set. The temperature and density ranges therefore overlap across the splits. The 130 trajectory windows contribute 53 training, 23 validation and 54 test windows.

- The gas used 32 atoms at $(T^*,\rho^*)=(0.58,0.0042),(0.70,0.0035),(0.80,0.0125)$. Each of six fixed-volume pairwise-LJ chains per state mixed local translations and uniform relocations. After 800 sweeps it saved 300 frames at 20-sweep intervals. Each retained training window contributes 160 frames.
- The warm liquid used 108 atoms at $T^*=0.85$ and $P^*=0.5$, or 102 K and 21.08 MPa. Three NPT windows sampled potential-energy biases $bN(\rho^*)^2$ with $b=0,0.40,0.85$. Each window supplied eight replicas. Each chain saved 375 frames over 12,000 production sweeps, of which 300 per training replica were selected. The stored physical energy excludes the sampling bias. [Isobaric sampler](../liquid/npt.py)
- The 75 K liquid used $N=108$, $T^*=0.625$ and $\rho^*=0.86$. Eight fixed-volume liquid-start chains melted for 1,800 sweeps at $T^*=1.8$, cooled for 600 sweeps and equilibrated for another 1,600. Each saved 300 frames over 6,000 production sweeps. The training replicas contribute 240 sampled frames each. The gas and cold-liquid generator recovers an individual original window, including the retained frame indices. [Sampling code](sampling/generate.py)
- The 256-atom simulations sampled separate FCC and liquid basins. In each phase, five windows at $P^*=0.002404$ used $(T^*,b)=(0.620,0),(0.606,0.20),(0.587,0.43),(0.568,0.66),(0.550,0.90)$. Three unbiased windows used $(T^*,P^*)=(0.600,-0.212),(0.651,0.365),(0.700,0.928)$. Each window saved 150 frames at 30-sweep intervals, with 56 retained per training replica. [Melting sampler](../equilibrium/sampling/sample.py)

To regenerate an individual gas or cold-liquid window, run the sampling script from the repository root.

```sh
uv run python experiments/nnp/sampling/generate.py gas --replica 0 --state 0 --out build/nnp-sampling
uv run python experiments/nnp/sampling/generate.py cold --replica 0 --out build/nnp-sampling
```

The [manifest](data/manifest.csv) gives the archive, starting offset, count, family, replica and original window for each segment. Each split has one NPZ per cell size. `positions_sigma` and `box_sigma` hold the coordinates and cubic box, `source_frame` the evenly spaced original record indices, and `energy_epsilon` the total oscillator-model energy. The positions preserve the original descriptor inputs, float64 for 108 atoms and float32 for 32 or 256 atoms. Some labels in the latter groups were evaluated before rounding the coordinates to float32. Features are recomputed on demand and rounded to float32 before fitting, as in the original training.

## What the liquid energy conceals

The [liquid archive](data/liquid-1000.npz) contains 125 snapshots from each of eight separate 108-atom NVE trajectories started at the full-MBD liquid density at 102 K. It records positions and box lengths in Å, replica and source-frame identifiers, times in ps, and seven physical energy labels in kcal/mol per atom. The analysis recomputes the network energy on each snapshot. The optional `--verify-labels` flag recomputes all oscillator orders from the same coordinates. [Liquid analysis](liquid.py)

Over the 1,000 frames, the network misses 0.09899 kcal/mol per atom of dimer attraction between 6 and 8.33 Å and overbinds by 0.04625 inside 6 Å. Subtracting the exhaustive dimer sum from the total energy gives the signed contribution from all groups of three or more sites. The resulting dimer error of +0.05274 and higher-body error of −0.05266 nearly cancel. Their sum is the mean signed error, +0.000076 kcal/mol per atom.

For isolated triples and quartets we evaluate each connected energy by inclusion–exclusion over all subsets, holding the original cell and removing the surrounding atoms. We define a group as geometrically accessible when **one member lies within 6 Å of every other member**. We estimate the accessible share of absolute reference energy by summing $w_S |V_S|$ over accessible groups and dividing by the same sum over all sampled groups. Each group has a multiple-importance weight $w_S$ from its probability under uniform, neighbor-based and random-walk proposals. The estimates are **88.56 ± 0.63% for triples** and **67.23 ± 1.37% for quartets**. The uncertainties are 95% delete-one-trajectory jackknife half-widths.

Among quartets with $|V_S|\ge10^{-4}$ kcal/mol, 91.07% fit around one atom, while 1.67% have a neural connected energy within 25% of the reference. Each cluster NPZ stores the parent frame, atom indices, count weight, mean pair distance and smallest enclosing member-centered radius in Å, and the two connected energies in kcal/mol per group. [Triple measurements](data/clusters-3.npz) · [Quartet measurements](data/clusters-4.npz) · [Analysis and regeneration](clusters.py)
