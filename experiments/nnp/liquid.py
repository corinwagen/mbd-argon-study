"""Score liquid energies and exhaustively separate signed dimer and higher-body errors."""

import argparse

import numpy as np
from clusters import DATA, dimer_correction, dipole_strength
from model import EPSILON_KCAL_MOL, Potential
from scipy.stats import t

from mbd_argon_study.oscillator import RC, SIGMA_A, evaluate


def signed_dimers(positions, boxes, model):
    """Total isolated dimer energies per atom inside 6 Å and between 6 and 8.33 Å."""
    frames, atoms = positions.shape[:2]
    i, j = np.triu_indices(atoms, 1)
    totals = np.zeros((frames, 2, 2))  # frame, exact/network, inner/outer
    for index, (xyz, box) in enumerate(zip(positions, boxes, strict=True)):
        delta = xyz[j] - xyz[i]
        delta -= box * np.rint(delta / box)
        r = np.linalg.norm(delta, axis=1) / SIGMA_A
        r = r[r < RC]
        inner = r < 6 / SIGMA_A
        inv6 = r**-6
        lj = 4 * (inv6**2 - inv6 - RC**-12 + RC**-6)
        ref = lj + dimer_correction(dipole_strength(r))
        pairs = np.zeros((inner.sum(), 2, 3))
        pairs[:, 1, 0] = r[inner]
        totals[index, 0] = [ref[inner].sum(), ref[~inner].sum()]
        totals[index, 1, 0] = model.energy(pairs, 0).sum()
    return totals * (EPSILON_KCAL_MOL / atoms)


def liquid(verify_labels):
    with np.load(DATA / "liquid-1000.npz") as z:
        positions, boxes, seed = z["positions_A"], z["box_A"], z["replica"]
        labels, names = z["energy_kcal_mol_per_atom"], z["reference_models"].tolist()
    atoms = positions.shape[1]
    if verify_labels:
        for xyz, box, column in zip(positions, boxes, labels.T, strict=True):
            evaluated = evaluate(xyz / SIGMA_A, box / SIGMA_A)
            pred = [evaluated[key][0] for key in (2, 3, 4, 5, 6, 8, "exact")]
            np.testing.assert_allclose(
                np.array(pred) * EPSILON_KCAL_MOL / atoms, column, rtol=0, atol=1e-9
            )
        print("Verified all oscillator energy labels on 1,000 structures.")
    model = Potential()
    network = model.energy(positions / SIGMA_A, boxes / SIGMA_A) * EPSILON_KCAL_MOL / atoms
    full = labels[names.index("mbd")]
    print("Energy errors, kcal/mol per atom (1,000 frames)")
    print("model              MAE          RMSE          bias")
    for name, values in [*zip(names, labels, strict=True), ("nnp", network)]:
        err = values - full
        print(
            f"{name:10s} {np.abs(err).mean():12.7g} {np.sqrt(np.mean(err * err)):12.7g} "
            f"{err.mean():12.7g}"
        )
    dimers = signed_dimers(positions, boxes, model)
    total_error = network - full
    inner, outer = (dimers[:, 1] - dimers[:, 0]).T
    pair_error = inner + outer
    net_higher = total_error - pair_error
    print("\nSigned NNP minus MBD error (kcal/mol/atom), mean ± 95% half-width")
    for name, values in [
        ("dimers <6 Å", inner),
        ("dimers 6–8.33 Å", outer),
        ("all dimers", pair_error),
        ("all terms >=3 atoms", net_higher),
        ("whole liquid", total_error),
    ]:
        means = [values[seed == s].mean() for s in np.unique(seed)]
        half = t.ppf(0.975, len(means) - 1) * np.std(means, ddof=1) / np.sqrt(len(means))
        print(f"{name:21s} {np.mean(means):+.8f} ± {half:.8f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify-labels",
        action="store_true",
        help="Recompute all six order labels and full MBD from each saved geometry",
    )
    liquid(cli.parse_args().verify_labels)
