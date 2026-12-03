"""Summarize isolated triple and quartet energies or regenerate the samples from coordinates."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from cluster_sampling import sample_groups
from model import EPSILON_KCAL_MOL, HERE, Potential
from scipy.stats import t

from mbd_argon_study.oscillator import ALPHA, RC, SIGMA_A, SWITCH_WIDTH

DATA = HERE / "data"


def correction(eigenvalues):
    """All-orders energy above power two, rationalized for weak coupling."""
    root = np.sqrt(1 + eigenvalues)
    residual = eigenvalues**3 * (root + 3) / (8 * (root + 1) ** 3)
    return 8 / (3 * ALPHA**2) * residual.sum(axis=-1)


def dipole_strength(r):
    switch = np.clip((RC - r) / SWITCH_WIDTH, 0, 1)
    return ALPHA * switch**3 * (10 + switch * (-15 + 6 * switch)) / r**3


def dimer_correction(g):
    z = np.stack((g, -g), axis=-1)
    return 2 * correction(z) + correction(2 * z)


def score(x, box, model):
    """Connected subset increments in kcal/mol per group, with periodic edges in sigma."""
    batch, k = x.shape[:2]
    i, j = np.triu_indices(k, 1)
    delta = x[:, j] - x[:, i]
    delta -= box * np.rint(delta / box)
    r = np.linalg.norm(delta, axis=-1)
    unit = delta / r[..., None]
    g = dipole_strength(r)
    block = g[..., None, None] * (np.eye(3) - 3 * unit[..., :, None] * unit[..., None, :])
    matrix = np.zeros((batch, k, 3, k, 3))
    matrix[:, i, :, j, :] = matrix[:, j, :, i, :] = block.swapaxes(0, 1)
    matrix = matrix.reshape(batch, 3 * k, 3 * k)
    distance = np.zeros((batch, k, k))
    distance[:, i, j] = distance[:, j, i] = r
    star = distance.max(axis=2).min(axis=1) * SIGMA_A
    # The pair-additive LJ energy cancels exactly for k>=3.
    ref = (-1) ** (k - 2) * dimer_correction(g).sum(axis=1)
    neural = np.zeros(batch)
    for n in range(2, k + 1):
        subsets = np.array(list(combinations(range(k), n)))
        sign = (-1) ** (k - n)
        if n > 2:
            cols = (3 * subsets[:, :, None] + np.arange(3)).reshape(len(subsets), 3 * n)
            submatrix = matrix[:, cols[:, :, None], cols[:, None, :]]
            ref += sign * correction(np.linalg.eigvalsh(submatrix)).sum(axis=1)
        xyz = x[:, subsets].reshape(-1, n, 3)
        cells = np.broadcast_to(box, (len(xyz), 3))
        neural += sign * model.energy(xyz, cells).reshape(batch, -1).sum(axis=1)
    neural[star >= 6] = 0.0
    return dict(
        mbd=ref * EPSILON_KCAL_MOL,
        nnp_full=neural * EPSILON_KCAL_MOL,
        min_star_radius_A=star,
        mean_distance_A=r.mean(axis=1) * SIGMA_A,
    )


def rebuild(directory, frames):
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve() == DATA.resolve():
        raise ValueError("Choose a separate output directory for rebuilt data")
    with np.load(DATA / "liquid-1000.npz") as z:
        positions, boxes = z["positions_A"], z["box_A"]
    model = Potential()
    by_order = {3: [], 4: []}
    for frame in range(frames):
        xyz, box = positions[frame], boxes[frame]
        for order, groups, weights in sample_groups(frame, xyz, box):
            increments = score(xyz[groups] / SIGMA_A, box / SIGMA_A, model)
            by_order[order].append(
                dict(
                    frame=np.full(len(groups), frame, dtype=np.int16),
                    atoms=groups.astype(np.int16),
                    weight=weights,
                    **increments,
                )
            )
    for order, chunks in by_order.items():
        result = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
        np.savez_compressed(directory / f"clusters-{order}.npz", **result)
        # Independent check against the released sample and its measured subset energies.
        with np.load(DATA / f"clusters-{order}.npz") as original:
            for field, values in result.items():
                expected = original[field][: len(values)]
                if field in ("frame", "atoms"):
                    np.testing.assert_array_equal(values, expected)
                else:
                    np.testing.assert_allclose(values, expected, rtol=1e-11, atol=3e-13)


def estimate(values, seed):
    w, signal = values["weight"], np.abs(values["mbd"])
    within = values["min_star_radius_A"] < 6

    def share(keep):
        energy = w[keep] * signal[keep]
        return np.average(within[keep], weights=energy)

    mean = share(np.ones(len(w), dtype=bool))
    delete = np.array([share(seed != s) for s in np.unique(seed)])
    n = len(delete)
    error = (
        t.ppf(0.975, n - 1) * np.sqrt((n - 1) / n) * np.linalg.norm(delete - delete.mean())
        if n > 1
        else float("nan")
    )
    print(
        f"  Absolute MBD energy within one 6 Å neighborhood: {100 * mean:.2f}% ± {100 * error:.2f}%"
    )
    if values["atoms"].shape[1] == 4:
        large = signal >= 1e-4
        captured = np.abs(values["nnp_full"] - values["mbd"]) <= 0.25 * signal
        print(
            f"  Among quartets with |V| >= 1e-4 kcal/mol, "
            f"{100 * np.average(within[large], weights=w[large]):.2f}% fit within 6 Å "
            f"and {100 * np.average(captured[large], weights=w[large]):.2f}% "
            "have a connected energy within 25%"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--rebuild", type=Path, help="Regenerate groups, weights and subset scores here"
    )
    cli.add_argument("--frames", type=int, default=1000, help="Use the first N frames in a rebuild")
    args = cli.parse_args()
    if not 1 <= args.frames <= 1000 or (args.frames != 1000 and not args.rebuild):
        cli.error("--frames 1..1000 applies to --rebuild")
    if args.rebuild:
        rebuild(args.rebuild, args.frames)
    with np.load(DATA / "liquid-1000.npz") as archive:
        replica = archive["replica"]
    for order in (3, 4):
        with np.load((args.rebuild or DATA) / f"clusters-{order}.npz") as values:
            print(f"{len(values['frame']):,} sampled groups of {order} atoms")
            estimate(values, replica[values["frame"]])
