"""Train all weights on total energies per atom or evaluate the shipped checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from model import EPSILON_KCAL_MOL, HERE, D, H, Potential, features
from scipy.linalg import solve

DATA = HERE / "data"
BATCH = 128
PARAMETERS = D + H + D * H + H


def blocks(split):
    """Build the features used in the original fit, preserving the archive precision."""
    with (DATA / "manifest.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == split]
    groups = {}
    for archive in dict.fromkeys(row["archive"] for row in rows):
        with np.load(DATA / archive) as data:
            xyz, box = data["positions_sigma"], data["box_sigma"]
            count, atoms = xyz.shape[:2]
            label = data["energy_epsilon"] / atoms
        raw = np.empty((count, atoms, D), dtype=np.float32)
        for start in range(0, count, BATCH):
            chunk = slice(start, start + BATCH)
            raw[chunk] = features(xyz[chunk], box[chunk])
        groups[atoms] = (raw, label)
    return groups


def unpack(params):
    return params[:D], params[D : D + H], params[D + H : -H].reshape(D, H), params[-H:]


def normalize(train, validation):
    count = sum(len(raw) * n for n, (raw, _) in train.items())
    moment = sum(np.einsum("ijk,ijk->k", raw, raw, dtype=float) for raw, _ in train.values())
    scale = np.maximum(np.sqrt(moment / count), 1e-5)
    for groups in (train, validation):
        for atoms, (raw, label) in groups.items():
            groups[atoms] = (raw / scale, label)
    return scale


def system(groups, params, jacobian=False):
    """Structure-mean energy residual and optional analytic parameter Jacobian."""
    linear, v, w, bias = unpack(params)
    residuals, derivatives = [], []
    origin = np.tanh(bias)
    for atoms, (data, target) in groups.items():
        for start in range(0, len(data), BATCH):
            chunk = slice(start, start + BATCH)
            x = data[chunk]
            mean = x.mean(axis=1)
            hidden = np.tanh(x @ w + bias)
            shifted = hidden.mean(axis=1) - origin
            predicted = mean @ linear + shifted @ v
            residuals.append(predicted - target[chunk])
            if jacobian:
                slope = (1 - hidden * hidden) * v / atoms
                dw = x.swapaxes(1, 2) @ slope
                db = slope.sum(axis=1) - (1 - origin * origin) * v
                derivatives.append(np.column_stack((mean, shifted, dw.reshape(len(x), -1), db)))
    return np.concatenate(residuals), np.vstack(derivatives) if jacobian else None


def choose_subset(groups, count, seed):
    size = sum(len(raw) for raw, _ in groups.values())
    if count >= size:
        return groups
    rng = np.random.default_rng(seed)
    result = {}
    for atoms, (raw, target) in groups.items():
        selected = rng.choice(len(raw), max(2, round(count * len(raw) / size)), replace=False)
        selected.sort()
        result[atoms] = (raw[selected], target[selected])
    return result


def initialize(train):
    rng = np.random.default_rng(20261202)
    params = np.zeros(PARAMETERS)
    _, v, w, bias = unpack(params)
    w[:] = rng.normal(0, 0.37 / np.sqrt(D), (D, H))
    bias[:] = rng.normal(0, 0.35, H)
    v[:] = 0.01
    residual, design = system(train, params, jacobian=True)
    design = design[:, : D + H]
    ridge = 1e-7 * len(design)
    step = solve(design.T @ design + ridge * np.eye(D + H), -design.T @ residual, assume_a="pos")
    params[: D + H] += step
    return params


def fit(output):
    train, validation = blocks("train"), blocks("validation")
    scale = normalize(train, validation)
    best = initialize(train)
    best_score = np.sqrt(np.mean(system(validation, best)[0] ** 2))
    reg = np.r_[np.full(D + H, 1e-9), np.full(D * H + H, 1e-8)]
    for stage, (size, steps) in enumerate(((800, 18), (2600, 16), (100000, 140)), 1):
        group = choose_subset(train, size, 1000 + stage)
        params = best.copy()
        damping = 1e-3
        for step in range(steps):
            residual, jac = system(group, params, jacobian=True)
            curvature = (jac.T @ jac) / len(jac)
            gradient = jac.T @ residual / len(jac)
            scale_h = np.maximum(np.diag(curvature).copy(), 1e-7)
            loss = np.mean(residual**2) + reg @ (params * params)
            for _ in range(9):
                direction = solve(
                    curvature + np.diag(damping * scale_h + reg),
                    -(gradient + params * reg),
                    assume_a="pos",
                )
                trial = params + direction
                errors, _ = system(group, trial)
                if np.mean(errors**2) + reg @ (trial * trial) < loss:
                    params = trial
                    damping = max(damping * 0.45, 2e-9)
                    break
                damping *= 5
            else:
                break
            if step % 3 == 2 or step == steps - 1:
                score = np.sqrt(np.mean(system(validation, params)[0] ** 2))
                if score < best_score:
                    best_score, best = score, params.copy()
        print(f"Stage {stage}: validation RMSE {best_score:.9g} epsilon/atom", flush=True)
    linear, v, w, bias = unpack(best)
    np.savez(output, linear=linear, v=v, w=w, bias=bias, scale=scale)


def evaluate(path):
    model = Potential(path)
    errors = []
    for atoms, (raw, labels) in blocks("test").items():
        errors.extend(model.predict_features(raw) / atoms - labels)
    rmse = np.sqrt(np.mean(np.square(errors)))
    print(
        f"{len(errors):,} test frames: RMSE {rmse:.9g} epsilon/atom "
        f"= {rmse * EPSILON_KCAL_MOL:.9g} kcal/mol/atom"
    )
    if path.resolve() == (HERE / "weights.npz").resolve():
        expected = json.loads((HERE / "heldout.json").read_text())["all"]
        assert len(errors) == expected["frames"]
        np.testing.assert_allclose(rmse, expected["energy_rmse_epsilon_per_atom"], rtol=2e-7)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["train", "test"])
    cli.add_argument("--weights", type=Path, help="Train to or evaluate this .npz checkpoint")
    args = cli.parse_args()
    if args.action == "train":
        output = args.weights or Path("build/refit.npz")
        if output.resolve() == (HERE / "weights.npz").resolve():
            cli.error("The shipped weights are reserved for reproducibility. Choose a refit path.")
        output.parent.mkdir(exist_ok=True, parents=True)
        fit(output)
    else:
        evaluate(args.weights or HERE / "weights.npz")
