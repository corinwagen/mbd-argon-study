"""Run a fixed-density liquid trajectory with the published microcanonical energy."""

import argparse
import csv
import os
from pathlib import Path

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
from forcefield import MODELS, ForceField  # noqa: E402

HERE = Path(__file__).resolve().parent
T = 102 / 120
N = 108
TENSOR = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])


def simulate(model, seed, out, equil=15.36, settle=3.84, production=153.6):
    with (HERE / "data" / "nve_targets.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["model"] == model)
        rho, target = float(row["rho"]), float(row["target_e_per_atom"])
    length = (N / rho) ** (1 / 3)
    box = np.full(3, length)
    rng = np.random.default_rng(np.random.SeedSequence([967320, N, seed]))
    index = rng.integers(125, 375)
    with np.load(HERE / "data" / "md_starts.npz") as starts:
        k = np.flatnonzero(starts["seed"] == seed).item()
        if starts["frame"][k] != index:
            raise ValueError("Initial frame index disagrees with the stored seed")
        x = starts["x"][k] * (box / starts["box"][k])
    v = rng.normal(size=x.shape)
    v -= v.mean(axis=0)
    v *= np.sqrt((3 * N - 3) * T / np.sum(v * v))
    inner_dt, stride = 0.004, 6
    h = inner_dt * stride
    fast = ForceField("nnp" if model == "nnp" else "pair")
    slow = ForceField(model) if model not in ("nnp", "pair") else None

    def slow_terms():
        if slow is None:
            return 0.0, np.zeros_like(x), np.zeros(6)
        return slow.evaluate(x, box, correction_only=True)

    u0, f0, w0 = fast.evaluate(x, box)
    u1, f1, w1 = slow_terms()
    decay = np.exp(-h)
    noise = np.sqrt(T * (1 - decay**2))

    def advance(thermostat):
        nonlocal v, x, u0, f0, w0, u1, f1, w1
        v += 0.5 * h * f1
        for i in range(stride):
            v += 0.5 * inner_dt * f0
            x += inner_dt * v
            u0, f0, w0 = fast.evaluate(x, box)
            v += 0.5 * inner_dt * f0
            if thermostat and i + 1 == stride // 2:
                random = rng.normal(size=v.shape)
                random -= random.mean(axis=0)
                v = decay * v + noise * random
        u1, f1, w1 = slow_terms()
        v += 0.5 * h * f1

    def steps(duration):
        count = round(duration / h)
        if count < 0 or abs(duration - count * h) > 1e-7:
            raise ValueError(f"Duration {duration} must be a nonnegative multiple of {h}")
        return count

    for _ in range(steps(equil)):
        advance(True)
    v -= v.mean(axis=0)
    kinetic = N * target - u0 - u1
    if kinetic <= 0:
        raise ValueError("Invalid target kinetic energy")
    v *= np.sqrt(2 * kinetic / np.sum(v * v))
    for _ in range(steps(settle)):
        advance(False)
    nprod = steps(production)
    if nprod < 4:
        raise ValueError("At least four outer steps are required for displacement sampling")
    x0 = x.copy()
    displacements = np.empty((1 + nprod // 4, N, 3), dtype=np.float32)
    stress = np.empty((1 + nprod, 6))
    temp = np.empty(1 + nprod)
    for step in range(nprod + 1):
        if step % 4 == 0:
            displacements[step // 4] = x - x0
        kin = v.T @ v
        stress[step] = (kin[TENSOR] + w0 + w1) / box.prod()
        temp[step] = kin.trace() / (3 * N - 3)
        if step < nprod:
            advance(False)
    if not np.isfinite(stress).all():
        raise FloatingPointError("Nonfinite stress")
    np.savez_compressed(
        out,
        x=displacements,
        stress=stress,
        dt_x=4 * h,
        dt_stress=h,
        Tmean=temp.mean(),
        rho=rho,
        n=N,
        model=model,
        seed=seed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=MODELS)
    cli.add_argument("seed", type=int, choices=range(100, 108))
    cli.add_argument("output", type=Path)
    cli.add_argument("--equil", type=float, default=15.36)
    cli.add_argument("--settle", type=float, default=3.84)
    cli.add_argument("--production", type=float, default=153.6)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new trajectory path")
    simulate(args.model, args.seed, args.output, args.equil, args.settle, args.production)
