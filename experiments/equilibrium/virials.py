"""Rebuild the gas virial coefficients from two- and three-atom potential energies."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from mbar import ORDERS
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from vapor import NNP_T

from mbd_argon_study.oscillator import ALPHA, COEF, RC, SWITCH_WIDTH


def lj(r):
    inv6 = np.clip(r, 1e-8, RC) ** -6
    return 4 * (inv6 * inv6 - inv6 - RC**-12 + RC**-6)


def oscillator(x, requested):
    """Batched vacuum oscillators; keep the LJ core alone below 0.65 sigma."""
    _, n, _ = x.shape
    i, j = np.triu_indices(n, 1)
    d = x[:, j] - x[:, i]
    r = np.linalg.norm(d, axis=2)
    pair = lj(r).sum(axis=1)
    valid = r.min(axis=1) >= 0.65
    u = d[valid] / r[valid, :, None]
    z = np.clip((r[valid] - RC + SWITCH_WIDTH) / SWITCH_WIDTH, 0.0, 1.0)
    g = (1 - z) ** 3 * (1 + 3 * z + 6 * z * z) / r[valid] ** 3
    tensor = ALPHA * g[:, :, None, None] * (np.eye(3) - 3 * u[:, :, :, None] * u[:, :, None, :])
    matrix = np.zeros((valid.sum(), n, 3, n, 3))
    matrix[:, i, :, j, :] = matrix[:, j, :, i, :] = tensor.transpose(1, 0, 2, 3)
    eig = np.linalg.eigvalsh(matrix.reshape(valid.sum(), 3 * n, 3 * n))
    if (eig <= -1).any():
        raise ValueError("Unstable oscillator in virial quadrature")
    scale = 8 / (3 * ALPHA**2)
    result = {}
    for k in requested:
        energy = pair.copy()
        if k == "all":
            root = np.sqrt(1 + eig)
            energy[valid] += scale * np.sum(eig**3 * (root + 3) / (8 * (root + 1) ** 3), axis=1)
        elif k != "2":
            energy[valid] += scale * sum(
                COEF[m] * np.sum(eig**m, axis=1) for m in range(3, int(k) + 1)
            )
        result[k] = energy
    return result


def dimer(r):
    x = np.zeros((len(r), 2, 3))
    x[:, 1, 0] = np.maximum(r, 1e-8)
    return x


def triangles(degree):
    """Three side lengths sorted r≤s≤t≤r+s, with the angular integration Jacobian."""
    z, w = roots_legendre(degree)
    z, w = (z + 1) / 2, w / 2
    s = RC * z[:, None, None]
    r = s * z[None, :, None]
    t = s + r * z[None, None, :]
    measure = RC * s * r * w[:, None, None] * w[None, :, None] * w[None, None, :] * r * s * t
    a, b, c = [arr.ravel() for arr in np.broadcast_arrays(r, s, t)]
    x = np.zeros((len(c), 3, 3))
    x[:, 1, 0] = a
    x[:, 2, 0] = (a * a + b * b - c * c) / (2 * a)
    x[:, 2, 1] = np.sqrt(np.maximum(0.0, b * b - x[:, 2, 0] ** 2))
    return (a, b, c), measure.ravel(), x


def integrate(temperatures, requested, degree, net=None):
    rg = np.linspace(1e-8 if net else 0.0, RC, 4097)

    def evaluate(x):
        return {"nnp": net.energy(x, 0.0)} if net else oscillator(x, requested)

    potentials = evaluate(dimer(rg))
    base = oscillator(dimer(rg), ["2"])["2"] if not net else None
    pair_splines = {k: CubicSpline(rg, v - base) for k, v in potentials.items()} if not net else {}
    rows = {
        (k, T): [-2 * np.pi * simpson(rg**2 * np.expm1(-u / T), x=rg), 0.0]
        for k, u in potentials.items()
        for T in temperatures
    }
    sides, weight, x = triangles(degree)
    for start in range(0, len(x), 4096):
        sl = slice(start, start + 4096)
        total = evaluate(x[sl])
        # Preserve the analytic singular LJ core; only the smooth oscillator
        # correction is interpolated. Neural dimers use direct network values.
        for k, energy in total.items():
            if net:
                pair = [net.energy(dimer(q[sl]), 0.0) for q in sides]
            else:
                pair = [
                    lj(q[sl]) + np.where(q[sl] < RC, pair_splines[k](np.minimum(RC, q[sl])), 0.0)
                    for q in sides
                ]
            psum = np.sum(pair, axis=0)
            for T in temperatures:
                mayer = np.prod([np.expm1(-u / T) for u in pair], axis=0)
                nonadd = np.exp(-energy / T) - np.exp(-psum / T)
                rows[k, T][1] += -16 * np.pi**2 * np.dot(weight[sl], mayer + nonadd)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", choices=(*ORDERS, "nnp"), default=[*ORDERS, "nnp"])
    parser.add_argument("--temperature", nargs="+", type=float, help="reduced temperatures T*")
    parser.add_argument("--output", type=Path, default=Path("results/equilibrium/gas-virials.csv"))
    args = parser.parse_args()
    requested = [k for k in args.model if k != "nnp"]
    result = {}
    if requested:
        temps = args.temperature or np.round(np.r_[np.arange(0.42, 0.911, 0.01), 1.0, 1.2], 3)
        result.update(integrate(temps, requested, 90))
    if "nnp" in args.model:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nnp"))
        from model import Potential

        result.update(integrate(args.temperature or NNP_T, ["nnp"], 72, Potential()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "temperature_star", "B2", "B3"])
        for (k, T), virials in result.items():
            writer.writerow([k, T, *virials])
    print(args.output)


if __name__ == "__main__":
    main()
