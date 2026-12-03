"""Estimate finite-cell self-diffusion and shear viscosity from all-origin time correlations."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.integrate import cumulative_trapezoid
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SIGMA = 3.4e-10
EPS = 120 * 1.380649e-23
MASS = 39.948 * 1.66053906660e-27
TAU = SIGMA * np.sqrt(MASS / EPS)
D_UNIT = SIGMA**2 / TAU * 1e9
ETA_UNIT = EPS * TAU / SIGMA**3 * 1e3


def autocorr(a):
    n = len(a)
    nfft = next_fast_len(2 * n - 1)
    f = rfft(a, n=nfft, axis=0)
    return irfft(f * f.conj(), n=nfft, axis=0)[:n] / np.arange(n, 0, -1)[:, None]


def curves(filename):
    """Build native-lag MSD and stress correlations from one MD trajectory."""
    with np.load(filename) as z:
        x = np.array(z["x"], dtype=float)
        xx, yy, zz, xy, xz, yz = z["stress"].T
        dx, dp = float(z["dt_x"]), float(z["dt_stress"])
        vol, temp = int(z["n"]) / float(z["rho"]), float(z["Tmean"])
    x -= x[0].copy()
    x -= x.mean(axis=1, keepdims=True)
    nframe, nat, _ = x.shape
    flat = x.reshape(nframe, -1)
    x2 = np.einsum("ij,ij->i", flat, flat) / nat
    s = np.r_[0, np.cumsum(x2)]
    i = np.arange(nframe)
    cross = autocorr(flat).sum(axis=1) / nat
    msd = (s[nframe] - s[i] + s[nframe - i]) / (nframe - i) - 2 * cross
    shear = np.column_stack([xy, xz, yz, (xx - yy) / 2, (xx + yy - 2 * zz) / np.sqrt(12)])
    g = (vol / temp * autocorr(shear)).mean(axis=1)
    # Retain the bounding samples on both sides of the fitted/integrated interval.
    return msd[: int(np.ceil(12 / dx)) + 1], g[: int(np.ceil(4 / dp)) + 1], dx, dp


def estimate(msd, shear_acf, dx, dp):
    tx = np.arange(len(msd)) * dx
    tp = np.arange(len(shear_acf)) * dp
    mask = (tx >= 3) & (tx <= 12)
    if tx[-1] < 12 or tp[-1] < 4 or mask.sum() < 2:
        raise ValueError("The production window must cover at least 12 LJ time units")
    diffusion = np.polyfit(tx[mask], msd[mask], 1)[0] * D_UNIT / 6
    running = cumulative_trapezoid(shear_acf, dx=dp, initial=0) * ETA_UNIT
    knots = np.r_[2.0, tp[(tp > 2) & (tp < 4)], 4.0]
    viscosity = np.trapezoid(np.interp(knots, tp, running), knots) / 2.0
    return diffusion, viscosity


def summarize(archive, out):
    rows = []
    with np.load(archive) as z:
        for k, model in enumerate(z["models"]):
            values = np.array(
                [
                    estimate(m, g, float(z["dt_x"]), float(z["dt_stress"]))
                    for m, g in zip(z["msd"][k], z["shear_acf"][k])
                ]
            )
            half = t.ppf(0.975, len(values) - 1) * values.std(axis=0, ddof=1) / np.sqrt(len(values))
            rows.append(
                [
                    model,
                    len(values),
                    z["rho"][k],
                    values[:, 0].mean(),
                    half[0],
                    values[:, 1].mean(),
                    half[1],
                ]
            )
    with out.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            ["model", "replicas", "rho_star", "D_1e-9_m2_s", "D_half95", "eta_mPa_s", "eta_half95"]
        )
        w.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=HERE / "data" / "correlations.npz")
    cli.add_argument("--out", type=Path, default=HERE / "results" / "transport.csv")
    cli.add_argument(
        "--trajectory", type=Path, help="Estimate D and viscosity for a single MD trajectory"
    )
    args = cli.parse_args()
    if args.trajectory:
        print("D [10^-9 m²/s], viscosity [mPa s]", estimate(*curves(args.trajectory)))
    else:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        summarize(args.archive, args.out)
