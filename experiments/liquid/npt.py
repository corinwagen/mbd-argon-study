"""Sample, label, and analyze the 102 K liquid in a cubic NPT cell."""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "npt.npz"
N = 108
T = 0.85
BIASES = np.array([0.0, 0.4, 0.85])
LABELS = ("pair", "order3", "order4", "order5", "order6", "order8", "full", "nnp")
EDGES = np.linspace(0.8, 2.44, 83)
RADII = (EDGES[:-1] + EDGES[1:]) / 2
SHELLS = 4 * np.pi / 3 * np.diff(EDGES**3)


def log_measure(density, counts):
    """Combine the three biased pair-potential windows by MBAR."""
    u = BIASES[:, None] * N * density**2 / T
    f = np.zeros(len(counts))
    for _ in range(10000):
        log_denom = logsumexp(np.log(counts)[:, None] + f[:, None] - u, axis=0)
        new = -logsumexp(-u - log_denom, axis=1)
        new -= new[0]
        if np.max(np.abs(new - f)) < 1e-12:
            return -log_denom
        f = new
    raise RuntimeError("MBAR normalization did not converge")


def interval(values):
    values = np.asarray(values)
    mean = values.mean(axis=0)
    half = t.ppf(0.975, len(values) - 1) * values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return mean, half


def pair_histogram(x, length):
    if length / 2 < EDGES[-1]:
        raise ValueError("The RDF bins extend beyond half the cell")
    i, j = np.triu_indices(len(x), 1)
    d = x[i] - x[j]
    d -= length * np.rint(d / length)
    return np.histogram(np.linalg.norm(d, axis=1), bins=EDGES)[0]


def regenerate(path):
    """Run the three biased MC windows per replica and label every saved frame."""
    from forcefield import ForceField

    from mbd_argon_study.oscillator import evaluate

    orders = (2, 3, 4, 5, 6, 8, "exact")
    shape = (8, len(BIASES), 375)
    box = np.empty(shape)
    hist = np.empty((*shape, len(RADII)), dtype=np.uint16)
    delta = np.full((*shape, len(LABELS)), np.nan)
    network = ForceField("nnp")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "lj_mc"
        out = Path(tmp) / "frames.bin"
        subprocess.run(
            ["c++", "-O3", "-std=c++17", str(HERE / "lj_mc.cpp"), "-o", str(binary)], check=True
        )
        for seed in range(8):
            for wi, bias in enumerate(BIASES):
                rng_seed = 29113 + 499 * seed + N + 10007 * int(100 * bias)
                subprocess.run(
                    [
                        str(binary),
                        "3",
                        str(rng_seed),
                        "1200",
                        "3000",
                        "12000",
                        "32",
                        str(out),
                        str(bias),
                    ],
                    check=True,
                )
                frames = np.fromfile(out, dtype=np.float64).reshape(375, 6 + 3 * N)
                for k, row in enumerate(frames):
                    length, u2 = row[1:3]
                    x = row[6:].reshape(N, 3)
                    energies = evaluate(x, float(length), orders=orders)
                    if abs(energies[2][0] - u2) > 1e-6:
                        raise ValueError("Pair energies disagree")
                    box[seed, wi, k] = length
                    hist[seed, wi, k] = pair_histogram(x, length)
                    delta[seed, wi, k, :7] = [energies[n][0] - u2 for n in orders]
                    if seed >= 4:
                        delta[seed, wi, k, 7] = network.evaluate(x, length)[0] - u2
                print(f"Finished seed {seed}, bias {bias}", flush=True)
    np.savez_compressed(path, box=box, pair_counts=hist, delta=delta, models=LABELS, biases=BIASES)


def analyze(path, out):
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["models"], LABELS)
        np.testing.assert_array_equal(archive["biases"], BIASES)
        boxes, hist, delta = (archive[name] for name in ("box", "pair_counts", "delta"))
    estimates = {}
    for seed in range(len(boxes)):
        counts = [len(window) for window in boxes[seed]]
        volume = boxes[seed].ravel() ** 3
        density = N / volume
        logbase = log_measure(density, counts)
        rdf = hist[seed].reshape(len(volume), -1) * (2 * volume[:, None]) / (N * (N - 1) * SHELLS)
        for col, model in enumerate(LABELS):
            if model == "nnp" and seed < 4:
                continue
            logw = logbase - delta[seed, ..., col].ravel() / T
            w = np.exp(logw - logsumexp(logw))
            estimates[seed, model] = (w @ density, w @ rdf, 1 / (w @ w))

    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "density.csv").open("w", newline="") as fd,
        (out / "rdf.csv").open("w", newline="") as fr,
    ):
        den, rdf = csv.writer(fd), csv.writer(fr)
        den.writerow(
            [
                "sample",
                "model",
                "replicas",
                "density_star",
                "half95",
                "g_ml",
                "paired_pct_vs_full",
                "paired_pct_half95",
                "min_weight_ess",
            ]
        )
        rdf.writerow(
            ["sample", "model", "r_angstrom", "g", "half95", "g_minus_full", "paired_half95"]
        )
        for sample, seeds, names in [
            ("all", range(8), LABELS[:-1]),
            ("heldout", range(4, 8), LABELS),
        ]:
            for model in names:
                rows = [estimates[s, model] for s in seeds]
                ref = [estimates[s, "full"] for s in seeds]
                rho, half = interval([r[0] for r in rows])
                pct, hpct = interval([100 * (r[0] / f[0] - 1) for r, f in zip(rows, ref)])
                mass = 39.948 / (6.02214076e23 * (3.4e-8) ** 3)
                den.writerow(
                    [
                        sample,
                        model,
                        len(rows),
                        rho,
                        half,
                        rho * mass,
                        pct,
                        hpct,
                        min(r[2] for r in rows),
                    ]
                )
                g, ghalf = interval([r[1] for r in rows])
                dg, dhalf = interval([r[1] - f[1] for r, f in zip(rows, ref)])
                rdf.writerows(
                    (sample, model, *vals) for vals in zip(3.4 * RADII, g, ghalf, dg, dhalf)
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument(
        "--regenerate", action="store_true", help="Resample and label a new archive"
    )
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.regenerate:
        if args.data.exists():
            parser.error("Choose a new --data path to write the resampled frames")
        regenerate(args.data)
    analyze(args.data, args.out)
