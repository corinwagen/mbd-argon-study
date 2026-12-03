"""Regenerate one canonical vapor or cold-liquid window of the NNP corpus."""

import argparse
import csv
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from mbd_argon_study.oscillator import evaluate

HERE = Path(__file__).resolve().parent
GAS = [(0.58, 0.0042), (0.70, 0.0035), (0.80, 0.0125)]


def generate(family, replica, state, out):
    if family == "gas":
        temperature, density = GAS[state]
        seed = 550001 + 1097 * replica + round(100 * temperature) * 141
        source = f"t{temperature:.2f}_r{density:.4f}_s{replica}"
    else:
        temperature, density = 0.625, 0.86
        seed = 19308 + 521 * replica
        source = f"cold_{replica}"
    with (HERE.parent / "data" / "manifest.csv").open() as stream:
        row = next((r for r in csv.DictReader(stream) if r["source"] == source), None)
    if row is None:
        raise ValueError(f"No archived window for {source}")
    atoms, count = int(row["atoms"]), int(row["frames"])
    with tempfile.TemporaryDirectory() as tmp:
        binary, raw = Path(tmp) / "sampler", Path(tmp) / "frames.bin"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            [*compiler, "-std=c++17", "-O3", str(HERE / "sample.cpp"), "-o", str(binary)],
            check=True,
        )
        subprocess.run(
            [str(binary), family, str(seed), str(temperature), str(density), str(raw)], check=True
        )
        trajectory = np.fromfile(raw, dtype=np.float64).reshape(300, 2 + 3 * atoms)
    indices = np.linspace(0, len(trajectory) - 1, count, dtype=int)
    box, pair = trajectory[indices, :2].T
    xyz = trajectory[indices, 2:].reshape(count, atoms, 3)
    energy = []
    for x, length, lj in zip(xyz, box, pair, strict=True):
        energies = evaluate(x, length, orders=(2, "exact"))
        np.testing.assert_allclose(lj, energies[2][0], rtol=0, atol=1e-7)
        energy.append(lj + (energies["exact"][0] - energies[2][0]))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{source}.npz"
    np.savez_compressed(
        path,
        positions_sigma=xyz.astype(np.float32) if family == "gas" else xyz,
        box_sigma=box,
        source_frame=indices,
        energy_epsilon=energy,
    )
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("gas", "cold"))
    parser.add_argument("--replica", type=int, default=0)
    parser.add_argument(
        "--state", choices=range(3), type=int, default=0, help="Vapor state index (0, 1, 2)"
    )
    parser.add_argument("--out", type=Path, default=Path("build/nnp-sampling"))
    args = parser.parse_args()
    generate(args.family, args.replica, args.state, args.out)
