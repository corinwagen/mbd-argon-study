"""Rebuild the archived shear-energy differences of a replayed 500-atom FCC window."""

import argparse
from pathlib import Path

import numpy as np

from mbd_argon_study.oscillator import ORDERS, correction, spectrum

DATA = Path(__file__).resolve().parents[1] / "data" / "cold-500.npz"


def energies(x, box, transform):
    geom, eig, _ = spectrum(x, box, deformation=transform)
    delta = correction(eig)
    return np.array([geom[5] + delta[order][0] for order in ORDERS])


def label(window, limit, destination):
    with np.load(DATA) as archive:
        ids = list(archive["filename"])
        index = ids.index(window.stem)
        replica = int(archive["replica"][index])
        start = sum(archive["count"][:index])
        stop = start + archive["count"][index]
        mask = (archive["shear_frame"] >= start) & (archive["shear_frame"] < stop)
        frames = (archive["shear_frame"][mask] - start)[:limit]
        reference = archive["shear_delta"][mask][:limit]
    with np.load(window) as sample:
        positions = sample["x"][frames].astype(np.float32).astype(float)
        boxes = sample["box"][frames]
    result = np.empty_like(reference)
    for k, (x, box) in enumerate(zip(positions, boxes, strict=True)):
        base = energies(x, box, np.eye(3))
        for direction in range(3):
            a = (k + replica + direction) % 3
            b = (a + 1) % 3
            for sign, h in enumerate((-0.003, 0.003)):
                shear = np.eye(3)
                shear[a, b] = h
                stretch = np.eye(3)
                stretch[a, a], stretch[b, b] = np.exp(h / 2), np.exp(-h / 2)
                for mode, F in enumerate((shear, stretch)):
                    result[k, direction, mode, sign] = energies(x, box, F) - base
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, frame=frames, shear_delta=result)
    print("Maximum absolute difference from archived labels (ε):", np.max(abs(result - reference)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", type=Path, help="fcc_500_*.npz from sample.py")
    parser.add_argument("--frames", type=int, help="Limit the number of archived frames to replay")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    label(args.window, args.frames, args.out)
