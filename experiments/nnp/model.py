"""The 241-parameter local argon network. Inputs use reduced Lennard–Jones units."""

import ctypes
import os
import shlex
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 25
H = 8
CUTOFF = 6.0 / 3.4
EPSILON_KCAL_MOL = 120 * 8.31446261815324 / 4184


@cache
def native():
    """Build and load the CPU descriptor implementation once per Python process."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / ("features.dylib" if sys.platform == "darwin" else "features.so")
        command = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            [
                *command,
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(HERE / "descriptors.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(path))
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    library.local_features.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr]
    library.local_features.restype = None
    return library


def features(positions, box):
    """Return 25 features per atom for a batch, using orthorhombic minimum images."""
    xyz = np.ascontiguousarray(positions, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite (frames, atoms, 3) positions")
    frames, atoms, _ = xyz.shape
    cell = np.asarray(box, dtype=float)
    if cell.ndim == 0 or cell.shape == (frames,):
        cell = np.broadcast_to(np.broadcast_to(cell, (frames,))[:, None], (frames, 3))
    if cell.shape != (frames, 3) or not np.isfinite(cell).all():
        raise ValueError("Expected one cubic side length or three axis lengths per frame")
    if np.any((cell < 2 * CUTOFF) & (cell != 0)):
        raise ValueError("Periodic sides must span twice the cutoff; use zero for free axes")
    result = np.zeros((frames, atoms, D))
    native().local_features(frames, atoms, xyz, np.ascontiguousarray(cell), result)
    return result


class Potential:
    """A strictly local, extensive atomic energy with zero isolated-atom energy."""

    def __init__(self, path=HERE / "weights.npz"):
        with np.load(path) as weights:
            self.scale = weights["scale"]
            self.linear = weights["linear"]
            self.w = weights["w"]
            self.bias = weights["bias"]
            self.v = weights["v"]

    def predict_features(self, raw):
        """Return the total structure energy in epsilon from unscaled features."""
        x = raw / self.scale
        hidden = np.tanh(x @ self.w + self.bias) - np.tanh(self.bias)
        return x.sum(axis=1) @ self.linear + hidden.sum(axis=1) @ self.v

    def energy(self, positions, box):
        """Return one total energy (epsilon) per structure."""
        return self.predict_features(features(positions, box))
