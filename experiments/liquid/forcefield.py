"""Energy, forces and the six symmetric configurational virial components in LJ units."""

import ctypes as ct
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE.parent / "nnp" / "weights.npz"
HALF_OMEGA = 8 / (3 * (1.64 / 3.4**3) ** 2)
MODELS = ("pair", "order3", "order4", "order5", "order6", "order8", "full", "nnp")
COEF = [1.0]
for k in range(1, 9):
    COEF.append(COEF[-1] * (1.5 - k) / k)


@functools.lru_cache(maxsize=1)
def native():
    """Build the portable pair, dipole and local-network kernels once per process."""
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "forces.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-ffp-contract=fast",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(HERE / "shear_forces.cpp"),
                "-o",
                str(obj),
            ],
            check=True,
        )
        lib = ct.CDLL(str(obj))
    for name, n_arrays, restype in [
        ("pair_forces", 4, ct.c_double),
        ("nnp_forces", 9, ct.c_double),
        ("coupling", 3, None),
        ("coupling_backward", 5, None),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_int] + [ptr] * n_arrays
        fn.restype = restype
    return lib


def correction(a, model):
    """Return the correction above second order and its derivative with respect to A."""
    if model == "full":
        eig, vec = eigh(a, lower=True, check_finite=False, driver="evd")
        if eig[0] <= -1:
            raise ValueError("Unstable oscillator")
        root = np.sqrt(1 + eig)
        energy = np.sum(eig**3 * (root + 3) / (8 * (root + 1) ** 3))
        slope = 0.5 / root - 0.5 + eig / 4
        grad = (vec * slope) @ vec.T
    else:
        order = int(model[5:])
        # Compute a fixed set of matrix powers. Tr(A^k) is the Frobenius product
        # of two powers whose degrees sum to k because A is symmetric.
        powers = [None, a, a @ a]
        if order >= 4:
            powers.append(powers[2] @ a)
        if order >= 5:
            powers.append(powers[2] @ powers[2])
        energy = sum(
            COEF[k] * np.einsum("ij,ij->", powers[k // 2], powers[k - k // 2])
            for k in range(3, order + 1)
        )
        grad = sum(k * COEF[k] * powers[k - 1] for k in range(3, min(order, 5) + 1))
        if order >= 6:
            tail = sum(k * COEF[k] * powers[k - 5] for k in range(6, order + 1))
            grad += powers[4] @ tail
    return float(HALF_OMEGA * energy), np.ascontiguousarray(HALF_OMEGA * grad)


class ForceField:
    def __init__(self, model):
        if model not in MODELS:
            raise ValueError(f"Unknown model {model}")
        self.model = model
        self.lib = native()
        if model == "nnp":
            with np.load(CHECKPOINT) as weights:
                self.weights = [
                    np.ascontiguousarray(weights[k], dtype=float)
                    for k in ("scale", "linear", "w", "bias", "v")
                ]

    def evaluate(self, x, box, *, correction_only=False):
        x = np.ascontiguousarray(x, dtype=float)
        box = np.ascontiguousarray(np.broadcast_to(box, (3,)), dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or box.min() <= np.sqrt(6):
            raise ValueError("Expected N x 3 Cartesian positions and three periodic box lengths")
        n = len(x)
        force, virial = np.zeros_like(x), np.zeros(6)
        if self.model == "nnp":
            if correction_only:
                raise ValueError("The local network predicts total energy")
            energy = self.lib.nnp_forces(n, x, box, *self.weights, force, virial)
            return energy, force, virial
        energy = 0.0 if correction_only else self.lib.pair_forces(n, x, box, force, virial)
        if self.model != "pair":
            a = np.empty((3 * n, 3 * n))
            self.lib.coupling(n, x, box, a)
            extra, grad = correction(a, self.model)
            f, w = np.empty_like(x), np.empty(6)
            self.lib.coupling_backward(n, x, box, grad, f, w)
            energy += extra
            force += f
            virial += w
        return energy, force, virial
