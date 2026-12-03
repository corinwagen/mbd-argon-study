"""Shifted Lennard–Jones argon and the coupled-dipole dispersion expansion."""

import numpy as np
from scipy.linalg import eigh

SIGMA_A = 3.4
EPSILON_K = 120.0
ALPHA = 1.64 / SIGMA_A**3
RC = np.sqrt(6.0)
SWITCH_WIDTH = 0.25
ORDERS = (2, 3, 4, 5, 6, 8, "exact")
COEF = np.ones(9)
for k in range(1, len(COEF)):
    COEF[k] = COEF[k - 1] * (1.5 - k) / k


def geometry(x, box, deformation=None):
    """Minimum-image pairs, shifted LJ energy, and switched dipole tensors in LJ units."""
    x = np.asarray(x, dtype=float)
    box = np.asarray(box, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite (N, 3) coordinates")
    if box.shape not in ((), (3,)) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError("Expected a positive cubic side length or three orthorhombic sides")
    i, j = np.triu_indices(len(x), 1)
    d = x[j] - x[i]
    d -= box * np.rint(d / box)
    if deformation is not None:
        F = np.asarray(deformation, dtype=float)
        if F.shape != (3, 3) or not np.isfinite(F).all():
            raise ValueError("Expected a finite 3 x 3 deformation gradient")
        if np.min(box) * np.linalg.svd(F, compute_uv=False)[-1] <= 2 * RC:
            raise ValueError("Strained cell does not enclose a unique image within the cutoff")
        d = d @ F.T
    r2 = np.einsum("ij,ij->i", d, d)
    used = r2 < RC**2
    i, j, d, r2 = i[used], j[used], d[used], r2[used]
    if np.any(r2 < 1e-12):
        raise ValueError("Coincident LJ sites")
    r = np.sqrt(r2)
    unit = d / r[:, None]
    u6 = 1 / r2**3
    c6 = RC**-6
    lj = 4 * np.sum(u6**2 - u6 - (c6**2 - c6))
    lj_slope = 24 * (u6 - 2 * u6**2) / r
    t = np.clip((r - RC + SWITCH_WIDTH) / SWITCH_WIDTH, 0, 1)
    switch = (1 - t) ** 3 * (1 + 3 * t + 6 * t**2)
    dswitch = -30 * t**2 * (1 - t) ** 2 / SWITCH_WIDTH
    g = switch / r**3
    dg = dswitch / r**3 - 3 * g / r
    tensor = np.eye(3) - 3 * unit[:, :, None] * unit[:, None, :]
    return i, j, d, r, unit, lj, lj_slope, g, dg, tensor


def spectrum(x, box, alpha=ALPHA, vectors=False, deformation=None):
    geom = geometry(x, box, deformation)
    i, j = geom[:2]
    n = len(x)
    matrix = np.zeros((n, 3, n, 3))
    block = (alpha * geom[7])[:, None, None] * geom[-1]
    matrix[i, :, j, :] = matrix[j, :, i, :] = block
    result = eigh(
        matrix.reshape(3 * n, 3 * n),
        eigvals_only=not vectors,
        driver="evd",
        check_finite=False,
        overwrite_a=True,
    )
    eig, eigvec = result if vectors else (result, None)
    return geom, eig, eigvec


def correction(eig, alpha=ALPHA, derivatives=False):
    if eig.size and eig.min() <= -1:
        raise ValueError(f"Unstable oscillator matrix, minimum coupling eigenvalue {eig.min():.6g}")
    omega = 16 / (3 * alpha**2)
    powers = np.ones_like(eig)
    increments = np.zeros_like(eig)
    slope = np.zeros_like(eig)
    out = {}
    for order in range(1, 9):
        if order >= 3:
            slope += order * COEF[order] * powers
        powers *= eig
        if order >= 3:
            increments += COEF[order] * powers
        if order in ORDERS:
            out[order] = (
                float(0.5 * omega * increments.sum()),
                0.5 * omega * slope.copy() if derivatives else None,
            )
    root = np.sqrt(1 + eig)
    # Rationalized remainder after subtracting orders 0, 1 and 2.
    resid = eig**3 * (root + 3) / (8 * (root + 1) ** 3)
    exact_slope = (0.5 / root - 0.5 + eig / 4) if derivatives else None
    out["exact"] = (
        float(0.5 * omega * resid.sum()),
        0.5 * omega * exact_slope if derivatives else None,
    )
    return out


def evaluate(x, box, derivatives=False, alpha=ALPHA, orders=ORDERS):
    """Return each requested order's total energy, forces and isotropic dE/dlnL.

    Coordinates and box lengths use σ. Energies use ε, forces ε/σ.
    A scalar box denotes a cube. Force and strain entries are None unless requested.
    """
    geom, eig, vectors = spectrum(x, box, alpha, vectors=derivatives)
    i, j, d, r, unit, lj, lj_slope, g, dg, tensor = geom
    deltas = correction(eig, alpha, derivatives)
    output = {}
    n = len(x)
    for order in orders:
        energy, slope = deltas[order]
        forces = strain = None
        if derivatives:
            grad = lj_slope[:, None] * unit
            if order != 2:
                kernel = (vectors * slope) @ vectors.T
                block = kernel.reshape(n, 3, n, 3)[i, :, j, :]
                contracted = np.einsum("eij,eij->e", block, tensor)
                angular = np.einsum("eij,ej->ei", block + block.transpose(0, 2, 1), unit)
                angular -= unit * np.einsum("ei,ei->e", angular, unit)[:, None]
                grad += (
                    2 * alpha * (unit * (dg * contracted)[:, None] - 3 * (g / r)[:, None] * angular)
                )
            forces = np.zeros((n, 3))
            np.add.at(forces, i, grad)
            np.add.at(forces, j, -grad)
            strain = float(np.einsum("ij,ij->", d, grad))
        output[order] = (float(lj + energy), forces, strain)
    return output
