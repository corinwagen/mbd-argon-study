"""Phase-restricted multistate Bennett acceptance ratio (MBAR) in reduced LJ units."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root
from scipy.special import logsumexp
from scipy.stats import t as student

DATA = Path(__file__).resolve().parent / "data"
ORDERS = ("2", "3", "4", "5", "6", "8", "all")
P_MELT = 0.002404
P_ATM = 101325 * (3.4e-10) ** 3 / (1.380649e-23 * 120)
BAR = 1.01325 / P_ATM
MASS = 39.948 / (6.02214076e23 * (3.4e-8) ** 3)
GPA = 1.380649e-23 * 120 / (3.4e-10) ** 3 * 1e-9


def mean_interval(values):
    x = np.asarray(values)
    return x.mean(), student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def jackknife_halfwidth(leave_one_out):
    x = np.asarray(leave_one_out)
    n = len(x)
    return student.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * np.sum((x - x.mean()) ** 2))


def log_measure(potentials, counts):
    """Solve the MBAR equations, eliminating the arbitrary common free-energy offset."""
    center = potentials[0].copy()
    u = potentials - center
    logn = np.log(counts)[:, None]

    def residual(x):
        den = logsumexp(logn + np.r_[0.0, x][:, None] - u, axis=0)
        f = -logsumexp(-u - den, axis=1)
        return f[1:] - f[0] - x

    sol = root(residual, np.median(u[1:], axis=1), tol=1e-10)
    if np.max(np.abs(residual(sol.x))) > 1e-7:
        raise RuntimeError(sol.message)
    return center - logsumexp(logn + np.r_[0.0, sol.x][:, None] - u, axis=0)


@dataclass
class Window:
    replica: int
    state: tuple
    volume: np.ndarray
    pair: np.ndarray
    delta: np.ndarray
    shear_frame: np.ndarray | None
    shear_delta: np.ndarray | None


class Samples:
    def __init__(self, *sets):
        self.windows = []
        for name in sets:
            with np.load(DATA / (name + ".npz")) as z:
                self.n = int(z["n"])
                self.labels = list(z["model"])
                v, pair, delta = z["box"] ** 3, z["pair"], z["delta"]
                strain = "shear_frame" in z
                indices = z["shear_frame"] if strain else None
                values = z["shear_delta"] if strain else None
                start = 0
                for i, count in enumerate(z["count"]):
                    sl = slice(start, start + count)
                    state = tuple(
                        z[key][i].item() for key in ("temperature", "pressure", "bias", "proposal")
                    )
                    mask = (indices >= start) & (indices < start + count) if strain else None
                    self.windows.append(
                        Window(
                            z["replica"][i],
                            state,
                            v[sl],
                            pair[sl],
                            delta[sl],
                            indices[mask] - start if strain else None,
                            values[mask] if strain else None,
                        )
                    )
                    start += count

    def branch(self, replicas):
        return Branch(self, [w for w in self.windows if w.replica in replicas])


class Branch:
    def __init__(self, samples, windows):
        self.n = samples.n
        self.windows = windows
        self.labels = samples.labels
        self.v = np.concatenate([w.volume for w in windows])
        self.u = np.concatenate([w.pair for w in windows])
        self.du = np.concatenate([w.delta for w in windows])
        states = {}
        for w in windows:
            states[w.state] = states.get(w.state, 0) + len(w.pair)
        bias_energy = self.n * (self.n / self.v) ** 2
        pots = []
        for T, p, bias, proposal in states:
            delta = 0.0 if proposal == "bias" else self.du[:, self.labels.index(proposal)]
            pots.append((self.u + delta + p * self.v + bias * bias_energy) / T)
        self.measure = log_measure(np.asarray(pots), list(states.values()))
        # Pedersen's shifted 2.5-sigma pair potential at the interface-pinning reference.
        self.anchor = self.free_energy("pedersen", 0.6, -0.212)

    def log_weights(self, label, temperature, pressure):
        energy = self.u + self.du[:, self.labels.index(label)] + pressure * self.v
        return self.measure - energy / temperature

    def free_energy(self, label, temperature, pressure):
        return -logsumexp(self.log_weights(label, temperature, pressure))

    def gibbs(self, label, temperature, pressure):
        """β Gibbs energy change per atom relative to the shared coexistence anchor."""
        return (self.free_energy(label, temperature, pressure) - self.anchor) / self.n


def melting(solid, liquid, label, pressure=P_MELT):
    return brentq(
        lambda T: solid.gibbs(label, T, pressure) - liquid.gibbs(label, T, pressure), 0.48, 0.69
    )
