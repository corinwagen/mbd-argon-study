"""Bulk LJ-calibrated saturation and normal boiling from three-window liquid samples."""

import csv

import numpy as np
from mbar import BAR, DATA, ORDERS, P_ATM, log_measure
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import logsumexp, roots_legendre

NNP_T = (0.53, 0.57, 0.61, 0.65, 0.69, 0.73, 0.77)


def reference_virials(temperature, degree=96):
    """B2 and B3 of energy-shifted 2.5σ LJ for the bulk saturation calibration."""
    rc = 2.5
    shift = 4 * (rc**-12 - rc**-6)

    def mayer(r):
        z = r**-6
        return np.where(r < rc, np.expm1(-(4 * z * (z - 1) - shift) / temperature), 0.0)

    b2 = -2 * np.pi * quad(lambda r: r * r * mayer(r), 0.0, rc)[0]
    z, w = roots_legendre(degree)
    z, w = (1 + z) / 2, w / 2
    s = rc * z[:, None, None]
    r = s * z[None, :, None]
    q = s + r * z[None, None, :]
    measure = rc * s * r * w[:, None, None] * w[None, :, None] * w[None, None, :] * r * s * q
    b3 = -16 * np.pi**2 * np.sum(measure * mayer(r) * mayer(s) * mayer(q))
    return b2, b3


def virial_table():
    values = {}
    with (DATA / "gas-virials.csv").open() as f:
        for row in csv.DictReader(f):
            values.setdefault(row["model"], []).append(
                [float(row[k]) for k in ("temperature_star", "B2", "B3")]
            )
    return {k: np.array(sorted(rows)).T for k, rows in values.items()}


def coefficients(table, model, T):
    temperatures, b2, b3 = table[model]
    if T < temperatures[0] or T > temperatures[-1]:
        raise ValueError(f"No gas coefficients for {model} at T*={T}")
    return np.interp(T, temperatures, b2), np.interp(T, temperatures, b3)


def gas_limit(b2, b3):
    if b3 == 0 and b2 == 0:
        return 0.27
    roots = np.roots([3 * b3, 2 * b2, 1])
    return min([0.27] + [r.real * (1 - 1e-7) for r in roots if abs(r.imag) < 1e-8 and r.real > 0])


def pressure(T, rho, b2, b3):
    return T * rho * (1 + b2 * rho + b3 * rho * rho)


def gas_mu(T, rho, b2, b3):
    return T * (np.log(rho) + 2 * b2 * rho + 1.5 * b3 * rho * rho)


def gas_density(T, p, b2, b3):
    high = gas_limit(b2, b3)
    if pressure(T, high, b2, b3) <= p:
        return np.nan
    return brentq(lambda r: pressure(T, r, b2, b3) - p, 1e-12, high)


class Liquid:
    def __init__(self, T, parts):
        self.T = T
        self.v = np.concatenate([v for _, v, *_ in parts])
        self.delta = np.concatenate([du for _, _, _, du, _ in parts])
        self.cutoff = np.concatenate([dp for *_, dp in parts])
        counts = [len(v) for _, v, *_ in parts]
        self.n = 108
        # The common reduced potential cancels across all density-bias windows.
        pots = np.array([b * self.n * (self.n / self.v) ** 2 / T for b, *_ in parts])
        base = log_measure(pots, counts)
        self.base = base - logsumexp(base)
        _, v, u, _, _ = parts[0]
        self.pair_enthalpy = np.mean((u + P_ATM * v) / self.n)

    def shift(self, delta, p):
        return -self.T / self.n * logsumexp(self.base - (delta + (p - P_ATM) * self.v) / self.T)

    def saturation(self, model, mu0, b2, b3):
        T = self.T
        delta = self.delta[:, model]

        def gap(rho):
            return gas_mu(T, rho, b2, b3) - mu0 - self.shift(delta, pressure(T, rho, b2, b3))

        high = gas_limit(b2, b3)
        rho_atm = gas_density(T, P_ATM, b2, b3)
        g_atm = gap(rho_atm) if np.isfinite(rho_atm) else np.nan
        if gap(high) <= 0:
            return np.nan, g_atm
        rho = brentq(gap, 1e-14, high)
        return pressure(T, rho, b2, b3), g_atm


def load_liquids():
    with np.load(DATA / "saturation-108.npz") as z:
        v, u, du, dp = (z[name] for name in ("volume", "pair", "delta", "cutoff_change"))
        groups = {}
        start = 0
        for (temp, replica, bias), count in zip(z["window"], z["count"], strict=True):
            sl = slice(start, start + count)
            groups.setdefault((int(replica), temp), []).append((bias, v[sl], u[sl], du[sl], dp[sl]))
            start += count
    return {k: Liquid(k[1], sorted(parts, key=lambda part: part[0])) for k, parts in groups.items()}


def isobar_anchors(liquids, replica):
    temperatures = sorted(T for r, T in liquids if r == replica)
    anchor = 0.65
    # Vrabec et al., Eq. 3, vapor pressure of the shifted 2.5σ reference.
    p_ref = np.exp(3.1664 - 5.9809 / anchor + 0.01498 / anchor**3)
    b2, b3 = reference_virials(anchor)
    mu_ref = gas_mu(anchor, gas_density(anchor, p_ref, b2, b3), b2, b3)
    state = liquids[replica, anchor]
    mu_card = mu_ref - state.shift(state.cutoff, p_ref)
    beta = 1 / np.asarray(temperatures[::-1])
    h = [liquids[replica, T].pair_enthalpy for T in temperatures[::-1]]
    integral = PchipInterpolator(beta, h).antiderivative()
    constant = mu_card / anchor - integral(1 / anchor)
    return {T: T * (constant + integral(1 / T)) for T in temperatures}


def saturation_by_replica(table):
    liquids = load_liquids()
    out = {}
    for rep in range(4):
        mu = isobar_anchors(liquids, rep)
        for i, model in enumerate((*ORDERS, "nnp")):
            temps = sorted(mu) if model != "nnp" else NNP_T
            nodes = []
            for T in temps:
                state = liquids[rep, T]
                p, gap = state.saturation(i, mu[T], *coefficients(table, model, T))
                nodes.append((T, p, gap))
            out[rep, model] = np.asarray(nodes)
    return out


def boiling(nodes):
    T, _, gap = nodes[np.isfinite(nodes[:, 2])].T
    return 120 * brentq(PchipInterpolator(T, gap), T[0], T[-1])


def saturation_curve(nodes):
    T, p, _ = nodes[np.isfinite(nodes[:, 1])].T
    return PchipInterpolator(T, np.log(p), extrapolate=False), T[p * BAR > 5.0][0]
