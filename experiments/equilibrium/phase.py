"""Fusion, vaporization and sublimation of the finite-range oscillator model."""

import numpy as np
from mbar import BAR, ORDERS, Samples, mean_interval, melting
from scipy.optimize import brentq
from vapor import boiling, coefficients, gas_density, gas_limit, gas_mu, pressure, saturation_curve


def phase_tables(saturation):
    """Original headline melting used five pooled N=256 replicas; the NNP uses four N=500 roots."""
    rows = []
    for size, labels, reps in [
        (256, ORDERS, range(5)),
        (500, ("2", "3", "4", "all", "nnp"), range(4)),
    ]:
        solid_samples = Samples(f"melting-{size}-solid")
        liquid_samples = Samples(f"melting-{size}-liquid")
        groups = [(solid_samples.branch([r]), liquid_samples.branch([r])) for r in reps]
        pooled = (solid_samples.branch(reps), liquid_samples.branch(reps)) if size == 256 else None
        for model in labels:
            melt = [120 * melting(solid, liq, model) for solid, liq in groups]
            t_mean, t_half = mean_interval(melt)
            t_m = 120 * melting(*pooled, model) if pooled is not None else t_mean
            t_b, b_half = mean_interval([boiling(saturation[r, model]) for r in range(4)])
            p78, p_half = mean_interval(
                [
                    saturation[r, model][saturation[r, model][:, 0] == 0.65, 1][0] * BAR
                    for r in range(4)
                ]
            )
            rows.append(
                dict(
                    atoms_fusion=size,
                    model=model,
                    melting_K=t_m,
                    melting_half95_K=t_half,
                    boiling_K=t_b,
                    boiling_half95_K=b_half,
                    p78_bar=p78,
                    p78_half95_bar=p_half,
                )
            )
    return rows


def sublimation_pressure(T, solid, model, offset, table):
    b2, b3 = coefficients(table, model, T)

    def gap(rho):
        p = pressure(T, rho, b2, b3)
        return gas_mu(T, rho, b2, b3) / T - solid.gibbs(model, T, p) - offset

    rho = brentq(gap, 1e-10, gas_limit(b2, b3))
    return pressure(T, rho, b2, b3)


def boundaries(solid, liquid, model, table, nodes, rep):
    logp, maxT = saturation_curve(nodes)

    def fusion_gap(T):
        p = np.exp(logp(T))
        return solid.gibbs(model, T, p) - liquid.gibbs(model, T, p)

    triple = brentq(fusion_gap, 0.49, 0.63, xtol=1e-13)
    p3 = np.exp(logp(triple))
    b2, b3 = coefficients(table, model, triple)
    rho = gas_density(triple, p3, b2, b3)
    offset = gas_mu(triple, rho, b2, b3) / triple - solid.gibbs(model, triple, p3)

    def point(boundary, i, T, p, tag):
        return dict(
            model=model,
            replica=rep,
            boundary=boundary,
            point=i,
            temperature_K=120 * T,
            pressure_bar=p * BAR,
            tag=tag,
        )

    for j, T in enumerate(np.linspace(0.47, triple, 25)):
        p = sublimation_pressure(T, solid, model, offset, table)
        tag = {0: "low_temperature", 24: "triple"}.get(j, "")
        yield point("sublimation", j, T, p, tag)
    pressures = np.r_[
        np.geomspace(p3, 1.01325 / BAR, 17), np.geomspace(1.01325 / BAR, 5.0 / BAR, 25)[1:]
    ]

    def vapor_residual(T, p):
        return logp(T) - np.log(p)

    for j, p in enumerate(pressures):
        Tm = melting(solid, liquid, model, p)
        Tb = brentq(vapor_residual, triple - 1e-8, maxT, args=(p,))
        tag = {0: "triple", 16: "one_atm", 40: "five_bar"}.get(j, "")
        yield point("fusion", j, Tm, p, tag)
        yield point("vaporization", j, Tb, p, tag)


def curves(table, saturation):
    """Reconstruct the three stable branches using four matched replicas."""
    solid_samples = Samples("melting-256-solid", "cold-256")
    liquid_samples = Samples("melting-256-liquid")
    rows = []
    for rep in range(4):
        solid, liquid = solid_samples.branch([rep]), liquid_samples.branch([rep])
        for model in ORDERS:
            rows.extend(boundaries(solid, liquid, model, table, saturation[rep, model], rep))
    return rows
