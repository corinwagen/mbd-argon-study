"""Density, isothermal elastic moduli and expansion of the FCC solid at 56.4 K."""

import numpy as np
from mbar import GPA, MASS, ORDERS, P_MELT, Samples, jackknife_halfwidth
from scipy.special import logsumexp, softmax


def observables(branch, model, shear=True):
    temperature = 0.47
    m = branch.labels.index(model)
    h = branch.u + branch.du[:, m] + P_MELT * branch.v
    w = softmax(branch.log_weights(model, temperature, P_MELT))
    volume = w @ branch.v
    dv = branch.v - volume
    results = {
        "density_g_cm3": MASS * branch.n / volume,
        "bulk_GPa": GPA * temperature * volume / (w @ (dv * dv)),
        "alpha_V_per_K": (w @ (dv * (h - w @ h))) / (volume * temperature**2 * 120),
    }
    if not shear:
        return results
    # Paired +/- deformations in three cubic directions at |strain|=0.003.
    starts = np.cumsum([0] + [len(window.volume) for window in branch.windows[:-1]])
    frame = np.concatenate(
        [start + window.shear_frame for start, window in zip(starts, branch.windows, strict=True)]
    )
    de = np.concatenate([window.shear_delta[..., m] for window in branch.windows])
    ws = w[frame] / w[frame].sum()
    for mode, label in enumerate(("C44_GPa", "Cprime_GPa")):
        logratio = logsumexp(np.log(ws)[:, None, None] - de[:, :, mode, :] / temperature) - np.log(
            6.0
        )
        results[label] = -2 * temperature * logratio * GPA / (0.003**2 * (ws @ branch.v[frame]))
    return results


def estimate(samples, replicas, shear):
    branch = samples.branch(replicas)
    return {m: observables(branch, m, shear) for m in ORDERS}


def crystal_table():
    rows = []
    groups = range(4)
    for size, selection, samples, shear in (
        (256, "all_FCC_windows", Samples("melting-256-solid", "cold-256"), False),
        (500, "cold_FCC_windows", Samples("cold-500"), True),
    ):
        pooled = estimate(samples, groups, shear)
        leave_out = [estimate(samples, [j for j in groups if j != r], shear) for r in groups]
        for model in ORDERS:
            # The order comparison quotes the extended 256-atom ensemble for density.
            # Moduli and expansion are taken from the matched 500-atom cold windows.
            keys = tuple(pooled[model]) if shear else ("density_g_cm3",)
            for metric in keys:
                value = pooled[model][metric]
                reference = pooled["all"][metric]
                percent = 100 * (value / reference - 1)
                loo = np.array([r[model][metric] for r in leave_out])
                ref_loo = np.array([r["all"][metric] for r in leave_out])
                rows.append(
                    dict(
                        atoms=size,
                        ensemble=selection,
                        model=model,
                        observable=metric,
                        value=value,
                        half95=jackknife_halfwidth(loo),
                        difference_pct=percent,
                        paired_half95_pct=jackknife_halfwidth(100 * (loo / ref_loo - 1)),
                    )
                )
    return rows
