"""Render the blog's title-free argon plots from the archived simulation tables."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from architecture import draw
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BRANCHES = ("sublimation", "fusion", "vaporization")
ORDERS = (2, 3, 4, 5, 6, 8)


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EXPERIMENTS = HERE.parent / "experiments"
EQUILIBRIUM = EXPERIMENTS / "equilibrium" / "results"
INK = "#202020"
COLORS = {2: "#2166a3", 3: "#c45a15", 4: "#1b7959", 5: "#80579e", 6: "#8a5a3b", 8: "#4c678b"}
PHASE_COLORS = {"Solid": "#dbe5f0", "Liquid": "#f6e5cf", "Vapor": "#ffffff"}
DASH = (0, (4.0, 2.7))
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.labelsize": 15,
    "legend.fontsize": 12,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "axes.grid": False,
    "lines.solid_capstyle": "round",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
}


def read_curves(path):
    groups = defaultdict(dict)
    with path.open() as file:
        for row in csv.DictReader(file):
            key = row["model"], row["boundary"], int(row["point"])
            replica = int(row["replica"])
            assert replica not in groups[key]
            groups[key][replica] = (float(row["temperature_K"]), float(row["pressure_bar"]))
    result = {}
    for model in ["all", *map(str, ORDERS)]:
        result[model] = {}
        for branch in BRANCHES:
            points = []
            for key in sorted(k for k in groups if k[:2] == (model, branch)):
                assert set(groups[key]) == set(range(4))
                points.append(np.mean(list(groups[key].values()), axis=0))
            xy = np.array(points)
            assert len(xy) > 2 and np.isfinite(xy).all()
            xy = xy[np.argsort(xy[:, 1])]
            assert np.all(np.diff(xy[:, 0]) > 0), (model, branch)
            result[model][branch] = xy
        sub, melt, vap = (result[model][b] for b in BRANCHES)
        np.testing.assert_allclose(sub[-1], melt[0], atol=1e-7)
        np.testing.assert_allclose(vap[0], melt[0], atol=1e-7)
        np.testing.assert_allclose([melt[-1, 1], vap[-1, 1]], [5.0, 5.0])
    return result


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(fig, dest, name):
    fig.savefig(dest / name, dpi=300)
    plt.close(fig)


def phase_figures(dest):
    curves = read_curves(EQUILIBRIUM / "curves.csv")
    phase_key = [
        Patch(facecolor=color, edgecolor="#888888", linewidth=0.55, label=label)
        for label, color in PHASE_COLORS.items()
    ]
    for key, model in curves.items():
        ref = key == "all"
        order = None if ref else int(key)
        fig, ax = plt.subplots(figsize=(6.2, 4.25))
        fig.subplots_adjust(left=0.145, right=0.976, bottom=0.16, top=0.88)
        sub, melt, vap = (model[branch] for branch in BRANCHES)
        solid = np.vstack([sub, melt[1:], [sub[0, 0], melt[-1, 1]]])
        liquid = np.vstack([vap, melt[::-1]])
        for polygon, phase in [(solid, "Solid"), (liquid, "Liquid")]:
            ax.fill(*polygon.T, facecolor=PHASE_COLORS[phase], edgecolor="none", zorder=0)
        atm_line = ax.axhline(1.01325, color="#888888", lw=0.95, ls=(0, (1.3, 2.0)), label="1 atm")
        color = INK if ref else COLORS[order]
        label = "Full MBD" if ref else ("Order 2 (LJ)" if order == 2 else f"Order {order}")
        keys = []
        for branch in BRANCHES:
            ax.plot(*model[branch].T, color=color, lw=1.95, zorder=3)
            if not ref:
                ax.plot(*curves["all"][branch].T, color=INK, lw=1.25, ls=DASH, zorder=4)
        ax.plot(*melt[0], marker="o", ms=4.5, color=color, zorder=6, ls="none")
        keys.append(Line2D([], [], color=color, lw=1.95, label=label))
        if not ref:
            ax.plot(
                *curves["all"]["fusion"][0],
                marker="o",
                ms=5.7,
                mfc="none",
                mec=INK,
                mew=0.9,
                ls="none",
                zorder=7,
            )
            keys.append(Line2D([], [], color=INK, lw=1.25, ls=DASH, label="Full MBD"))
        ax.set(
            xlim=(56.4, 95),
            ylim=(0.015, 5),
            yscale="log",
            xlabel="Temperature (K)",
            ylabel="Pressure (bar)",
        )
        ax.set_xticks(range(60, 96, 5))
        ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        phase_legend = ax.legend(
            handles=phase_key,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            borderaxespad=0,
            handlelength=1.35,
            columnspacing=1.65,
        )
        ax.add_artist(phase_legend)
        ax.legend(
            handles=keys + [atm_line],
            loc="lower right",
            handlelength=2.25,
            labelspacing=0.22,
            borderaxespad=0.72,
        )
        name = "full-mbd" if ref else f"order-{order}"
        save(fig, dest, f"argon-phase-{name}.png")


def solid_density(dest):
    records = {
        row["model"]: row
        for row in read_table(EQUILIBRIUM / "crystal.csv")
        if row["atoms"] == "256" and row["observable"] == "density_g_cm3"
    }
    assert set(records) == {"all", *map(str, ORDERS)}
    density = [float(records[str(n)]["value"]) for n in ORDERS]
    ci = [float(records[str(n)]["half95"]) for n in ORDERS]
    full = float(records["all"]["value"])
    fig, ax = plt.subplots(figsize=(6.2, 4.15))
    fig.subplots_adjust(left=0.16, bottom=0.17, top=0.955, right=0.975)
    full_line = ax.axhline(full, color=INK, ls=DASH, lw=1.35, label="Full MBD")
    points = ax.errorbar(
        ORDERS,
        density,
        yerr=ci,
        fmt="o",
        ms=5.0,
        color=COLORS[2],
        elinewidth=1.25,
        capsize=3.2,
        capthick=1.25,
        label="Finite order",
        zorder=4,
    )
    ax.set(
        xlim=(1.56, 8.42),
        ylim=(1.53, 1.68),
        xlabel="Dispersion order",
        ylabel="Solid density (g/cm³)",
    )
    ax.set_xticks(ORDERS)
    ax.set_yticks(np.arange(1.54, 1.681, 0.02))
    ax.legend(handles=[points, full_line], loc="upper right", handlelength=2.25)
    save(fig, dest, "argon-solid-density.png")


def rdf(dest):
    entries = [
        r
        for r in read_table(EXPERIMENTS / "liquid" / "results" / "rdf.csv")
        if r["sample"] == "all"
    ]
    fig, (upper, lower) = plt.subplots(
        2, 1, sharex=True, figsize=(6.2, 5.05), gridspec_kw={"height_ratios": [2.1, 1]}
    )
    fig.subplots_adjust(left=0.145, right=0.975, top=0.966, bottom=0.14, hspace=0.08)
    full_rows = [row for row in entries if row["model"] == "full"]
    radii = np.round([float(row["r_angstrom"]) for row in full_rows], 3)
    reference = np.array([float(row["g"]) for row in full_rows])
    (base,) = upper.plot(radii, reference, color=INK, lw=2.05, label="Full MBD")
    lower.axhline(0, color=INK, lw=0.85)
    lines = []
    patterns = {2: "-", 3: (0, (5.2, 2.5)), 4: (0, (2.3, 2.0))}
    for n in (2, 3, 4):
        rows = [row for row in entries if row["model"] == ("pair" if n == 2 else f"order{n}")]
        np.testing.assert_allclose(
            [float(row["r_angstrom"]) for row in rows], radii, rtol=0, atol=1e-12
        )
        curve = np.array([float(row["g"]) for row in rows])
        residual = np.array([float(row["g_minus_full"]) for row in rows])
        ci = np.array([float(row["paired_half95"]) for row in rows])
        np.testing.assert_allclose(curve - reference, residual, atol=1.1e-8)
        (line,) = upper.plot(
            radii,
            curve,
            color=COLORS[n],
            ls=patterns[n],
            lw=1.55,
            label="Order 2 (LJ)" if n == 2 else f"Order {n}",
        )
        lines.append(line)
        lower.fill_between(
            radii, residual - ci, residual + ci, color=COLORS[n], alpha=0.13, linewidth=0
        )
        lower.plot(radii, residual, color=COLORS[n], ls=patterns[n], lw=1.45)
    upper.set(ylabel="$g(r)$", ylim=(-0.035, 2.84))
    upper.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
    upper.legend(
        handles=[*lines, base],
        loc="upper right",
        frameon=False,
        ncol=2,
        columnspacing=1.0,
        handlelength=1.8,
        borderaxespad=0.45,
        labelspacing=0.2,
    )
    lower.set(
        xlabel="Distance (Å)",
        ylabel=r"$g(r)-g_{\mathrm{MBD}}(r)$",
        xlim=(radii[0], radii[-1]),
        ylim=(-0.121, 0.264),
    )
    lower.set_xticks(range(3, 9))
    lower.set_yticks([-0.1, 0, 0.1, 0.2])
    save(fig, dest, "argon-liquid-rdf.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    dest = parser.parse_args().out
    dest.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        phase_figures(dest)
        solid_density(dest)
        rdf(dest)
    draw(DATA, dest / "argon-nnp-architecture.png")
