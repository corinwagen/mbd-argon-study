from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.spatial.distance import pdist


def draw(data: Path, target: Path):
    plt.rcParams.update(
        {
            "font.family": "Helvetica Neue"
            if "Helvetica Neue" in font_manager.get_font_names()
            else "DejaVu Sans",
            "mathtext.fontset": "cm",
            "lines.solid_capstyle": "round",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    INK = "#1d2430"
    ARROW = "#394657"
    GEO = ("#e8f0fa", "#3b6ea8")
    LRN = ("#fdf0e2", "#c0731f")
    NEU = ("#f3f3f5", "#6b7280")
    fig = plt.figure(figsize=(10, 3.05))
    ax = fig.add_axes((0, 0, 1, 1), aspect="equal", xlim=(0, 100), ylim=(0, 30.5), frameon=False)
    ax.set_axis_off()

    def rounded(x0, y0, x1, y1, colors):
        return ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                boxstyle="round,pad=0,rounding_size=0.78",
                fc=colors[0],
                ec=colors[1],
                lw=1.05,
                zorder=3,
            )
        )

    def label(x, y, t, size=10, weight="normal", color=INK, **kwargs):
        return ax.text(
            x,
            y,
            t,
            fontsize=size,
            weight=weight,
            color=color,
            ha="center",
            va="center",
            zorder=5,
            **kwargs,
        )

    def route(pts, arrow=True):
        x, y = zip(*pts)
        ax.plot(x, y, linewidth=0.95, c=ARROW, solid_joinstyle="round", zorder=1)
        if arrow:
            ax.add_patch(
                FancyArrowPatch(
                    pts[-2],
                    pts[-1],
                    arrowstyle="-|>",
                    mutation_scale=7.7,
                    fc=ARROW,
                    ec=ARROW,
                    lw=0.72,
                    shrinkA=0,
                    shrinkB=0.8,
                    zorder=4,
                )
            )

    def junction(x, y):
        ax.add_patch(Circle((x, y), 0.19, fc=ARROW, ec="none", zorder=4))

    rounded(0.8, 4.15, 14, 25.6, NEU)
    label(7.4, 23.25, "Ar neighborhood", 10.7, "bold")
    with np.load(data / "neighborhood.npz") as z:
        box = z["box"]
        xx = z["x"] * 3.4
        box = box * 3.4
    rng = np.random.default_rng(12)
    best = -1e9
    chosen = None
    for i in range(len(xx)):
        delta = xx - xx[i]
        delta -= box * np.round(delta / box)
        r = np.linalg.norm(delta, axis=1)
        nbr = delta[(r > 1.0e-6) & (r < 6)] / 6
        if not 12 <= len(nbr) <= 17:
            continue
        for _ in range(25):
            rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            projected = nbr @ rot
            dots = projected[:, :2]
            sep = pdist(np.vstack([np.zeros(2), dots])).min()
            score = sep - 0.23 * max(0, np.max(np.linalg.norm(dots, axis=1)) - 0.94)
            if score > best:
                best = score
                chosen = projected.copy()
    if chosen is None:
        raise ValueError("No suitable projected neighborhood")
    cx, cy, rad = 7.4, 14.9, 5.2
    ax.add_patch(
        Circle((cx, cy), rad, fc="#fbfcfe", ec=GEO[1], lw=0.87, ls=(0, (2.6, 2.1)), zorder=4)
    )
    for u, v, _ in sorted(chosen, key=lambda p: p[2]):
        x, y = cx + rad * u, cy + rad * v
        ax.plot([cx, x], [cy, y], c="#a0acbd", lw=0.65, zorder=4.1)
    for u, v, d in sorted(chosen, key=lambda p: p[2]):
        alpha = (d + 1) / 2
        ax.add_patch(
            Circle(
                (cx + rad * u, cy + rad * v),
                0.34 + 0.08 * alpha,
                fc=tuple(
                    np.array([0.82, 0.87, 0.92]) * (1 - alpha)
                    + np.array([0.52, 0.65, 0.77]) * alpha
                ),
                ec="#667789",
                lw=0.52,
                zorder=4.3,
            )
        )
    ax.add_patch(Circle((cx, cy), 0.63, fc="#c74731", ec="#913121", lw=0.6, zorder=4.4))
    label(cx, cy, "$i$", 6.5, "bold", color="white")
    label(7.4, 6.7, "6 Å cutoff", 10, color=GEO[1])

    rounded(18.2, 17.0, 36.85, 25.9, GEO)
    rounded(18.2, 4.25, 36.85, 13.2, GEO)
    label(27.525, 23.6, "13 radial features", 10.85, "bold")
    label(27.525, 20.0, "9 Gaussian sums\n4 inverse-power sums", 9, linespacing=1.23)
    label(27.525, 10.85, "12 angular invariants", 10.75, "bold")
    label(27.525, 7.5, "3 radial weights", 9)
    label(27.525, 5.6, r"6 contractions each for $\ell=1,2$", 8.45)
    rounded(41.0, 10.45, 53.5, 19.65, GEO)
    label(47.25, 16.8, "Scaled features", 10.75, "bold")
    label(47.25, 13.2, r"$\mathbf{x}_i \in \mathbb{R}^{25}$", 11)
    route([(14, 15.05), (16.12, 15.05)], False)
    junction(16.12, 15.05)
    route([(16.12, 15.05), (16.12, 21.45), (18.16, 21.45)])
    route([(16.12, 15.05), (16.12, 8.7), (18.16, 8.7)])
    route([(36.85, 21.45), (38.65, 21.45), (38.65, 17.8), (40.96, 17.8)])
    route([(36.85, 8.7), (38.65, 8.7), (38.65, 12.25), (40.96, 12.25)])

    ax.add_patch(
        FancyBboxPatch(
            (56.5, 0.88),
            27.4,
            28.82,
            boxstyle="round,pad=0,rounding_size=1.08",
            ec=LRN[1],
            fc="none",
            lw=0.78,
            ls=(0, (3.4, 2.2)),
            zorder=0.5,
        )
    )
    label(70.20, 27.7, "Shared readout · 241 parameters", 9.8, "bold", color="#955619")
    rounded(59.85, 17.0, 80.8, 25.45, LRN)
    rounded(59.85, 4.25, 80.8, 12.7, LRN)
    label(70.325, 23.48, "8-unit tanh layer", 10.85, "bold")
    label(70.325, 20.7, r"$\mathbf{h}_i=\tanh(W\mathbf{x}_i+\mathbf{b})-\tanh(\mathbf{b})$", 9.0)
    label(70.325, 18.75, r"$\mathbf{v}^{\mathsf{T}}\mathbf{h}_i$", 9.5)
    label(70.325, 9.9, "Linear skip", 10.85, "bold")
    label(70.325, 6.6, r"$\mathbf{a}^{\mathsf{T}}\mathbf{x}_i$", 11.1)
    route([(53.5, 15.05), (58.15, 15.05)], False)
    junction(58.15, 15.05)
    route([(58.15, 15.05), (58.15, 21.15), (59.81, 21.15)])
    route([(58.15, 15.05), (58.15, 8.45), (59.81, 8.45)])
    route([(80.8, 21.15), (82.5, 21.15), (82.5, 16.06)])
    route([(80.8, 8.45), (82.5, 8.45), (82.5, 14.04)])
    ax.add_patch(Circle((82.5, 15.05), 0.96, ec="#71685e", fc="white", lw=1.0, zorder=4))
    label(82.5, 15.05, "+", 10.7, color=INK)
    rounded(88.8, 10.45, 99.2, 19.65, NEU)
    label(94, 16.9, "Atom sum", 10.85, "bold")
    label(94, 13.15, r"$E=\sum_i e_i$", 10.85)
    route([(83.48, 15.05), (88.76, 15.05)])
    label(86.22, 16.55, r"$e_i$", 11.4)
    fig.savefig(target, dpi=300, metadata={"Title": "Local argon neural potential"})
    plt.close(fig)
