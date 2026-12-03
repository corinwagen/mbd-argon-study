"""Replay a named original equilibrium MC window. Requires a C++17 compiler."""

import argparse
import csv
import ctypes as ct
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mbd_argon_study.oscillator import correction, spectrum

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def build(source, cache, shared=False):
    target = cache / (
        source + (".dylib" if sys.platform == "darwin" else ".so") if shared else source
    )
    cpp = HERE / (source + ".cpp")
    dependencies = (cpp, HERE.parents[1] / "liquid" / "lj_mc.cpp")
    if not target.exists() or target.stat().st_mtime < max(f.stat().st_mtime for f in dependencies):
        with TemporaryDirectory(dir=cache) as directory:
            temp = Path(directory) / target.name
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    *(["-shared", "-fPIC"] if shared else []),
                    str(cpp),
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            temp.replace(target)
    return target


def raw(executable, args, count, n, prefix):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "window.bin"
        subprocess.run([str(executable), *map(str, args), str(path)], check=True)
        matrix = np.fromfile(path, dtype=np.float64).reshape(count, prefix + 3 * n)
    return matrix[:, 0], matrix[:, 1], matrix[:, prefix:].reshape(count, n, 3)


def direct(row, cells, source, cache):
    api = ct.CDLL(str(build("melt_chain", cache, shared=True)))
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    api.melt_new.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ptr,
        ct.c_double,
    ]
    api.melt_new.restype = ct.c_void_p
    api.melt_propose.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ptr,
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
    ]
    api.melt_propose.restype = None
    for call in (api.melt_reject, api.melt_destroy):
        call.argtypes = [ct.c_void_p]
        call.restype = None
    with np.load(source) as z:
        pos = z["x"][-1].astype(np.float32).astype(float)
        L = float(z["box"][-1])
    n = len(pos)
    seed, T, guide = int(row["seed"]), float(row["T_star"]), float(row["guide"])
    p = float(row["p_star"])
    interval, warm, count = (int(row[k]) for k in ("stride", "equilibration", "frames"))
    order = 3 if row["proposal"] == "3" else "exact"
    rng = np.random.default_rng(seed + 9871)
    handle = api.melt_new(cells, seed, T, p, guide, pos, L)

    def residual(x, box):
        geom, eig, _ = spectrum(x, box)
        delta = correction(eig)[order][0]
        return geom[5], delta - guide * n * (n / box**3) ** 2

    pair, score = residual(pos, L)
    boxes, energies, positions = [], [], []
    trial = np.empty_like(pos)
    box_out, pair_out = ct.c_double(), ct.c_double()
    try:
        for i in range(warm + count * interval):
            api.melt_propose(
                handle, int(row["proposal_sweeps"]), trial, ct.byref(box_out), ct.byref(pair_out)
            )
            _, candidate = residual(trial, box_out.value)
            if np.log(rng.random()) < -(candidate - score) / T:
                pos, L, pair, score = trial.copy(), box_out.value, pair_out.value, candidate
            else:
                api.melt_reject(handle)
            if i >= warm and (i - warm) % interval == 0:
                boxes.append(L)
                energies.append(pair)
                positions.append(pos)
    finally:
        api.melt_destroy(handle)
    return np.array(boxes), np.array(energies), np.array(positions)


def replay(row, rows, output, cache):
    directory = output / (row["window"] + ".npz")
    if directory.exists():
        return directory
    n = int(row["N"])
    cells = round((n / 4) ** (1 / 3))
    if row["proposal"] == "bias":
        args = [
            cells,
            row["seed"],
            int("solid" in row["group"] or "cold" in row["group"]),
            row["T_star"],
            row["p_star"],
            row["bias"],
            400,
            row["equilibration"],
            int(row["frames"]) * int(row["stride"]),
            row["stride"],
        ]
        box, energy, x = raw(build("melt_sample", cache), args, int(row["frames"]), n, 3)
    else:
        start = replay(rows[row["start"]], rows, output, cache)
        box, energy, x = direct(row, cells, start, cache)
    publish(directory, box, energy, x)
    return directory


def publish(path, box, energy, x):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, box=box, pair=energy, x=x)
    temporary.replace(path)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", nargs="?", help="window ID from data/sampling-windows.csv")
    parser.add_argument(
        "--vapor",
        nargs=3,
        type=int,
        metavar=("T100", "B100", "REPLICA"),
        help="e.g. 65 35 0 for T*=0.65, b=0.35, replica 0",
    )
    parser.add_argument("--output", type=Path, default=Path("results/equilibrium-windows"))
    args = parser.parse_args()
    if bool(args.window) == bool(args.vapor):
        parser.error("Supply one window ID or --vapor T100 B100 REPLICA")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "bin"
    cache.mkdir(exist_ok=True)
    if args.vapor:
        t, b, r = args.vapor
        with np.load(DATA / "saturation-108.npz") as data:
            covered = np.any(np.all(np.isclose(data["window"], [t / 100, r, b / 100]), axis=1))
        if not covered:
            parser.error("This state and replica are absent from the study")
        path = args.output / f"vapor-{t}-{b}-{r}.npz"
        if path.exists():
            return
        seed = 630041 + t * 1123 + b * 59 + r * 9791 + 3 * 891
        p = 101325 * (3.4e-10) ** 3 / (1.380649e-23 * 120)
        params = [3, t / 100, p, b / 100, seed, 0, 1000, 2000, 20, 2048]
        publish(path, *raw(build("vapor_mc", cache), params, 100, 108, 17))
    else:
        with (DATA / "sampling-windows.csv").open() as f:
            rows = {row["window"]: row for row in csv.DictReader(f)}
        if args.window not in rows:
            parser.error("Unknown window ID")
        replay(rows[args.window], rows, args.output, cache)


if __name__ == "__main__":
    main()
