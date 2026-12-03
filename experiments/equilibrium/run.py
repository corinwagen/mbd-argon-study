"""Reproduce the equilibrium comparisons from compact frame-level observables."""

import argparse
import csv
from pathlib import Path

from crystal import crystal_table
from mbar import BAR, ORDERS, mean_interval
from phase import curves, phase_tables
from vapor import saturation_by_replica, virial_table


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def pressures(saturation, model, T):
    replicas = [saturation[r, model] for r in range(4)]
    return [rows[rows[:, 0] == T, 1][0] * BAR for rows in replicas]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["all", "phases", "curves", "crystal"], default="all")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.part in ("all", "crystal"):
        write_csv(args.output / "crystal.csv", crystal_table())
    if args.part in ("all", "phases", "curves"):
        table = virial_table()
        saturation = saturation_by_replica(table)
        if args.part in ("all", "phases"):
            write_csv(args.output / "coexistence.csv", phase_tables(saturation))
            rows = []
            for T in (0.65, 0.69, 0.73, 0.77):
                for model in (*ORDERS, "nnp"):
                    if model == "nnp" and T != 0.65:
                        continue
                    p = pressures(saturation, model, T)
                    ref = pressures(saturation, "all", T)
                    mean, half = mean_interval(p)
                    err, err_half = mean_interval(
                        [100 * (x / y - 1) for x, y in zip(p, ref, strict=True)]
                    )
                    rows.append(
                        dict(
                            temperature_K=T * 120,
                            model=model,
                            psat_bar=mean,
                            half95_bar=half,
                            paired_error_pct=err,
                            paired_half95_pct=err_half,
                        )
                    )
            write_csv(args.output / "vapor-pressure.csv", rows)
        if args.part in ("all", "curves"):
            write_csv(args.output / "curves.csv", curves(table, saturation))


if __name__ == "__main__":
    main()
