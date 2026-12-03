import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.liquid.forcefield import ForceField
from experiments.nnp.model import Potential
from mbd_argon_study.oscillator import ORDERS, evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_md_forces_match_reference_and_checkpoint():
    x = np.array([[0.2, 0.1, 0.4], [1.52, 0.4, 0.2], [0.8, 1.7, 0.7], [5.32, 0.7, 1.3]])
    box = 6.1
    expected = evaluate(x, box, derivatives=True)
    for order in ORDERS:
        name = "full" if order == "exact" else "pair" if order == 2 else f"order{order}"
        e, f, virial = ForceField(name).evaluate(x, box)
        e_ref, f_ref, strain = expected[order]
        np.testing.assert_allclose(e, e_ref, atol=2e-12)
        np.testing.assert_allclose(f, f_ref, atol=2e-12)
        assert sum(virial[:3]) == pytest.approx(-strain, abs=2e-11)
    nnp_e, nnp_f, _ = ForceField("nnp").evaluate(x, box)
    model = Potential()
    assert nnp_e == pytest.approx(model.energy(x[None], box)[0], abs=2e-11)
    h = 2e-6
    delta = np.zeros_like(x)
    delta[0, 2] = h
    plus, minus = model.energy(np.stack([x + delta, x - delta]), box)
    assert nnp_f[0, 2] == pytest.approx((minus - plus) / (2 * h), abs=5e-7)


def test_training_archive():
    directory = ROOT / "experiments/nnp/data"
    with (directory / "manifest.csv").open() as file:
        rows = list(csv.DictReader(file))
    totals = {"train": 0, "validation": 0, "test": 0}
    replica_splits = {}
    for name in sorted({row["archive"] for row in rows}):
        group = [row for row in rows if row["archive"] == name]
        offset = 0
        for row in group:
            assert offset == int(row["start"])
            frames = int(row["frames"])
            totals[row["split"]] += frames
            offset += frames
            key = row["family"], row["replica"]
            assert replica_splits.setdefault(key, row["split"]) == row["split"]
        with np.load(directory / name) as archive:
            assert archive["box_sigma"].shape == archive["energy_epsilon"].shape == (offset,)
    assert totals == {"train": 6652, "validation": 1232, "test": 3424}


def test_saved_liquid_labels():
    with np.load(ROOT / "experiments/nnp/data/liquid-1000.npz") as archive:
        xyz = archive["positions_A"][0] / 3.4
        box = archive["box_A"][0] / 3.4
        expected = archive["energy_kcal_mol_per_atom"][:, 0]
    states = evaluate(xyz, box)
    epsilon = 120 * 8.31446261815324 / 4184
    computed = [states[order][0] * epsilon / len(xyz) for order in ORDERS]
    np.testing.assert_allclose(computed, expected, rtol=0, atol=1e-9)
