import numpy as np
import pytest

from mbd_argon_study.oscillator import ALPHA, ORDERS, RC, evaluate


def test_isolated_atom():
    for energy, forces, strain in evaluate(np.zeros((1, 3)), 8, derivatives=True).values():
        assert energy == 0
        np.testing.assert_array_equal(forces, np.zeros((1, 3)))
        assert strain == 0


def test_dimer_subtraction():
    r = 1.4
    x = np.array([[0, 0, 0], [r, 0, 0]])
    result = evaluate(x, 8)
    pair = 4 * (r**-12 - r**-6 - RC**-12 + RC**-6)
    assert result[2][0] == pytest.approx(pair)
    assert result[3][0] == pytest.approx(pair)
    eigenvalues = ALPHA / r**3 * np.array([-2, -1, -1, 1, 1, 2])
    omega = 16 / (3 * ALPHA**2)
    all_orders = omega / 2 * np.sum(np.sqrt(1 + eigenvalues) - 1)
    quadratic = -4 / r**6
    assert result["exact"][0] == pytest.approx(pair + all_orders - quadratic, abs=1e-12)
    assert result[4][0] < pair


def test_triangle_and_derivatives():
    r = 1.35
    x = r * np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0]])
    box = 6.0
    states = evaluate(x, box, derivatives=True)
    atm = 9 / 16 * (16 / (3 * ALPHA**2)) * (ALPHA / r**3) ** 3 * (1 + 3 / 8)
    assert states[3][0] - states[2][0] == pytest.approx(atm)
    h = 2e-6
    displacement = np.zeros_like(x)
    displacement[1, 0] = h
    up, down = [evaluate(x + sign * displacement, box) for sign in (1, -1)]
    stretch, shrink = [evaluate(x * np.exp(t), box * np.exp(t)) for t in (h, -h)]
    for order in ORDERS:
        _, force, strain = states[order]
        assert force[1, 0] == pytest.approx((down[order][0] - up[order][0]) / (2 * h))
        assert strain == pytest.approx((stretch[order][0] - shrink[order][0]) / (2 * h))


def test_outside_cutoff():
    for energy, forces, strain in evaluate(
        np.array([[0, 0, 0], [RC + 0.01, 0, 0]]), 8, True
    ).values():
        assert energy == 0
        assert strain == 0
        np.testing.assert_array_equal(forces, 0)
