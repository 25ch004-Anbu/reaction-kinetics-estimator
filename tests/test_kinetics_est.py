import numpy as np
import pytest

from kinetics_est.models import (
    R_GAS,
    fit_arrhenius,
    fit_batch_candidates,
    simulate_batch_nth,
    simulate_batch_reversible,
    simulate_cstr_first_order,
    simulate_pfr_nth,
)


def test_first_order_analytical_match():
    t = np.linspace(0.0, 10.0, 20)
    num = simulate_batch_nth(t, ca0=2.0, k=0.25, order=1.0)
    ana = 2.0 * np.exp(-0.25 * t)
    assert np.allclose(num, ana, rtol=1e-6, atol=1e-7)


def test_second_order_analytical_match():
    t = np.linspace(0.0, 10.0, 20)
    num = simulate_batch_nth(t, ca0=1.5, k=0.2, order=2.0)
    ana = 1.5 / (1.0 + 1.5 * 0.2 * t)
    assert np.allclose(num, ana, rtol=1e-6, atol=1e-7)


def test_model_selection_recovers_nth_order():
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 25.0, 35)
    y = simulate_batch_nth(t, 2.0, 0.14, 1.5) + rng.normal(0.0, 0.01, len(t))
    ranked = fit_batch_candidates(t, np.maximum(y, 1e-4), 2.0)
    assert ranked[0].model == "nth_order"
    assert ranked[0].params["n"] == pytest.approx(1.5, abs=0.08)


def test_arrhenius_recovery():
    temps = np.array([300.0, 320.0, 340.0, 360.0])
    k = 2.0e7 * np.exp(-48_000.0 / (R_GAS * temps))
    res = fit_arrhenius(temps, k)
    assert res["Ea_J_mol"] == pytest.approx(48_000.0, rel=1e-4)
    assert res["r2_log_space"] > 0.99999


def test_pfr_and_cstr_consistency():
    tau = np.array([0.0, 5.0, 10.0])
    pfr = simulate_pfr_nth(tau * 2.0, 1.0, 2.0, 0.1, 1.0)
    cstr = simulate_cstr_first_order(tau, 1.0, 0.1)
    assert pfr[1] < cstr[1]  # PFR outperforms CSTR for positive-order kinetics
    rev = simulate_batch_reversible(np.array([0.0, 100.0]), 1.0, 0.3, 0.1)
    assert rev[1] == pytest.approx(0.25, abs=1e-4)
