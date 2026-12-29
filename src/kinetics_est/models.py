"""Batch, CSTR, PFR, and Arrhenius kinetics ODE/algebraic solvers and nonlinear fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import t as student_t

R_GAS = 8.314462618  # J/(mol*K)


@dataclass(frozen=True)
class FitResult:
    model: str
    params: dict[str, float]
    ci95: dict[str, float]
    rss: float
    rmse: float
    r2: float
    aic: float
    aicc: float
    bic: float


def simulate_batch_nth(t: np.ndarray, ca0: float, k: float, order: float) -> np.ndarray:
    """Solve isothermal batch reactor dC/dt = -k*C^n."""
    if ca0 <= 0 or k < 0 or order < 0:
        raise ValueError("ca0 > 0, k >= 0, order >= 0 required.")

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        c = max(float(y[0]), 0.0)
        return np.array([-k * (c**order)])

    sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), [ca0], t_eval=t, rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.maximum(sol.y[0], 0.0)


def simulate_pfr_nth(v_span: np.ndarray, ca0: float, vdot: float, k: float, order: float) -> np.ndarray:
    """Solve steady-state isothermal PFR: dC/dV = -(k/vdot)*C^n."""
    tau = v_span / vdot
    return simulate_batch_nth(tau, ca0, k, order)


def simulate_cstr_first_order(tau: np.ndarray, ca0: float, k: float) -> np.ndarray:
    """Steady-state CSTR exit concentration for first-order irreversible reaction."""
    return ca0 / (1.0 + k * tau)


def simulate_batch_reversible(t: np.ndarray, ca0: float, kf: float, kr: float) -> np.ndarray:
    """Analytical solution for reversible A <-> B first-order batch reaction (CB0 = 0)."""
    k_tot = kf + kr
    ca_eq = ca0 * kr / k_tot if k_tot > 0 else ca0
    return ca_eq + (ca0 - ca_eq) * np.exp(-k_tot * t)


def _stats_from_ls(
    model_name: str,
    names: list[str],
    res_vec: np.ndarray,
    jac: np.ndarray,
    popt: np.ndarray,
    y_obs: np.ndarray,
) -> FitResult:
    n = len(y_obs)
    p = len(names)
    dof = max(n - p, 1)
    rss = float(np.sum(res_vec**2))
    s2 = rss / dof
    rmse = float(np.sqrt(rss / n))
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    r2 = 1.0 - rss / ss_tot if ss_tot > 0 else 1.0
    t_crit = float(student_t.ppf(0.975, dof))
    cov = np.linalg.pinv(jac.T @ jac) * s2
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    eps = 1e-18
    aic = float(n * np.log(max(rss / n, eps)) + 2 * p)
    aicc = float(aic + (2 * p * (p + 1)) / max(n - p - 1, 1))
    bic = float(n * np.log(max(rss / n, eps)) + p * np.log(n))
    return FitResult(
        model=model_name,
        params={name: float(val) for name, val in zip(names, popt, strict=True)},
        ci95={name: float(t_crit * s) for name, s in zip(names, se, strict=True)},
        rss=rss,
        rmse=rmse,
        r2=r2,
        aic=aic,
        aicc=aicc,
        bic=bic,
    )


def fit_batch_candidates(t: np.ndarray, ca_obs: np.ndarray, ca0: float) -> list[FitResult]:
    """Fit 1st-order, 2nd-order, nth-order, and reversible models and rank by AICc."""
    results: list[FitResult] = []

    ls1 = least_squares(lambda x: simulate_batch_nth(t, ca0, x[0], 1.0) - ca_obs, [0.1], bounds=(1e-8, 100.0))
    results.append(_stats_from_ls("first_order", ["k1"], ls1.fun, ls1.jac, ls1.x, ca_obs))

    ls2 = least_squares(lambda x: simulate_batch_nth(t, ca0, x[0], 2.0) - ca_obs, [0.1], bounds=(1e-8, 100.0))
    results.append(_stats_from_ls("second_order", ["k2"], ls2.fun, ls2.jac, ls2.x, ca_obs))

    lsn = least_squares(
        lambda x: simulate_batch_nth(t, ca0, x[0], x[1]) - ca_obs, [0.1, 1.2], bounds=([1e-8, 0.1], [100.0, 4.0])
    )
    results.append(_stats_from_ls("nth_order", ["k", "n"], lsn.fun, lsn.jac, lsn.x, ca_obs))

    lsr = least_squares(
        lambda x: simulate_batch_reversible(t, ca0, x[0], x[1]) - ca_obs,
        [0.1, 0.01],
        bounds=([1e-8, 1e-8], [100.0, 100.0]),
    )
    results.append(_stats_from_ls("reversible_1st", ["kf", "kr"], lsr.fun, lsr.jac, lsr.x, ca_obs))

    return sorted(results, key=lambda r: r.aicc)


def fit_arrhenius(temperatures_k: np.ndarray, k_vals: np.ndarray) -> dict[str, float]:
    """Fit reparameterized Arrhenius law k(T) = k_ref * exp(-Ea/R * (1/T - 1/T_ref))."""
    t_ref = float(np.mean(temperatures_k))
    inv_diff = 1.0 / temperatures_k - 1.0 / t_ref
    y = np.log(k_vals)
    slope, intercept = np.polyfit(inv_diff, y, 1)
    ea = float(-slope * R_GAS)
    k_ref = float(np.exp(intercept))
    a_pre = float(k_ref * np.exp(ea / (R_GAS * t_ref)))
    y_hat = intercept + slope * inv_diff
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "T_ref_K": t_ref,
        "k_ref": k_ref,
        "Ea_J_mol": ea,
        "A_preexp": a_pre,
        "r2_log_space": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0,
    }
