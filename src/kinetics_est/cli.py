"""CLI generating kinetics AICc model-selection and Arrhenius verification outputs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kinetics_est.models import (
    R_GAS,
    fit_arrhenius,
    fit_batch_candidates,
    simulate_batch_nth,
    simulate_batch_reversible,
    simulate_cstr_first_order,
    simulate_pfr_nth,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 25.0, 30)
    ca0, k_true, n_true = 2.0, 0.14, 1.5
    ca_clean = simulate_batch_nth(t, ca0, k_true, n_true)
    ca_obs = np.maximum(ca_clean + rng.normal(0.0, 0.025, size=len(t)), 1e-4)

    ranked = fit_batch_candidates(t, ca_obs, ca0)
    best = ranked[0]

    temps = np.array([300.0, 315.0, 330.0, 345.0, 360.0])
    ea_true, a_true = 52_000.0, 1.5e8
    k_obs = a_true * np.exp(-ea_true / (R_GAS * temps)) * (1.0 + rng.normal(0.0, 0.02, len(temps)))
    arr = fit_arrhenius(temps, k_obs)

    tau_grid = np.linspace(0.0, 20.0, 50)
    pfr_c = simulate_pfr_nth(tau_grid * 0.5, ca0, 0.5, best.params["k"], best.params.get("n", 1.0))
    cstr_c = simulate_cstr_first_order(tau_grid, ca0, 0.14)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
    axes[0].scatter(t, ca_obs, color="#0f172a", s=22, label="Synthetic noisy data")
    t_fine = np.linspace(0.0, 25.0, 200)
    for r, col in zip(ranked[:3], ["#2563eb", "#dc2626", "#16a34a"], strict=False):
        if r.model == "first_order":
            yhat = simulate_batch_nth(t_fine, ca0, r.params["k1"], 1.0)
        elif r.model == "second_order":
            yhat = simulate_batch_nth(t_fine, ca0, r.params["k2"], 2.0)
        elif r.model == "nth_order":
            yhat = simulate_batch_nth(t_fine, ca0, r.params["k"], r.params["n"])
        else:
            yhat = simulate_batch_reversible(t_fine, ca0, r.params["kf"], r.params["kr"])
        axes[0].plot(t_fine, yhat, color=col, lw=1.8, label=f"{r.model} (AICc={r.aicc:.1f})")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Concentration $C_A$ (mol/L)")
    axes[0].set_title("Batch Kinetics Model Selection")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, linestyle="--")

    axes[1].scatter(1000.0 / temps, np.log(k_obs), color="#7c3aed", s=34, label="Rate constants")
    t_f = np.linspace(temps.min(), temps.max(), 100)
    axes[1].plot(
        1000.0 / t_f,
        np.log(arr["A_preexp"]) - arr["Ea_J_mol"] / (R_GAS * t_f),
        color="#0f766e",
        lw=2.0,
        label=f"Fit: $E_a$={arr['Ea_J_mol']/1000:.2f} kJ/mol",
    )
    axes[1].set_xlabel("1000 / T (K$^{-1}$)")
    axes[1].set_ylabel("ln(k)")
    axes[1].set_title("Reparameterized Arrhenius Fit")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_dir / "overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "project_id": "B-01",
        "data_origin": "synthetic_benchmark_with_noise",
        "true_params": {"k": k_true, "n": n_true, "Ea_J_mol": ea_true},
        "best_model": asdict(best),
        "all_candidates": [asdict(r) for r in ranked],
        "arrhenius_fit": arr,
        "pfr_final_ca": float(pfr_c[-1]),
        "cstr_final_ca": float(cstr_c[-1]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "VERIFICATION_REPORT.md").write_text(
        f"# B-01 Verification Report\n\n"
        f"- **Selected model (min AICc):** `{best.model}` (R² = {best.r2:.5f}, AICc = {best.aicc:.2f})\n"
        f"- **Recovered parameters:** `{best.params}` (±95% CI `{best.ci95}`)\n"
        f"- **Arrhenius E_a:** {arr['Ea_J_mol']/1000:.2f} kJ/mol (true 52.00 kJ/mol, R² = {arr['r2_log_space']:.5f})\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
