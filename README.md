# `B-01` — Automated Reaction Kinetics Parameter Estimator (Batch/CSTR/PFR ODE Fitting with Uncertainty)

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Version](https://img.shields.io/badge/version-1.0.0-teal.svg)
![Cost](https://img.shields.io/badge/execution-₹0_open_source-brightgreen.svg)

> **Domain:** Reaction Engineering & Reactors | **Tier:** Foundational | **Priority Score:** 8.32/10 (Rank #23)  
> **Contribution Class:** `Standard Implementation + Statistical Rigor` | **Data Provenance:** `synthetic_benchmark_with_noise`

## Engineering Problem
Extracting rate constants ($k_0$), activation energies ($E_a$), and reaction orders ($n$) from lab concentration–time data is routinely done by **biased linearization** (ln-ln or 1/C plots), which distorts measurement error and ignores parameter covariance.

## Scope & Implementation Summary
Nonlinear reaction kinetics ODE parameter estimator covering Batch, CSTR, and PFR models (1st, 2nd, n-th order, reversible, and Arrhenius), Jacobian 95% confidence intervals, and AICc/BIC model selection.

## Mathematical Model & Governing Equations
- Batch $n$-th order: $\frac{dC_A}{dt} = -k C_A^n$
- Reversible 1st order: $\frac{dC_A}{dt} = -k_f C_A + k_r (C_{A0} - C_A)$
- Arrhenius: $k(T) = A \exp\!\left(-\frac{E_a}{RT}\right)$
- CSTR steady-state: $C_{A,out} = \frac{C_{A0}}{1 + k \tau}$ (1st order)
- Model selection: $\mathrm{AIC} = N \ln(\mathrm{RSS}/N) + 2p$

## Verification Plot
![Verification Plot](results/overview.png)



## Quickstart (₹0 Local Reproduction)
```bash
git clone https://github.com/25ch004-Anbu/reaction-kinetics-estimator.git
cd reaction-kinetics-estimator
python -m pip install -e ".[dev]"
ruff check src tests
pytest -v
python -m kinetics_est.cli --out-dir results
```

## Repository Layout
```text
reaction-kinetics-estimator/
├── src/kinetics_est/          # Pure typed engineering model & CLI
├── tests/                   # Unit tests, conservation & benchmark checks
├── docs/LIMITATIONS.md      # Honest scope, bounds & upgrade path
├── results/                 # Reproducible summary JSON, report & PNG figure
├── .github/workflows/ci.yml # Automated ruff + pytest CI
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

## Known Limitations & Honest Scope
See [docs/LIMITATIONS.md](docs/LIMITATIONS.md). All computational results are strictly separated from unperformed physical lab measurements; zero experimental/CFD/GPU data is fabricated.

## References
- Fogler, H. S. (2020). *Elements of Chemical Reaction Engineering* (6th ed.). Pearson.
- Levenspiel, O. (1999). *Chemical Reaction Engineering* (3rd ed.). Wiley.
- Burnham, K. P., & Anderson, D. R. (2002). *Model Selection and Multimodel Inference*. Springer.

## Citation
Cite using [`CITATION.cff`](CITATION.cff) — `https://github.com/25ch004-Anbu/reaction-kinetics-estimator`.
