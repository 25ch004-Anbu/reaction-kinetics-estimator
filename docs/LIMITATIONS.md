# Limitations (`B-01`)

- Assumes isothermal constant-density fluid for Batch/PFR benchmarks.
- Linearized Jacobian covariance CIs assume locally quadratic RSS; highly correlated `(A, E_a)` pairs benefit from reference-temperature reparameterization.
- Default benchmark uses seeded Gaussian noise around synthetic data (tagged `synthetic_benchmark_with_noise`), not laboratory GC/UV-Vis readings.
