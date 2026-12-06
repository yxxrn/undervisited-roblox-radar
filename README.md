# Undervisited Radar

Deterministic offline breakout forecaster (`main.ts`, Node.js 22) for Roblox game snapshots.

## Method
1. **Regime Inference**: Estimates platform drift from mature games (`age >= 60`) and upper growth velocity (`top5` non-spiking eligible slopes) to infer the week regime (`none`, `quiet`, `normal`, `viral`).
2. **Bayesian Archetype & Physical Decay Forecast**: Filters one-day spikes via log-linear residual std and jump thresholds, computes a symmetric latent staying-power index from `favorites / visits` and `avg_session_min`, applies Empirical-Bayes growth shrinkage, integrates a 30-day exponential growth-decay trajectory, and computes heteroskedastic Normal CDF breakout probabilities.
3. **Exact List-Length Optimization**: Selects `k in 0..10` using exact linearity-of-expectation Poisson-binomial DP conditioned on the inferred week regime.
