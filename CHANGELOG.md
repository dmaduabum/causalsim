# Changelog

## 0.2.0

First release on PyPI. **Renamed from `causaldata` to `causalsim`**, because `causaldata` is already taken on PyPI by an unrelated package of example datasets. Change `import causaldata` to `import causalsim`; the API is unchanged.

### Added
- `add_treatment`: binary treatments with logistic propensities, calibrated to a target share treated.
- `add_outcome`: continuous or binary outcomes with constant or heterogeneous (`effect_modifiers`) treatment effects. After `generate()`, `sim.truth` holds propensities, potential outcomes, individual effects, ATE, ATT and ATC.
- `add_derived`: columns computed from earlier ones.
- `add_missingness`: MCAR, MAR and MNAR mechanisms, calibrated to a target rate.
- `PanelSimulator`: balanced panels with block or staggered adoption, dynamic effects, unit and period effects, AR(1) errors, selection into treatment, and covariate-specific trends.
- `power_analysis`: simulation-based power, bias and RMSE, with reproducible parallel runs.
- `set_correlation_matrix` and `effective_correlation`.
- `generate(include_truth=True)` adds the truth columns to the data.

### Changed
- Uses `numpy.random.Generator` instead of the global seed, so `generate()` no longer changes NumPy's global random state. Draws for a given seed differ from 0.1.0.
- An inconsistent correlation matrix is repaired to the nearest valid one with a warning, instead of being passed silently to the sampler.
- Covariates must be added before treatments and outcomes.
- Packaging moved to `pyproject.toml`. The `setup.py` placeholders and the machine-specific `requirements.txt` are gone.
- Requires Python 3.10+ (3.9 reached end-of-life in October 2025).

### Fixed
- Clearer errors for unknown variable names, invalid ordinal probabilities and bad bounds.

## 0.1.0
- `MixedSimulator` with continuous, binary and ordinal variables through a Gaussian copula.
