# causalsim

[![Tests](https://github.com/dmaduabum/causalsim/actions/workflows/tests.yml/badge.svg)](https://github.com/dmaduabum/causalsim/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/causalsim.svg)](https://pypi.org/project/causalsim/)
[![Python](https://img.shields.io/pypi/pyversions/causalsim.svg)](https://pypi.org/project/causalsim/)
[![Docs](https://img.shields.io/badge/docs-online-1F5C5A.svg)](https://dmaduabum.github.io/causalsim/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Simulated data with known causal effects, for power analysis, testing estimators and debugging code.**

Real data never tells you the true effect. `causalsim` builds datasets where you set the effect yourself, so you can check whether an estimator recovers it, how much power a design has, and what breaks when assumptions fail.

## What it does

- **Correlated mixed-type covariates.** Continuous, binary and ordinal variables, drawn jointly through a Gaussian copula with correlations you choose.
- **Treatments with selection.** Randomized or confounded treatments with logistic propensities, calibrated to the share treated you want.
- **Outcomes with known effects.** Continuous or binary outcomes, with constant or heterogeneous effects. You get the potential outcomes, individual effects, ATE, ATT and ATC back.
- **Missing data.** MCAR, MAR and MNAR mechanisms, calibrated to a missingness rate.
- **Panels for difference-in-differences.** Block or staggered adoption, dynamic effects, unit and period effects, AR(1) errors, selection into treatment, and an option to break parallel trends on purpose.
- **Power analysis.** Repeated simulation with reproducible seeds, run serially or in parallel.

## Installation

```bash
pip install causalsim
```

Requires Python 3.10+, NumPy, pandas and SciPy. For the development version:

```bash
git clone https://github.com/dmaduabum/causalsim.git
cd causalsim
pip install -e ".[dev]"
```

> Formerly `causaldata`, renamed because that name is taken on PyPI by an unrelated package.

**Documentation:** https://dmaduabum.github.io/causalsim/

## Quick start

```python
from causalsim import MixedSimulator

sim = (
    MixedSimulator(n=2000)
    .add_continuous("age", mean=40, std=10, min_val=18)
    .add_binary("female", prob=0.5)
    .add_ordinal("edu", levels=["HS", "College", "Grad"], probs=[0.4, 0.4, 0.2])
    .set_correlation("age", "edu", 0.3)
    # older people are less likely to enroll: confounding
    .add_treatment("training", coef={"age": -0.8, "edu": 0.5}, prob=0.3)
    # the effect is larger for women
    .add_outcome("earnings", treatment="training", effect=2.0,
                 effect_modifiers={"female": 1.0},
                 coef={"age": 1.5, "edu": 2.0}, intercept=30, noise_std=4)
    .add_missingness("edu", rate=0.1, mechanism="MAR", depends_on="age")
)

df = sim.generate(seed=42)
sim.truth["earnings"]["ate"]   # about 2.5
sim.truth["earnings"]["att"]
```

Pass `include_truth=True` to `generate()` to add the propensity, potential outcomes and individual effect of every row as columns.

### How coefficients are read

In `coef`, `effect_modifiers` and `selection` dictionaries:

| Variable type | Enters as |
|---|---|
| continuous | standard-deviation units, `(x - mean) / std` |
| binary, treatment | 0 / 1 |
| ordinal | level index: 0, 1, 2, ... |
| derived | its raw value |

Treatment coefficients are on the log-odds scale. For binary outcomes, `effect` is on the log-odds scale and the reported truth is the risk difference.

### Correlations

`set_correlation` sets the correlation of the latent normals in the copula. The observed correlation of a binary or ordinal variable is smaller in magnitude. If the correlations you set can't hold together, `generate()` uses the nearest valid matrix and warns you. `sim.effective_correlation()` shows the matrix it used.

## Panels and staggered adoption

```python
from causalsim import MixedSimulator, PanelSimulator

panel = (
    PanelSimulator(n_units=500, n_periods=10,
                   covariates=MixedSimulator().add_continuous("size"))
    .set_treatment("staggered", treated_share=0.7, adoption_periods=[3, 5, 7],
                   selection={"size": 1.0, "unit_effect": 0.5})
    .set_outcome(dynamic=[0.5, 1.0, 1.5, 2.0], coef={"size": 1.0}, ar=0.3)
)

df = panel.generate(seed=1)               # long format: unit, period, size, cohort, ...
panel.truth["att"]                         # overall ATT
panel.truth["att_by_event_time"]           # {0: 0.5, 1: 1.0, 2: 1.5, 3: 2.0, ...}
panel.truth["att_by_cohort_period"]        # group-time ATTs, as in Callaway & Sant'Anna
```

Selection on covariates and unit effects leaves parallel trends intact. To break it on purpose, give covariates their own trends:

```python
panel.set_outcome(effect=1.0, trend_modifiers={"size": 0.5})
```

Staggered adoption with growing effects is the textbook setting where two-way fixed effects goes wrong, and the package's tests include that case.

## Power analysis

```python
from scipy import stats
from causalsim import MixedSimulator, power_analysis

def ttest(df):
    a, b = df.loc[df.d == 1, "y"], df.loc[df.d == 0, "y"]
    return a.mean() - b.mean(), stats.ttest_ind(a, b).pvalue

rct = (MixedSimulator(n=200).add_continuous("x")
       .add_treatment("d", prob=0.5)
       .add_outcome("y", treatment="d", effect=0.4, coef={"x": 0.8}))

res = power_analysis(rct, ttest, n_sims=1000, seed=1, truth=0.4, n_jobs=4)
res["power"], res["bias"], res["rmse"]
```

Each replication gets its own child seed, so serial and parallel runs give identical results. With `n_jobs > 1`, the estimator has to be a top-level function, not a lambda.

## More

- [`examples/causal_workflow.py`](examples/causal_workflow.py): confounding, adjustment, power curves and a staggered panel.
- [`examples/demo.ipynb`](examples/demo.ipynb): covariates and correlations.

## Testing

```bash
pytest
```

Runs the unit tests and the docstring examples.

## Roadmap

- Time-varying covariates in panels
- Interference: outcomes that depend on neighbors' treatment through a network
- Instrumental variables and regression discontinuity designs

## Citation

Use GitHub's **Cite this repository** button, or:

```bibtex
@software{causalsim,
  author = {Maduabum, Dili},
  title  = {causalsim: Simulated data with known causal effects},
  year   = {2026},
  url    = {https://github.com/dmaduabum/causalsim}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Contact

Dili Maduabum, maduabumdili@gmail.com
