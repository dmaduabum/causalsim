# causalsim

**Simulated data with known causal effects, for power analysis, testing estimators and debugging code.**

Real data never tells you the true effect. `causalsim` builds datasets where you set the effect yourself. You can then check whether an estimator recovers it, how much power a design has, and what breaks when assumptions fail.

```bash
pip install causalsim
```

## What it does

| Feature | What you get |
|---|---|
| **Correlated covariates** | Continuous, binary and ordinal variables, drawn jointly through a Gaussian copula |
| **Treatments with selection** | Randomized or confounded, calibrated to the share treated you want |
| **Known effects** | Constant or heterogeneous; potential outcomes, ATE, ATT and ATC returned |
| **Missing data** | MCAR, MAR and MNAR, calibrated to a missingness rate |
| **Panels** | Block or staggered adoption, dynamic effects, AR(1) errors, optional violations of parallel trends |
| **Power analysis** | Reproducible repeated simulation, serial or parallel |

## Thirty-second example

```python
from causalsim import MixedSimulator

sim = (
    MixedSimulator(n=2000)
    .add_continuous("age", mean=40, std=10)
    .add_binary("female", prob=0.5)
    .add_treatment("training", coef={"age": -0.8}, prob=0.3)   # confounded
    .add_outcome("earnings", treatment="training", effect=2.0,
                 coef={"age": 1.5}, intercept=30)
)
df = sim.generate(seed=42)
sim.truth["earnings"]["ate"]   # 2.0, the number your estimator should recover
```

Start with [Getting started](getting-started.md), or jump to a guide.

## Citing

If you use `causalsim` in your research, use GitHub's **Cite this repository** button, or cite:

> Maduabum, D. (2026). *causalsim: Simulated data with known causal effects* (Version 0.2.0) [Computer software]. https://github.com/dmaduabum/causalsim
