# Getting started

## Install

```bash
pip install causalsim
```

Requires Python 3.10 or later. The only dependencies are NumPy, pandas and SciPy.

To install the development version:

```bash
pip install git+https://github.com/dmaduabum/causalsim.git
```

## The idea

A simulator is a recipe. You add variables in the order they are caused, then call `generate()`:

1. **Covariates**: the background characteristics (`add_continuous`, `add_binary`, `add_ordinal`).
2. **Treatment**: who gets it, possibly depending on the covariates (`add_treatment`).
3. **Outcome**: depends on the covariates and the treatment, with an effect you choose (`add_outcome`).
4. **Missingness**, if you want it (`add_missingness`).

Every `add_*` method returns the simulator, so calls can be chained.

## A first simulation

```python
from causalsim import MixedSimulator

sim = (
    MixedSimulator(n=5000)
    .add_continuous("age", mean=40, std=10, min_val=18)
    .add_binary("female", prob=0.5)
    .add_ordinal("edu", ["HS", "College", "Grad"], [0.4, 0.4, 0.2])
    .set_correlation("age", "edu", 0.3)
    .add_treatment("training", coef={"age": -0.8, "edu": 0.5}, prob=0.3)
    .add_outcome("earnings", treatment="training", effect=2.0,
                 effect_modifiers={"female": 1.0},
                 coef={"age": 1.5, "edu": 2.0}, intercept=30, noise_std=4)
)

df = sim.generate(seed=1)
truth = sim.truth["earnings"]
print(truth["ate"], truth["att"])
```

Because younger, more educated people select into training, and both traits raise earnings, a naive comparison of means is biased:

```python
treated = df["training"] == 1
df.loc[treated, "earnings"].mean() - df.loc[~treated, "earnings"].mean()
```

Here you know the right answer, so you can see exactly how far off each estimator is.

## Seeing the truth row by row

```python
df = sim.generate(seed=1, include_truth=True)
df[["training", "earnings", "earnings_y0", "earnings_y1", "earnings_tau", "training_propensity"]].head()
```

## Reproducibility

The same `seed` always gives the same data. `generate()` never touches NumPy's global random state, so it won't disturb other code. You can also pass a `numpy.random.Generator`.
