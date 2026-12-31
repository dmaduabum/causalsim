# Covariates and correlations

## Three variable types

```python
from causalsim import MixedSimulator

sim = (
    MixedSimulator(n=1000)
    .add_continuous("income", mean=50000, std=15000, min_val=0)
    .add_binary("urban", prob=0.6)
    .add_ordinal("satisfaction", levels=["low", "mid", "high"], probs=[0.2, 0.5, 0.3])
)
```

- **Continuous** variables are Normal(`mean`, `std`), optionally clipped with `min_val` and `max_val`.
- **Binary** variables are 0/1 with `P(1) = prob`.
- **Ordinal** variables take the given `levels` with the given `probs`, which must sum to 1.

## Correlations through a Gaussian copula

**Intuition.** Each variable starts as a hidden standard-normal draw. The hidden draws are correlated as you ask, then each one is converted to its own type: a number, a 0/1, or a category. Variables keep exactly the marginal distributions you specified, while still moving together.

**Technically.** With latent `Z ~ N(0, R)`, each variable is `F_j^{-1}(Φ(Z_j))`, where `F_j` is its marginal distribution.

```python
sim.set_correlation("income", "urban", 0.4)
sim.set_correlation("income", "satisfaction", 0.3)
```

Or set the whole matrix at once, in the order variables were added:

```python
sim.set_correlation_matrix([[1, .4, .3], [.4, 1, 0], [.3, 0, 1]])
```

!!! note "Latent versus observed correlation"
    `set_correlation` sets the correlation of the hidden normals. The observed correlation involving a binary or ordinal variable is smaller in magnitude, because discretizing loses information.

!!! warning "Inconsistent correlations"
    Some sets of pairwise correlations can't all hold at once (e.g. `a`–`b` 0.9, `b`–`c` 0.9, `a`–`c` −0.9). `generate()` then uses the nearest valid matrix and warns you. `sim.effective_correlation()` shows what was used.

## Derived variables

Anything else can be computed from earlier columns:

```python
import numpy as np
sim.add_derived("log_income", lambda df: np.log1p(df["income"]))
```

## Inspect the configuration

```python
sim.summary()
```
