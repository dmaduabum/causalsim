# Treatments and outcomes

## Treatments

```python
sim.add_treatment("d", prob=0.5)                                # randomized
sim.add_treatment("d", coef={"age": 0.8, "urban": -0.5}, prob=0.3)  # confounded
```

The propensity is logistic: `P(d = 1) = expit(a + Σ coef·x)`. With `prob`, the intercept `a` is calibrated so the expected share treated is `prob`. You can set `intercept` directly instead.

## Outcomes

```python
sim.add_outcome("y", treatment="d", effect=2.0, coef={"age": 1.0}, noise_std=1.0)
```

The untreated outcome is `y0 = intercept + Σ coef·x + noise`, and `y1 = y0 + τ`. The observed `y` is `y1` for treated units and `y0` for the rest.

### Heterogeneous effects

```python
sim.add_outcome("y", treatment="d", effect=1.0, effect_modifiers={"age": 0.5, "urban": -1.0})
```

Each unit's effect is `τ_i = effect + Σ modifier·x_i`. When treatment depends on the same variables, the ATT differs from the ATE, a useful test for estimators that target one or the other.

### Binary outcomes

```python
sim.add_outcome("employed", treatment="d", effect=0.8, intercept=-0.5, kind="binary")
```

`effect` is on the log-odds scale. The reported truth is the **risk difference**, `P(y1 = 1) − P(y0 = 1)`.

## How coefficients are read

| Variable type | Enters as |
|---|---|
| continuous | standard-deviation units, `(x − mean) / std` |
| binary, treatment | 0 / 1 |
| ordinal | level index: 0, 1, 2, … |
| derived | its raw value |

Using SD units means a coefficient of 1 has the same meaning whether a variable is income in dollars or age in years.

## The truth

After `generate()`:

```python
t = sim.truth["y"]
t["ate"], t["att"], t["atc"]      # average effects
t["y0"], t["y1"], t["tau"]        # arrays, one value per row
sim.truth["d"]["propensity"]      # true propensity scores
```
