# Panels and staggered adoption

`PanelSimulator` produces a balanced panel in long format (one row per unit-period), built for testing difference-in-differences and event-study estimators.

```python
from causalsim import MixedSimulator, PanelSimulator

panel = (
    PanelSimulator(n_units=500, n_periods=10,
                   covariates=MixedSimulator().add_continuous("size"))
    .set_treatment("staggered", treated_share=0.7, adoption_periods=[3, 5, 7],
                   selection={"size": 1.0, "unit_effect": 0.5})
    .set_outcome(dynamic=[0.5, 1.0, 1.5, 2.0], coef={"size": 1.0}, ar=0.3)
)
df = panel.generate(seed=1)
```

Columns: `unit`, `period`, the covariates, `cohort` (first treated period, `NaN` if never treated), `ever_treated`, `treated` (treated in this period) and the outcome.

## The model

```
y0[i,t] = intercept + α_i + γ_t + trend·t + Σ coef·x_i + e[i,t]
y[i,t]  = y0[i,t] + τ[i,t]   once unit i has adopted (treatment is absorbing)
```

- `α_i` unit effects (`unit_effect_std`), `γ_t` period effects (`period_effect_std`)
- `e[i,t]` AR(1) errors with coefficient `ar`
- `τ[i,t]` follows `dynamic` by time since adoption (the last value carries forward), plus any `effect_modifiers`

## Designs

- `"block"`: every treated unit adopts in the same period.
- `"staggered"`: treated units adopt in one of `adoption_periods`, with optional `adoption_probs`.
- `"none"`: no treatment.

## Parallel trends: kept, or broken on purpose

Selection on covariates or on the unit effect (`selection`) leaves parallel trends intact, because those are fixed over time. To break it, give covariates their own trends:

```python
panel.set_outcome(effect=1.0, trend_modifiers={"size": 0.5})
```

## The truth

```python
panel.truth["att"]                    # overall ATT
panel.truth["att_by_event_time"]      # {0: 0.5, 1: 1.0, 2: 1.5, 3: 2.0, ...}
panel.truth["att_by_cohort"]
panel.truth["att_by_cohort_period"]   # group-time ATTs, as in Callaway & Sant'Anna (2021)
```

!!! example "A known failure of two-way fixed effects"
    With staggered adoption and effects that grow over time, the two-way fixed effects regression puts negative weights on some comparisons and can be far from the true ATT (Goodman-Bacon, 2021). The package's test suite includes this case: the simulated truth makes the bias visible.
