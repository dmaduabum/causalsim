# Missing data

```python
sim.add_missingness("income", rate=0.2)                                   # MCAR
sim.add_missingness("income", rate=0.2, mechanism="MAR", depends_on="age")  # MAR
sim.add_missingness("income", rate=0.2, mechanism="MNAR", strength=1.5)      # MNAR
```

| Mechanism | Probability of being missing depends on | Complete-case analysis |
|---|---|---|
| **MCAR** | nothing | unbiased, just less precise |
| **MAR** | other, fully observed variables (`depends_on`) | can be biased; fixable by conditioning on `depends_on` |
| **MNAR** | the missing value itself | biased, and not fixable from the observed data alone |

`strength` is the change in log-odds of missingness per standard deviation of the driving variable(s). Negative values make *low* values more likely to be missing. The intercept is calibrated so the expected share missing equals `rate`.

Notes:

- Missingness is applied after everything else is generated, so `sim.truth` always holds the complete values.
- Treatments can't be made missing. Outcomes and covariates can.
- MAR drivers must themselves be fully observed.
- Binary columns with missing values become floats (`0.0`, `1.0`, `NaN`).
