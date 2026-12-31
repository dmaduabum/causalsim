# Power analysis

**Intuition.** Power is how often your study would detect an effect that really exists. Simulate the study many times with a known effect, run your analysis on each copy, and count how often it comes out significant.

```python
from scipy import stats
from causalsim import MixedSimulator, power_analysis

def ttest(df):
    a, b = df.loc[df.d == 1, "y"], df.loc[df.d == 0, "y"]
    return a.mean() - b.mean(), stats.ttest_ind(a, b).pvalue

rct = (MixedSimulator(n=200).add_continuous("x")
       .add_treatment("d", prob=0.5)
       .add_outcome("y", treatment="d", effect=0.4, coef={"x": 0.8}))

res = power_analysis(rct, ttest, n_sims=1000, seed=1, truth=0.4)
res["power"], res["bias"], res["rmse"]
```

The estimator receives a DataFrame and returns `(estimate, p_value)`, or a dict with `"estimate"` and `"p_value"`. `res["draws"]` holds every replication.

## A power curve

```python
for n in (100, 200, 400, 800):
    rct.n = n
    print(n, power_analysis(rct, ttest, n_sims=500, seed=1)["power"])
```

## Parallel runs

```python
res = power_analysis(rct, ttest, n_sims=5000, seed=1, n_jobs=8)
```

Each replication gets its own child seed, so serial and parallel runs give **identical** results. With `n_jobs > 1` the estimator must be picklable: a function defined at the top level of a module, not a lambda.

## Size under the null

Set `effect=0` to check that your test rejects about 5% of the time at `alpha=0.05`. If it rejects much more often, its standard errors are too small.
