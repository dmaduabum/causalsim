"""End-to-end example: confounded treatment, known effect, three estimators,
a power analysis, and a staggered-adoption panel.

Run with:  python examples/causal_workflow.py
"""

import numpy as np
from scipy import stats

from causaldata import MixedSimulator, PanelSimulator, power_analysis

# 1. Observational data with confounding and heterogeneous effects -------------
sim = (
    MixedSimulator(n=20000)
    .add_continuous("age", mean=40, std=10, min_val=18)
    .add_binary("female", prob=0.5)
    .add_ordinal("edu", ["HS", "College", "Grad"], [0.4, 0.4, 0.2])
    .set_correlation("age", "edu", 0.3)
    .add_treatment("job_training", coef={"age": -0.8, "edu": 0.5}, prob=0.3)
    .add_outcome("earnings", treatment="job_training", effect=2.0,
                 effect_modifiers={"female": 1.0},
                 coef={"age": 1.5, "edu": 2.0}, intercept=30, noise_std=4)
    .add_missingness("edu", rate=0.1, mechanism="MAR", depends_on="age")
)
df = sim.generate(seed=2027)
truth = sim.truth["earnings"]
print(f"True ATE = {truth['ate']:.2f}, true ATT = {truth['att']:.2f}")

treated = df["job_training"] == 1
naive = df.loc[treated, "earnings"].mean() - df.loc[~treated, "earnings"].mean()
print(f"Naive difference in means = {naive:.2f}  (biased by confounding)")

cc = df.dropna(subset=["edu"])
edu_idx = cc["edu"].map({"HS": 0, "College": 1, "Grad": 2})
d = cc["job_training"].to_numpy()
X = np.column_stack([np.ones(len(cc)), d, cc["age"], edu_idx, cc["female"]])
beta = np.linalg.lstsq(X, cc["earnings"].to_numpy(), rcond=None)[0]
print(f"Regression-adjusted estimate (complete cases) = {beta[1]:.2f}")

# 2. Power for a randomized trial -----------------------------------------------
def ttest(data):
    a = data.loc[data.d == 1, "y"]
    b = data.loc[data.d == 0, "y"]
    return a.mean() - b.mean(), stats.ttest_ind(a, b).pvalue


for n in (100, 200, 400):
    rct = (MixedSimulator(n=n).add_continuous("x")
           .add_treatment("d", prob=0.5)
           .add_outcome("y", treatment="d", effect=0.4, coef={"x": 0.8}))
    res = power_analysis(rct, ttest, n_sims=500, seed=1, truth=0.4)
    print(f"n={n:4d}: power={res['power']:.2f}, bias={res['bias']:+.3f}")

# 3. Staggered adoption panel ---------------------------------------------------
panel = (PanelSimulator(n_units=500, n_periods=10,
                        covariates=MixedSimulator().add_continuous("size"))
         .set_treatment("staggered", treated_share=0.7, adoption_periods=[3, 5, 7],
                        selection={"size": 1.0})
         .set_outcome(dynamic=[0.5, 1.0, 1.5, 2.0], coef={"size": 1.0}))
pdf = panel.generate(seed=7)
print(f"\nPanel: {pdf['unit'].nunique()} units x {pdf['period'].nunique()} periods")
print(f"True overall ATT = {panel.truth['att']:.2f}")
print("True ATT by event time:",
      {k: round(v, 2) for k, v in panel.truth["att_by_event_time"].items()})
