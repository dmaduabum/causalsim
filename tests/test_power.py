import numpy as np
import pytest
from scipy import stats

from causaldata import MixedSimulator, power_analysis


def diff_in_means(df):
    a, b = df.loc[df.d == 1, "y"], df.loc[df.d == 0, "y"]
    return a.mean() - b.mean(), stats.ttest_ind(a, b).pvalue


def make(n, effect):
    return (MixedSimulator(n=n).add_continuous("x")
            .add_treatment("d", prob=0.5)
            .add_outcome("y", treatment="d", effect=effect, coef={"x": 1.0}))


def test_power_matches_analytic_approximation():
    # sd(y) = sqrt(2); n=200, effect 0.5 -> analytic power ~ 0.71
    res = power_analysis(make(200, 0.5), diff_in_means, n_sims=400, seed=1, truth=0.5)
    se = np.sqrt(2) * np.sqrt(1 / 100 + 1 / 100)
    analytic = 1 - stats.norm.cdf(1.96 - 0.5 / se)
    assert res["power"] == pytest.approx(analytic, abs=0.07)
    assert abs(res["bias"]) < 0.05
    assert len(res["draws"]) == 400


def test_size_under_null():
    res = power_analysis(make(200, 0.0), diff_in_means, n_sims=400, seed=2)
    assert res["power"] == pytest.approx(0.05, abs=0.035)


def test_reproducible_and_parallel_matches_serial():
    sim = make(100, 0.3)
    a = power_analysis(sim, diff_in_means, n_sims=40, seed=3)
    b = power_analysis(sim, diff_in_means, n_sims=40, seed=3, n_jobs=2)
    assert a["draws"].equals(b["draws"])


def test_dict_return():
    res = power_analysis(make(100, 1.0), lambda df: {"estimate": 1.0, "p_value": 0.01},
                         n_sims=5, seed=4)
    assert res["power"] == 1.0
