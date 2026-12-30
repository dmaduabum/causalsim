import warnings

import numpy as np
import pytest

from causaldata import MixedSimulator


def make_sim(n=20000):
    return (MixedSimulator(n=n)
            .add_continuous("age", mean=40, std=10)
            .add_binary("female", prob=0.5)
            .add_ordinal("edu", ["HS", "College", "Grad"], [0.3, 0.5, 0.2]))


def test_randomized_treatment_share():
    sim = make_sim().add_treatment("d", prob=0.3)
    df = sim.generate(seed=1)
    assert abs(df["d"].mean() - 0.3) < 0.02
    assert np.allclose(sim.truth["d"]["propensity"], 0.3)


def test_confounded_treatment_calibrates_share_and_selects_on_age():
    sim = make_sim().add_treatment("d", coef={"age": 1.0}, prob=0.25)
    df = sim.generate(seed=2)
    assert abs(df["d"].mean() - 0.25) < 0.02
    assert df.loc[df.d == 1, "age"].mean() > df.loc[df.d == 0, "age"].mean() + 5


def test_constant_effect_truth_and_naive_bias():
    sim = (make_sim()
           .add_treatment("d", coef={"age": 1.0}, prob=0.4)
           .add_outcome("y", treatment="d", effect=2.0, coef={"age": 3.0}))
    df = sim.generate(seed=3)
    t = sim.truth["y"]
    assert t["ate"] == pytest.approx(2.0) and t["att"] == pytest.approx(2.0)
    naive = df.loc[df.d == 1, "y"].mean() - df.loc[df.d == 0, "y"].mean()
    assert naive > 3.0  # confounding by age inflates the naive contrast


def test_regression_adjustment_recovers_effect():
    sim = (make_sim()
           .add_treatment("d", coef={"age": 1.0, "female": 0.5}, prob=0.4)
           .add_outcome("y", treatment="d", effect=2.0,
                        coef={"age": 3.0, "female": -1.0}))
    df = sim.generate(seed=4)
    X = np.column_stack([np.ones(len(df)), df["d"], (df["age"] - 40) / 10, df["female"]])
    beta = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]
    assert beta[1] == pytest.approx(2.0, abs=0.05)


def test_heterogeneous_effects_att_differs_from_ate():
    sim = (make_sim()
           .add_treatment("d", coef={"age": 1.5}, prob=0.3)
           .add_outcome("y", treatment="d", effect=1.0, effect_modifiers={"age": 1.0}))
    df = sim.generate(seed=5, include_truth=True)
    t = sim.truth["y"]
    assert t["ate"] == pytest.approx(1.0, abs=0.05)
    assert t["att"] > t["ate"] + 0.5
    assert np.allclose(df["y_y1"] - df["y_y0"], df["y_tau"])
    assert np.allclose(df["y"], np.where(df["d"] == 1, df["y_y1"], df["y_y0"]))


def test_binary_outcome_risk_difference():
    sim = (make_sim()
           .add_treatment("d", prob=0.5)
           .add_outcome("y", treatment="d", effect=1.0, intercept=-1.0, kind="binary"))
    df = sim.generate(seed=6)
    assert set(df["y"].unique()) <= {0, 1}
    rd = df.loc[df.d == 1, "y"].mean() - df.loc[df.d == 0, "y"].mean()
    assert rd == pytest.approx(sim.truth["y"]["ate"], abs=0.03)
    assert sim.truth["y"]["scale"] == "risk difference"


def test_ordinal_enters_by_level_index():
    sim = make_sim().add_outcome("y", coef={"edu": 1.0}, noise_std=0)
    df = sim.generate(seed=7)
    means = df.groupby("edu")["y"].mean()
    assert means["HS"] == 0 and means["College"] == 1 and means["Grad"] == 2


def test_derived_variable_and_reproducibility():
    sim = make_sim(500).add_derived("age_sq", lambda df: df["age"] ** 2)
    a, b = sim.generate(seed=8), sim.generate(seed=8)
    assert np.allclose(a["age_sq"], a["age"] ** 2)
    assert a.equals(b)


def test_validation_errors():
    sim = make_sim(100)
    with pytest.raises(ValueError):
        sim.add_treatment("d", coef={"income": 1})
    with pytest.raises(ValueError):
        sim.add_outcome("y", treatment="age", effect=1)
    sim.add_treatment("d")
    with pytest.raises(ValueError):
        sim.add_continuous("late", mean=0, std=1)  # covariates must come first
    with pytest.raises(ValueError):
        sim.add_outcome("y", treatment="d", coef={"d": 1.0})
    with pytest.raises(ValueError):
        sim.set_correlation("age", "d", 0.3)


def test_inconsistent_correlations_are_repaired_with_warning():
    sim = (MixedSimulator(n=2000)
           .add_continuous("a").add_continuous("b").add_continuous("c")
           .set_correlation("a", "b", 0.9).set_correlation("b", "c", 0.9)
           .set_correlation("a", "c", -0.9))
    with pytest.warns(UserWarning, match="positive definite"):
        df = sim.generate(seed=9)
    assert len(df) == 2000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.effective_correlation()
