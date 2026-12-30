import numpy as np
import pandas as pd
import pytest

from causaldata import MixedSimulator, PanelSimulator


def twfe_did(df, y="y"):
    """Two-way fixed effects estimate via within transformation."""
    d = df.copy()
    for col in (y, "treated"):
        d[col + "_w"] = (d[col] - d.groupby("unit")[col].transform("mean")
                         - d.groupby("period")[col].transform("mean") + d[col].mean())
    return (d[y + "_w"] * d["treated_w"]).sum() / (d["treated_w"] ** 2).sum()


def test_shape_and_columns():
    p = PanelSimulator(50, 6).set_treatment("block").set_outcome()
    df = p.generate(seed=1)
    assert len(df) == 300
    assert {"unit", "period", "cohort", "ever_treated", "treated", "y"} <= set(df.columns)


def test_block_design_twfe_recovers_constant_effect():
    p = PanelSimulator(2000, 8).set_treatment("block", 0.5, [4]).set_outcome(effect=2.0)
    df = p.generate(seed=2)
    assert p.truth["att"] == pytest.approx(2.0)
    assert twfe_did(df) == pytest.approx(2.0, abs=0.1)


def test_treatment_is_absorbing_and_starts_at_cohort():
    p = PanelSimulator(300, 10).set_treatment("staggered", 0.7, [3, 5, 7]).set_outcome()
    df = p.generate(seed=3)
    tr = df[df.ever_treated == 1]
    assert (tr["treated"] == (tr["period"] >= tr["cohort"]).astype(int)).all()
    assert (df.loc[df.ever_treated == 0, "treated"] == 0).all()
    assert set(tr["cohort"].unique()) <= {3, 5, 7}


def test_dynamic_effects_in_truth():
    p = (PanelSimulator(500, 10).set_treatment("staggered", 0.6, [4, 6])
         .set_outcome(dynamic=[0.5, 1.0, 2.0]))
    df = p.generate(seed=4, include_truth=True)
    et = p.truth["att_by_event_time"]
    assert et[0] == pytest.approx(0.5) and et[1] == pytest.approx(1.0)
    assert et[2] == pytest.approx(2.0) and et[5] == pytest.approx(2.0)
    assert np.allclose(df["y"] - df["y_y0"], df["y_tau"])


def test_staggered_dynamic_twfe_is_biased_but_truth_is_known():
    """Classic negative-weighting setting: TWFE misses the true ATT."""
    p = (PanelSimulator(3000, 12).set_treatment("staggered", 0.9, [2, 6, 10])
         .set_outcome(dynamic=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], period_effect_std=0, noise_std=0.5))
    df = p.generate(seed=5)
    assert abs(twfe_did(df) - p.truth["att"]) > 0.5


def test_selection_on_covariate_and_unit_effect():
    cov = MixedSimulator().add_continuous("size")
    p = (PanelSimulator(4000, 4, covariates=cov)
         .set_treatment("block", 0.3, [2], selection={"size": 1.5, "unit_effect": 1.0})
         .set_outcome(coef={"size": 1.0}))
    df = p.generate(seed=6)
    units = df.drop_duplicates("unit")
    assert units["ever_treated"].mean() == pytest.approx(0.3, abs=0.03)
    assert units.loc[units.ever_treated == 1, "size"].mean() > 0.5
    # selection on time-invariant traits leaves TWFE consistent
    assert twfe_did(df) == pytest.approx(1.0, abs=0.1)


def test_trend_modifiers_break_parallel_trends():
    cov = MixedSimulator().add_continuous("size")
    p = (PanelSimulator(3000, 8, covariates=cov)
         .set_treatment("block", 0.5, [4], selection={"size": 2.0})
         .set_outcome(effect=1.0, trend_modifiers={"size": 0.5}))
    df = p.generate(seed=7)
    assert twfe_did(df) > 1.5


def test_effect_modifiers_and_covariates_passthrough():
    cov = MixedSimulator().add_binary("rural", 0.4).add_ordinal("tier", ["a", "b"], [0.5, 0.5])
    p = (PanelSimulator(1000, 5, covariates=cov).set_treatment("block", 1.0, [2])
         .set_outcome(effect=1.0, effect_modifiers={"rural": 2.0}))
    df = p.generate(seed=8, include_truth=True)
    post = df[df.treated == 1]
    assert np.allclose(post.groupby("rural")["y_tau"].mean().to_numpy(), [1.0, 3.0])
    assert set(df["tier"].unique()) == {"a", "b"}
    assert cov.n == 1000  # covariate simulator keeps its own n
    assert df.groupby("unit")["rural"].nunique().max() == 1


def test_ar_errors_are_autocorrelated():
    p = PanelSimulator(2000, 20).set_outcome(ar=0.8, unit_effect_std=0, period_effect_std=0)
    df = p.generate(seed=9).sort_values(["unit", "period"])
    lag = df.groupby("unit")["y"].shift()
    assert pd.Series(df["y"]).corr(lag) == pytest.approx(0.8, abs=0.05)


def test_validation():
    with pytest.raises(ValueError):
        PanelSimulator(1, 5)
    p = PanelSimulator(10, 5)
    with pytest.raises(ValueError):
        p.set_treatment("block", 0.5, [0])
    with pytest.raises(ValueError):
        p.set_treatment("block", 0.5, [2, 3])
    with pytest.raises(ValueError):
        p.set_outcome(ar=1.0)
    with pytest.raises(ValueError):
        p.generate()
