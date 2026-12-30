import numpy as np
import pytest

from causaldata import MixedSimulator


def base(n=40000):
    return (MixedSimulator(n=n)
            .add_continuous("x", mean=0, std=1)
            .add_continuous("z", mean=0, std=1)
            .add_binary("b", prob=0.4)
            .set_correlation("x", "z", 0.5))


@pytest.mark.parametrize("mech,dep", [("MCAR", None), ("MAR", "z"), ("MNAR", None)])
def test_rate_is_hit(mech, dep):
    sim = base().add_missingness("x", rate=0.3, mechanism=mech, depends_on=dep)
    df = sim.generate(seed=1)
    assert df["x"].isna().mean() == pytest.approx(0.3, abs=0.01)
    assert df["z"].notna().all()


def test_mcar_leaves_observed_mean_unbiased():
    df = base().add_missingness("x", 0.4).generate(seed=2)
    assert abs(df["x"].mean()) < 0.03


def test_mar_depends_on_driver_only():
    df = base().add_missingness("x", 0.3, "MAR", depends_on="z", strength=2).generate(seed=3)
    miss = df["x"].isna()
    assert df.loc[miss, "z"].mean() > df.loc[~miss, "z"].mean() + 0.5


def test_mnar_biases_observed_mean():
    df = base().add_missingness("x", 0.3, "MNAR", strength=2).generate(seed=4)
    assert df["x"].mean() < -0.2  # high values were preferentially dropped


def test_binary_column_with_missing_values():
    df = base().add_missingness("b", 0.2).generate(seed=5)
    assert set(df["b"].dropna().unique()) <= {0.0, 1.0}


def test_missingness_validation():
    sim = base(100).add_treatment("d")
    with pytest.raises(ValueError):
        sim.add_missingness("d", 0.1)
    with pytest.raises(ValueError):
        sim.add_missingness("x", 0.1, "MAR")
    with pytest.raises(ValueError):
        sim.add_missingness("x", 0.1, "MAR", depends_on="x")
    with pytest.raises(ValueError):
        sim.add_missingness("x", 1.2)
    with pytest.raises(ValueError):
        sim.add_missingness("x", 0.1, "sometimes")


def test_outcome_can_be_missing_and_truth_is_complete():
    sim = (base(5000).add_treatment("d")
           .add_outcome("y", treatment="d", effect=1.0)
           .add_missingness("y", 0.25, "MAR", depends_on="d"))
    df = sim.generate(seed=6)
    assert df["y"].isna().any()
    assert not np.isnan(sim.truth["y"]["y0"]).any()
