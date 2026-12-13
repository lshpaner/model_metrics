"""Tests for calibration_metrics, risk_decile_table, and the calibration
slope / CITL legend option in show_calibration_curve.

Reference values were computed in R 4.x with rms::val.prob and glm() on the
same simulated data.
"""

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

from model_metrics import (
    calibration_metrics,
    risk_decile_table,
    show_calibration_curve,
)
from model_metrics.calibration_stats import _calibration_stats, _slope_citl


@pytest.fixture(scope="module")
def overconfident():
    """True risks plus an overconfident, shifted model (slope ~ 1/1.5)."""
    rng = np.random.default_rng(3)
    n = 4000
    lp = rng.normal(-2.5, 1.2, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-lp)))
    p_true = 1 / (1 + np.exp(-lp))
    p_model = 1 / (1 + np.exp(-(1.5 * lp + 0.4)))
    return y, p_true, p_model


################################################################################
############################# _calibration_stats ###############################
################################################################################


def test_matches_r_rms_val_prob(overconfident):
    y, _, p = overconfident
    s = _calibration_stats(y, p)
    # rms::val.prob: Slope, S:z, Emax; glm(y ~ offset(qlogis(p))): CITL
    assert s["slope"] == pytest.approx(0.653466, abs=1e-6)
    assert s["spiegelhalter_z"] == pytest.approx(11.70891, abs=1e-5)
    assert s["emax"] == pytest.approx(0.170841, abs=1e-5)
    assert s["citl"] == pytest.approx(0.4264808, abs=1e-6)
    # rms interpolates the smoother with ties = mean; allow a small gap
    assert s["ici"] == pytest.approx(0.037411, abs=2e-4)
    assert s["e90"] == pytest.approx(0.057160, abs=2e-4)


def test_slope_and_citl_match_statsmodels(overconfident):
    y, _, p = overconfident
    lp = np.log(p / (1 - p))
    slope_ref = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl_ref = (
        sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp)
        .fit()
        .params[0]
    )
    (slope, (lo, hi)), (citl, (clo, chi)) = _slope_citl(y, p)
    assert slope == pytest.approx(slope_ref, rel=1e-8)
    assert citl == pytest.approx(citl_ref, rel=1e-8)
    assert lo < slope < hi and clo < citl < chi


def test_well_calibrated_model_looks_calibrated(overconfident):
    y, p_true, _ = overconfident
    s = _calibration_stats(y, p_true)
    assert abs(s["slope"] - 1) < 0.15
    assert abs(s["citl"]) < 0.15
    assert s["ici"] < 0.015
    assert s["spiegelhalter_p"] > 0.05


def test_spiegelhalter_formula(overconfident):
    y, _, p = overconfident
    z = np.sum((y - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    assert _calibration_stats(y, p)["spiegelhalter_z"] == pytest.approx(z)


################################################################################
############################# calibration_metrics ##############################
################################################################################


def test_calibration_metrics_table(overconfident):
    y, p_true, p_model = overconfident
    df = calibration_metrics(
        y_prob=[p_true, p_model],
        y=y,
        model_title=["True", "Over"],
        return_df=True,
    )
    assert list(df.columns) == ["Metrics", "True", "Over"]
    m = df.set_index("Metrics")
    assert m.loc["N", "Over"] == 4000
    assert m.loc["Calibration Slope", "Over"] == pytest.approx(0.653, abs=1e-3)
    assert m.loc["Slope 95% CI", "Over"].startswith("(")
    assert "CITL 95% CI" in m.index and "ICI" in m.index


def test_calibration_metrics_ci_level_label(overconfident):
    y, _, p = overconfident
    df = calibration_metrics(y_prob=p, y=y, ci_level=0.9, return_df=True)
    assert "Slope 90% CI" in df["Metrics"].values


def test_calibration_metrics_from_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 3)), columns=list("abc"))
    y = pd.Series((X["a"] + rng.normal(size=500) > 0.5).astype(int))
    model = LogisticRegression(C=1e12, max_iter=1000).fit(X, y)
    df = calibration_metrics(model=model, X=X, y=y, return_df=True)
    # unpenalized in-sample logistic regression is calibrated by construction
    m = df.set_index("Metrics")["Model 1"]
    assert m["Calibration Slope"] == pytest.approx(1.0, abs=1e-3)
    assert m["CITL"] == pytest.approx(0.0, abs=1e-3)


def test_calibration_metrics_per_cohort_y(overconfident):
    y, p_true, p_model = overconfident
    df = calibration_metrics(
        y_prob=[p_true[:1000], p_model], y=[y[:1000], y], return_df=True
    )
    assert df.set_index("Metrics").loc["N"].tolist() == [1000, 4000]


def test_calibration_metrics_prints(overconfident, capsys):
    y, _, p = overconfident
    assert calibration_metrics(y_prob=p, y=y) is None
    assert "Calibration Metrics:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"ci_level": 1.5}, "ci_level"),
        ({"y": np.array([0, 1, 2, 1])}, "Binary labels"),
    ],
)
def test_calibration_metrics_validation(kwargs, match):
    base = {"y_prob": np.array([0.1, 0.5, 0.7, 0.4]), "y": np.array([0, 1, 1, 0])}
    with pytest.raises(ValueError, match=match):
        calibration_metrics(**{**base, **kwargs})


def test_calibration_metrics_rejects_multiclass():
    p = np.full((6, 3), 1 / 3)
    with pytest.raises(ValueError, match="binary"):
        calibration_metrics(y_prob=p, y=np.array([0, 1, 2, 0, 1, 2]))


################################################################################
############################## risk_decile_table ###############################
################################################################################


def test_risk_decile_table_matches_quantile_bins(overconfident):
    y, _, p = overconfident
    df = risk_decile_table(y_prob=p, y=y, return_df=True, decimal_places=6)
    assert len(df) == 10
    assert df["N"].tolist() == [400] * 10
    assert df["Events"].sum() == y.sum()
    assert df["Risk Group"].tolist() == list(range(1, 11))
    # rows are ordered by risk
    assert df["Mean Predicted"].is_monotonic_increasing
    # O/E agrees with events / expected
    np.testing.assert_allclose(
        df["O/E"], df["Events"] / df["Expected Events"], rtol=1e-5
    )
    # the observed rate sits inside its Wilson interval
    for rate, ci in zip(df["Observed Rate"], df["Observed 95% CI"]):
        lo, hi = map(float, ci.strip("()").split(", "))
        assert lo <= rate <= hi


def test_risk_decile_table_two_models_and_groups(overconfident):
    y, p_true, p_model = overconfident
    df = risk_decile_table(
        y_prob=[p_true, p_model],
        y=y,
        model_title=["True", "Over"],
        n_groups=5,
        return_df=True,
    )
    assert df.groupby("Model").size().to_dict() == {"Over": 5, "True": 5}


def test_risk_decile_table_ties_give_fewer_groups():
    p = np.repeat([0.1, 0.2, 0.3], 30)
    y = np.tile([0, 1, 0], 30)
    df = risk_decile_table(y_prob=p, y=y, return_df=True)
    assert len(df) < 10
    assert df["N"].sum() == 90


@pytest.mark.parametrize("bad", [1, 0, 2.5, "10"])
def test_risk_decile_table_bad_n_groups(overconfident, bad):
    y, _, p = overconfident
    with pytest.raises(ValueError, match="n_groups"):
        risk_decile_table(y_prob=p, y=y, n_groups=bad)


def test_risk_decile_table_prints(overconfident, capsys):
    y, _, p = overconfident
    risk_decile_table(y_prob=p, y=y)
    assert "Risk Group Table:" in capsys.readouterr().out


################################################################################
################## show_calibration_curve(show_calibration_slope) ##############
################################################################################


def _legend_texts(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_calibration_curve_legend_shows_slope_and_citl(overconfident):
    y, _, p = overconfident
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=p, y=y, model_title="Over", show_calibration_slope=True, ax=ax
    )
    label = _legend_texts(ax)[0]
    assert label.startswith("Over (Brier: ")
    assert "Slope: 0.653" in label and "CITL: 0.426" in label


def test_calibration_curve_slope_without_brier(overconfident):
    y, _, p = overconfident
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=p,
        y=y,
        model_title="Over",
        show_brier_score=False,
        show_calibration_slope=True,
        ax=ax,
    )
    assert _legend_texts(ax)[0] == "Over (Slope: 0.653; CITL: 0.426)"


def test_calibration_curve_default_legend_unchanged(overconfident):
    y, _, p = overconfident
    fig, ax = plt.subplots()
    show_calibration_curve(y_prob=p, y=y, model_title="Over", ax=ax)
    label = _legend_texts(ax)[0]
    assert "Slope" not in label and label.startswith("Over (Brier: ")


def test_calibration_curve_slope_in_group_legend(overconfident):
    y, _, p = overconfident
    grp = pd.Series(np.where(np.arange(len(y)) % 2, "F", "M"))
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=p, y=y, group_category=grp, show_calibration_slope=True, ax=ax
    )
    labels = [t for t in _legend_texts(ax) if t != "Perfectly Calibrated"]
    assert len(labels) == 2 and all("Slope:" in t for t in labels)
