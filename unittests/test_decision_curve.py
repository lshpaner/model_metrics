"""Tests for show_decision_curve (decision curve analysis via dcurves)."""

import sys

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from model_metrics import show_decision_curve

pytest.importorskip("dcurves")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 2000
    lp = rng.normal(-2, 1.2, n)
    p = 1 / (1 + np.exp(-lp))
    y = rng.binomial(1, p)
    p_noisy = 1 / (1 + np.exp(-(lp + rng.normal(0, 1.2, n))))
    return y, p, p_noisy


def _manual_nb(y, p, pt):
    n = len(y)
    tp = np.sum((p >= pt) & (y == 1)) / n
    fp = np.sum((p >= pt) & (y == 0)) / n
    return tp - fp * pt / (1 - pt)


def test_net_benefit_matches_formula(data):
    y, p, _ = data
    fig, ax = plt.subplots()
    res = show_decision_curve(y_prob=p, y=y, ax=ax, return_df=True)
    for pt in (0.05, 0.1, 0.2, 0.4):
        got = res[(res["model"] == "Model 1") & np.isclose(res["threshold"], pt)]
        assert got["net_benefit"].iloc[0] == pytest.approx(_manual_nb(y, p, pt))


def test_reference_strategies(data):
    y, p, _ = data
    fig, ax = plt.subplots()
    res = show_decision_curve(y_prob=p, y=y, ax=ax, return_df=True)
    prev = y.mean()
    all_ = res[res["model"] == "Treat All"].set_index("threshold")["net_benefit"]
    none = res[res["model"] == "Treat None"]["net_benefit"]
    assert all_.iloc[0] == pytest.approx(prev)
    assert all_.loc[0.2] == pytest.approx(prev - (1 - prev) * 0.25)
    assert np.allclose(none, 0)
    labels = [ln.get_label() for ln in ax.get_lines()]
    assert labels == ["Model 1", "Treat All", "Treat None"]


def test_two_models_and_styles(data):
    y, p, p_noisy = data
    fig, ax = plt.subplots()
    show_decision_curve(
        y_prob=[p, p_noisy],
        y=y,
        model_title=["Good", "Noisy"],
        curve_kwgs={"Good": {"color": "tab:red"}},
        show_treat_all=False,
        ax=ax,
    )
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    assert set(lines) == {"Good", "Noisy", "Treat None"}
    assert lines["Good"].get_color() == "tab:red"


def test_thresholds_and_default_limits(data):
    y, p, _ = data
    fig, ax = plt.subplots()
    th = np.arange(0.05, 0.5, 0.05)
    res = show_decision_curve(y_prob=p, y=y, thresholds=th, ax=ax, return_df=True)
    assert np.allclose(sorted(res["threshold"].unique()), th)
    assert ax.get_xlim() == pytest.approx((0.05, 0.45))
    lo, hi = ax.get_ylim()
    assert lo < 0 < hi


def test_interventions_avoided(data):
    y, p, _ = data
    fig, ax = plt.subplots()
    show_decision_curve(
        y_prob=p,
        y=y,
        plot_type="interventions_avoided",
        thresholds=np.arange(0.05, 0.5, 0.05),
        ax=ax,
    )
    assert [ln.get_label() for ln in ax.get_lines()] == ["Model 1"]
    assert "per 100 Patients" in ax.get_ylabel()


def test_survival_dca(data):
    y, p, _ = data
    rng = np.random.default_rng(1)
    t = rng.exponential(3, len(y))
    fig, ax = plt.subplots()
    res = show_decision_curve(
        y_prob=p,
        y=y,
        time_to_event=t,
        time_horizon=2,
        thresholds=np.arange(0, 0.5, 0.05),
        ax=ax,
        return_df=True,
    )
    assert set(res["model"]) == {"Model 1", "Treat All", "Treat None"}


def test_saves_and_shows_own_figure(data, tmp_path, monkeypatch):
    y, p, _ = data
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    show_decision_curve(
        y_prob=p,
        y=y,
        save_plot=True,
        image_path_png=str(tmp_path),
        image_filename="dca",
    )
    assert (tmp_path / "dca.png").exists()
    plt.close("all")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"plot_type": "roc"}, "plot_type"),
        ({"thresholds": [0.1, 1.0]}, "thresholds"),
        ({"time_horizon": 2}, "together"),
    ],
)
def test_validation(data, kwargs, match):
    y, p, _ = data
    with pytest.raises(ValueError, match=match):
        show_decision_curve(y_prob=p, y=y, **kwargs)


def test_models_on_different_cohorts_rejected(data):
    y, p, _ = data
    with pytest.raises(ValueError, match="one cohort"):
        show_decision_curve(y_prob=[p[:1000], p[1000:]], y=[y[:1000], y[1000:]])


def test_missing_dcurves_raises(data, monkeypatch):
    y, p, _ = data
    monkeypatch.setitem(sys.modules, "dcurves", None)
    with pytest.raises(ImportError, match=r"model_metrics\[dca\]"):
        show_decision_curve(y_prob=p, y=y)
