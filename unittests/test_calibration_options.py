"""Tests for quantile binning and per-bin confidence intervals in
show_calibration_curve, plus the private helpers behind them.
"""

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from model_metrics import show_calibration_curve, combine_plots
from model_metrics.metrics_utils import (
    _calibration_bins,
    _calibration_ci,
    _wilson_ci,
)

################################################################################
################################### Fixtures ###################################
################################################################################


@pytest.fixture(scope="module")
def rare_data():
    """Rare-outcome binary data: low-risk predictions bunch near zero."""
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 12, size=1000)
    y = pd.Series(rng.binomial(1, p))
    return p, y


@pytest.fixture(scope="module")
def cohorts():
    """Two cohorts of different sizes, for per-cohort `y` lists."""
    rng = np.random.default_rng(1)
    p_a = rng.uniform(size=300)
    p_b = rng.uniform(size=500)
    y_a = pd.Series(rng.binomial(1, p_a))
    y_b = pd.Series(rng.binomial(1, p_b))
    return [p_a, p_b], [y_a, y_b]


@pytest.fixture(scope="module")
def mc_fit():
    """Small three-class model: (model, X, y)."""
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    y = pd.Series(rng.integers(0, 3, 400))
    return LogisticRegression(max_iter=500).fit(X, y), X, y


def _curve_lines(ax):
    """Plotted calibration lines, excluding the diagonal and error-bar caps."""
    return [
        ln
        for ln in ax.get_lines()
        if ln.get_label() != "Perfectly Calibrated"
        and not ln.get_label().startswith("_")
    ]


def _errorbar_segments(ax):
    """Vertical error-bar segments drawn on `ax`."""
    return [c for c in ax.collections if isinstance(c, LineCollection)]


################################################################################
############################### _calibration_bins ##############################
################################################################################


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("n_bins", [3, 5, 10])
@pytest.mark.parametrize("seed", range(5))
def test_bins_match_sklearn(strategy, n_bins, seed):
    rng = np.random.default_rng(seed)
    p = np.round(rng.beta(0.6, 4, size=250), 2)  # rounding forces ties
    y = rng.binomial(1, p)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy=strategy)
    cal = _calibration_bins(y, p, n_bins, strategy)
    np.testing.assert_array_equal(cal["frac_pos"], prob_true)
    np.testing.assert_array_equal(cal["mean_pred"], prob_pred)
    assert cal["n"].sum() == len(p)
    assert cal["events"].sum() == y.sum()


def test_bins_accept_minus_one_one_labels():
    rng = np.random.default_rng(3)
    p = rng.uniform(size=200)
    y = rng.binomial(1, p)
    a = _calibration_bins(y, p, 5)
    b = _calibration_bins(2 * y - 1, p, 5)
    np.testing.assert_array_equal(a["frac_pos"], b["frac_pos"])


def test_quantile_bins_near_equal_counts(rare_data):
    p, y = rare_data
    n = _calibration_bins(y, p, 5, "quantile")["n"]
    assert n.max() - n.min() <= 1
    # equal-width bins put nearly everyone in the first bin
    assert _calibration_bins(y, p, 5, "uniform")["n"][0] > 0.9 * len(p)


def test_bins_drop_empty_bins():
    p = np.array([0.05, 0.06, 0.95, 0.96])
    y = np.array([0, 1, 1, 1])
    cal = _calibration_bins(y, p, 10)
    assert len(cal["n"]) == 2
    assert (cal["n"] > 0).all()


@pytest.mark.parametrize(
    "y, p, match",
    [
        ([0, 1, 2], [0.1, 0.5, 0.9], "binary labels"),
        (["a", "b", "a"], [0.1, 0.5, 0.9], "binary labels"),
        ([0, 1, 1], [0.1, 0.5, 1.2], "outside"),
        ([0, 1], [0.1, 0.5, 0.9], "lengths differ"),
    ],
)
def test_bins_input_validation(y, p, match):
    with pytest.raises(ValueError, match=match):
        _calibration_bins(y, p, 5)


def test_bins_invalid_strategy():
    with pytest.raises(ValueError, match="strategy"):
        _calibration_bins([0, 1], [0.2, 0.8], 5, "kmeans")


################################################################################
################################ Wilson interval ###############################
################################################################################


def test_wilson_known_value():
    lo, hi = _wilson_ci(3, 10, z=1.959963984540054)
    assert lo == pytest.approx(0.10779, abs=1e-5)
    assert hi == pytest.approx(0.60322, abs=1e-5)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 50, 999, 5000])
def test_wilson_edges_contain_p_and_stay_in_unit_interval(n):
    for k in (0, n):
        lo, hi = _wilson_ci(k, n)
        p = k / n
        assert 0.0 <= lo <= p <= hi <= 1.0


def test_wilson_contains_p_everywhere():
    for n in range(1, 120):
        for k in range(n + 1):
            lo, hi = _wilson_ci(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_empty_bin_is_nan():
    assert all(np.isnan(_wilson_ci(0, 0)))


def test_ci_level_widens_interval():
    lo90, hi90 = _calibration_ci([5], [40], level=0.90)
    lo99, hi99 = _calibration_ci([5], [40], level=0.99)
    assert lo99[0] < lo90[0] and hi99[0] > hi90[0]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "bootstrap"}, "ci_method"),
        ({"level": 1.0}, "ci_level"),
        ({"level": 0}, "ci_level"),
    ],
)
def test_calibration_ci_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _calibration_ci([1], [10], **kwargs)


################################################################################
######################## show_calibration_curve options ########################
################################################################################


def test_defaults_plot_sklearn_points(rare_data):
    p, y = rare_data
    fig, ax = plt.subplots()
    show_calibration_curve(y_prob=p, y=y, bins=5, ax=ax)
    (line,) = _curve_lines(ax)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=5)
    np.testing.assert_array_equal(line.get_xdata(), prob_pred)
    np.testing.assert_array_equal(line.get_ydata(), prob_true)
    assert not _errorbar_segments(ax)
    assert not ax.texts


def test_quantile_plots_sklearn_quantile_points(rare_data):
    p, y = rare_data
    fig, ax = plt.subplots()
    show_calibration_curve(y_prob=p, y=y, bins=5, strategy="quantile", ax=ax)
    (line,) = _curve_lines(ax)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
    np.testing.assert_array_equal(line.get_xdata(), prob_pred)
    np.testing.assert_array_equal(line.get_ydata(), prob_true)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"strategy": "kmeans"}, "strategy"),
        ({"ci_method": "bootstrap"}, "ci_method"),
        ({"ci_level": 95}, "ci_level"),
    ],
)
def test_invalid_options_raise(rare_data, kwargs, match):
    p, y = rare_data
    with pytest.raises(ValueError, match=match):
        show_calibration_curve(y_prob=p, y=y, **kwargs)


def test_show_ci_bars_bracket_points_with_curve_color(rare_data):
    p, y = rare_data
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=p,
        y=y,
        bins=5,
        strategy="quantile",
        show_ci=True,
        curve_kwgs={"Model 1": {"color": "tab:red"}},
        ax=ax,
    )
    (line,) = _curve_lines(ax)
    (bars,) = _errorbar_segments(ax)
    segs = bars.get_segments()
    assert len(segs) == len(line.get_xdata())
    for seg, yi in zip(segs, line.get_ydata()):
        lo, hi = sorted(seg[:, 1])
        assert 0.0 <= lo <= yi <= hi <= 1.0
    assert tuple(bars.get_colors()[0]) == to_rgba("tab:red")


def test_show_ci_no_negative_yerr_at_extremes():
    """Bins with all or no events must not raise on negative yerr."""
    p = np.r_[np.full(50, 0.02), np.full(50, 0.98)]
    y = np.r_[np.zeros(50, int), np.ones(50, int)]
    fig, ax = plt.subplots()
    show_calibration_curve(y_prob=p, y=y, bins=5, show_ci=True, ax=ax)
    (bars,) = _errorbar_segments(ax)
    assert len(bars.get_segments()) == 2


def test_show_bin_counts_annotates_each_point(rare_data):
    p, y = rare_data
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=p, y=y, bins=5, strategy="quantile", show_bin_counts=True, ax=ax
    )
    assert [t.get_text() for t in ax.texts] == ["n=200"] * 5


def test_overlay_per_cohort_y_with_ci(cohorts):
    probs, ys = cohorts
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=probs,
        y=ys,
        model_title=["Women", "Men"],
        overlay=True,
        bins=5,
        strategy="quantile",
        show_ci=True,
        show_bin_counts=True,
        ax=ax,
    )
    lines = _curve_lines(ax)
    bars = _errorbar_segments(ax)
    assert len(lines) == 2 and len(bars) == 2
    for line, bar, p, yv in zip(lines, bars, probs, ys):
        prob_true, _ = calibration_curve(yv, p, n_bins=5, strategy="quantile")
        np.testing.assert_array_equal(line.get_ydata(), prob_true)
        assert tuple(bar.get_colors()[0]) == to_rgba(line.get_color())
    assert sorted(t.get_text() for t in ax.texts[:5]) == ["n=60"] * 5
    assert sorted(t.get_text() for t in ax.texts[5:]) == ["n=100"] * 5


def test_subplots_with_ci(cohorts):
    probs, ys = cohorts
    show_calibration_curve(
        y_prob=probs, y=ys, subplots=True, show_ci=True, strategy="quantile"
    )


def test_group_category_with_ci(rare_data):
    p, y = rare_data
    grp = pd.Series(np.where(np.arange(len(p)) % 2, "F", "M"), name="sex")
    fig, ax = plt.subplots()
    show_calibration_curve(
        y_prob=p,
        y=y,
        group_category=grp,
        bins=5,
        strategy="quantile",
        show_ci=True,
        ax=ax,
    )
    assert len(_curve_lines(ax)) == 2
    assert len(_errorbar_segments(ax)) == 2


def test_group_category_respects_external_ax(rare_data):
    p, y = rare_data
    grp = pd.Series(np.where(np.arange(len(p)) % 2, "F", "M"), name="sex")
    fig, ax = plt.subplots()
    n_figs = len(plt.get_fignums())
    show_calibration_curve(y_prob=p, y=y, group_category=grp, bins=5, ax=ax)
    assert len(plt.get_fignums()) == n_figs
    assert {ln.get_label().split(" ")[0] for ln in _curve_lines(ax)} == {"F", "M"}
    assert ax.get_title() == "Calibration Curve: Model 1"


def test_group_category_inside_combine_plots(rare_data):
    p, y = rare_data
    grp = pd.Series(np.where(np.arange(len(p)) % 2, "F", "M"), name="sex")
    combine_plots(
        [
            (
                show_calibration_curve,
                {
                    "y_prob": p,
                    "y": y,
                    "group_category": grp,
                    "strategy": "quantile",
                    "show_ci": True,
                },
            ),
            (
                show_calibration_curve,
                {"y_prob": p, "y": y, "strategy": "quantile", "show_ci": True},
            ),
        ],
        n_cols=2,
    )
    fig = plt.gcf()
    assert len(plt.get_fignums()) == 1
    left, right = fig.axes[:2]
    assert len(_curve_lines(left)) == 2
    assert len(_curve_lines(right)) == 1
    assert len(_errorbar_segments(left)) == 2


def test_group_category_without_ax_still_creates_figure(rare_data):
    p, y = rare_data
    grp = pd.Series(np.where(np.arange(len(p)) % 2, "F", "M"), name="sex")
    plt.close("all")
    show_calibration_curve(y_prob=p, y=y, group_category=grp, bins=5)


def test_multiclass_with_quantile_and_ci(mc_fit):
    model, X, y = mc_fit
    fig, ax = plt.subplots()
    show_calibration_curve(
        model=model, X=X, y=y, strategy="quantile", show_ci=True, bins=5, ax=ax
    )
    assert len(_curve_lines(ax)) == 3
    assert len(_errorbar_segments(ax)) == 3
