"""Tests for show_class_separation."""

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from scipy import stats

from model_metrics import show_class_separation, reclassification_table


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2)
    n = 2000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    lp = -2 + 0.9 * x1 + 0.7 * x2
    y = rng.binomial(1, 1 / (1 + np.exp(-lp)))
    pa = 1 / (1 + np.exp(-(-2 + 0.9 * x1)))
    pb = 1 / (1 + np.exp(-lp))
    return y, pa, pb


def test_statistics(data):
    y, _, pb = data
    df = show_class_separation(
        y_prob=pb, y=y, ax=plt.subplots()[1], return_df=True, decimal_places=10
    )
    r = df.iloc[0]
    assert r["Discrimination Slope"] == pytest.approx(
        pb[y == 1].mean() - pb[y == 0].mean(), abs=1e-9
    )
    assert r["KS Statistic"] == pytest.approx(
        stats.ks_2samp(pb[y == 1], pb[y == 0]).statistic, abs=1e-9
    )
    assert r["N"] == len(y) and r["Events"] == y.sum()


def test_slope_difference_equals_idi(data):
    y, pa, pb = data
    df = show_class_separation(
        y_prob=[pa, pb],
        y=y,
        subplots=True,
        return_df=True,
        decimal_places=12,
    )
    plt.close("all")
    idi = (
        reclassification_table(
            y_prob=[pa, pb], y=y, risk_cutoffs=[0.1], return_df=True, decimal_places=12
        )["summary"]
        .set_index("Metric")
        .loc["IDI", "Estimate"]
    )
    diff = df["Discrimination Slope"].iloc[1] - df["Discrimination Slope"].iloc[0]
    assert diff == pytest.approx(idi, abs=1e-9)


def test_kde_draws_two_classes_and_threshold(data):
    y, _, pb = data
    fig, ax = plt.subplots()
    show_class_separation(y_prob=pb, y=y, model_title="Full", threshold=0.2, ax=ax)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[0].startswith("Non-events (n = ")
    assert labels[1].startswith("Events (n = ")
    assert labels[2] == "Threshold = 0.2"
    assert ax.get_title().startswith("Full\nDiscrimination slope = ")
    assert ax.get_xlim() == (0, 1)


def test_hist_and_custom_labels(data):
    y, _, pb = data
    fig, ax = plt.subplots()
    show_class_separation(
        y_prob=pb,
        y=y,
        plot_type="hist",
        bins=20,
        class_labels=("Survived", "Died"),
        show_stats=False,
        ax=ax,
    )
    assert len(ax.patches) == 40
    assert ax.get_title() == "Model 1"
    assert [t.get_text().split(" (")[0] for t in ax.get_legend().get_texts()] == [
        "Survived",
        "Died",
    ]


def test_threshold_dict_per_model(data):
    y, pa, pb = data
    show_class_separation(
        y_prob=[pa, pb],
        y=y,
        model_title=["A", "B"],
        threshold={"B": 0.3},
        subplots=True,
    )
    axes = plt.gcf().axes
    assert all(
        "Threshold" not in t.get_text() for t in axes[0].get_legend().get_texts()
    )
    assert "Threshold = 0.3" in [t.get_text() for t in axes[1].get_legend().get_texts()]
    plt.close("all")


def test_one_figure_per_model(data, monkeypatch):
    y, pa, pb = data
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    show_class_separation(y_prob=[pa, pb], y=y)
    assert len(shown) == 2
    plt.close("all")


def test_title_suppressed_keeps_stats(data):
    y, _, pb = data
    fig, ax = plt.subplots()
    show_class_separation(y_prob=pb, y=y, title="", ax=ax)
    assert ax.get_title().startswith("Discrimination slope")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"plot_type": "violin"}, "plot_type"),
        ({"subplots": True, "ax": "x"}, "subplots"),
    ],
)
def test_validation(data, kwargs, match):
    y, _, pb = data
    with pytest.raises(ValueError, match=match):
        show_class_separation(y_prob=pb, y=y, **kwargs)


def test_ax_with_several_models_rejected(data):
    y, pa, pb = data
    with pytest.raises(ValueError, match="single model"):
        show_class_separation(y_prob=[pa, pb], y=y, ax=plt.subplots()[1])


def test_single_class_rejected():
    with pytest.raises(ValueError, match="both events and non-events"):
        show_class_separation(y_prob=np.array([0.1, 0.2]), y=np.array([0, 0]))
