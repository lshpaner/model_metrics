"""Tests for show_subgroup_forest and show_delong_heatmap."""

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from model_metrics import (
    show_subgroup_forest,
    show_delong_heatmap,
    delong_roc_test,
    combine_plots,
)
from model_metrics.calibration_stats import _slope_citl


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2)
    n = 3000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    lp = -2 + 0.9 * x1 + 0.7 * x2
    y = rng.binomial(1, 1 / (1 + np.exp(-lp)))
    probs = [
        1 / (1 + np.exp(-(-2 + 0.9 * x1))),
        1 / (1 + np.exp(-lp)),
        1 / (1 + np.exp(-(lp + rng.normal(0, 1, n)))),
    ]
    grp = pd.Series(rng.choice(["A", "B", "C"], n), name="grp")
    return y, probs, grp


################################################################################
################################ Forest plot ###################################
################################################################################


def test_forest_auc_estimates(data):
    y, probs, grp = data
    fig, ax = plt.subplots()
    res = show_subgroup_forest(
        y_prob=probs[1], y=y, group_category=grp, ax=ax, return_df=True
    )
    assert res["Group"].tolist() == ["Overall", "A", "B", "C"]
    for _, r in res.iterrows():
        mask = (
            np.ones(len(y), bool)
            if r["Group"] == "Overall"
            else (grp == r["Group"]).to_numpy()
        )
        assert r["Estimate"] == pytest.approx(roc_auc_score(y[mask], probs[1][mask]))
        assert r["CI Lower"] < r["Estimate"] < r["CI Upper"]
        assert r["N"] == mask.sum() and r["Events"] == y[mask].sum()
    # count annotations for a single model
    assert len(ax.texts) == 4


def test_forest_delong_se_matches_delong_test(data):
    """Single-model DeLong variance is consistent with the paired test."""
    y, probs, grp = data
    res = show_subgroup_forest(
        y_prob=probs[1], y=y, group_category=grp, ax=plt.subplots()[1], return_df=True
    )
    overall = res.iloc[0]
    half = (overall["CI Upper"] - overall["CI Lower"]) / 2
    se = half / 1.959963984540054
    # comparing a model with a constant-score model: var(diff) = var(AUC1)
    d = delong_roc_test(y, probs[1], np.zeros(len(y)), verbose=False, return_dict=True)
    assert se == pytest.approx(d["se_diff"], rel=1e-6)


def test_forest_calibration_slope(data):
    y, probs, grp = data
    res = show_subgroup_forest(
        y_prob=probs[1],
        y=y,
        group_category=grp,
        metric="calibration_slope",
        ax=plt.subplots()[1],
        return_df=True,
    )
    (slope, _), _ = _slope_citl(y, probs[1])
    assert res.iloc[0]["Estimate"] == pytest.approx(slope)


def test_forest_multiple_models_and_column_name(data):
    y, probs, grp = data
    X = pd.DataFrame({"grp": grp})
    fig, ax = plt.subplots()
    res = show_subgroup_forest(
        y_prob=probs,
        X=X,
        y=y,
        model_title=["Base", "Full", "Noisy"],
        group_category="grp",
        ax=ax,
        return_df=True,
    )
    assert len(res) == 12
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "Base",
        "Full",
        "Noisy",
    ]
    assert len(ax.texts) == 0  # no count text with several models


def test_forest_skips_single_class_group(data):
    y, probs, grp = data
    g = grp.copy()
    g[np.flatnonzero(y == 0)[:5]] = "Z"  # group "Z" has only non-events
    with pytest.warns(UserWarning, match="Skipping subgroup 'Z'"):
        res = show_subgroup_forest(
            y_prob=probs[1], y=y, group_category=g, ax=plt.subplots()[1], return_df=True
        )
    assert "Z" not in res["Group"].values


def test_forest_inside_combine_plots(data):
    y, probs, grp = data
    combine_plots(
        [
            (show_subgroup_forest, {"y_prob": probs[1], "y": y, "group_category": grp}),
            (show_delong_heatmap, {"y_prob": probs, "y": y}),
        ],
        n_cols=2,
    )
    assert len(plt.get_fignums()) == 1
    plt.close("all")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"metric": "brier"}, "metric"),
        ({"group_category": None}, "required"),
        ({"group_category": np.array(["A", "B"])}, "rows"),
    ],
)
def test_forest_validation(data, kwargs, match):
    y, probs, grp = data
    args = {"y_prob": probs[1], "y": y, "group_category": grp, **kwargs}
    with pytest.raises(ValueError, match=match):
        show_subgroup_forest(**args)


################################################################################
################################ DeLong heatmap ################################
################################################################################


def test_heatmap_pairs_match_delong_test(data):
    y, probs, _ = data
    fig, ax = plt.subplots()
    res = show_delong_heatmap(
        y_prob=probs,
        y=y,
        model_title=["a", "b", "c"],
        ax=ax,
        return_df=True,
        decimal_places=10,
    )
    assert len(res) == 3
    for _, r in res.iterrows():
        i, j = "abc".index(r["Model A"]), "abc".index(r["Model B"])
        d = delong_roc_test(y, probs[i], probs[j], verbose=False, return_dict=True)
        assert r["p-value"] == pytest.approx(d["p_value"], abs=1e-9)
        assert r["AUC Diff (A - B)"] == pytest.approx(d["auc_diff"], abs=1e-9)


def test_heatmap_matrix_and_annotations(data):
    y, probs, _ = data
    fig, ax = plt.subplots()
    show_delong_heatmap(y_prob=probs, y=y, value="auc_diff", ax=ax)
    mat = ax.images[0].get_array()
    assert np.allclose(mat, -mat.T, equal_nan=True)  # antisymmetric
    texts = [t.get_text() for t in ax.texts]
    assert len(texts) == 9 and sum(t.startswith("AUC") for t in texts) == 3
    assert "-0.000" not in texts


def test_heatmap_p_adjust(data):
    y, probs, _ = data
    res = show_delong_heatmap(
        y_prob=probs,
        y=y,
        p_adjust="bonferroni",
        ax=plt.subplots()[1],
        return_df=True,
        decimal_places=10,
    )
    expected = np.minimum(res["p-value"] * 3, 1)
    np.testing.assert_allclose(res["Adjusted p-value"], expected, atol=1e-9)


def test_heatmap_small_p_formatting(data):
    y, probs, _ = data
    fig, ax = plt.subplots()
    show_delong_heatmap(y_prob=probs[:2], y=y, ax=ax)
    assert "<0.001" in [t.get_text() for t in ax.texts]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"value": "z"}, "value"),
        ({"p_adjust": "sidak"}, "p_adjust"),
    ],
)
def test_heatmap_validation(data, kwargs, match):
    y, probs, _ = data
    with pytest.raises(ValueError, match=match):
        show_delong_heatmap(y_prob=probs, y=y, **kwargs)


def test_heatmap_needs_two_models(data):
    y, probs, _ = data
    with pytest.raises(ValueError, match="at least two"):
        show_delong_heatmap(y_prob=probs[0], y=y)
