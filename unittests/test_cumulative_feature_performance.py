import numpy as np
import pandas as pd
import pytest
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_metrics.model_evaluator import show_cumulative_feature_performance
from model_metrics.feature_selection_utils import _retained_fractions
from model_metrics.metrics_utils import _resolve_task, _validate_metrics_for_task
from model_metrics.feature_selection_utils import _resolve_feature_groups
from sklearn.metrics import roc_auc_score


# -----------------------------------------------------------------------------------
# Lightweight NaN-tolerant stubs. These avoid fitting any real estimator, so the
# tests are fast, deterministic, and free of the OpenMP threading issues that make
# HistGradientBoosting hang in some WSL/conda environments. Predictions ignore NaN
# (via nanmean), which is exactly what the ablation needs.
# -----------------------------------------------------------------------------------
def _nan_score(X):
    Xv = np.asarray(X, dtype=float)
    return np.nan_to_num(np.nanmean(Xv, axis=1), nan=0.0)


class _StubEstimator:
    def __init__(self, n_features):
        self.feature_importances_ = np.linspace(1.0, 0.1, n_features)


class _Inner:
    def __init__(self, est):
        self.estimator = est


class _StubClfWrapper:
    def __init__(self, names):
        self.estimator = _Inner(_StubEstimator(len(names)))
        self._names = names

    def get_feature_names(self):
        return self._names

    def predict_proba(self, X):
        p1 = 1.0 / (1.0 + np.exp(-_nan_score(X)))
        return np.column_stack([1.0 - p1, p1])


class _StubRegressor:
    def __init__(self, names):
        self.feature_names_in_ = np.array(names)
        self.feature_importances_ = np.linspace(1.0, 0.1, len(names))

    def predict(self, X):
        return _nan_score(X)

class _RecordingClfWrapper:
    """Stub that keeps every frame it is asked to score, so the tests can
    inspect what blanking actually handed to the model."""

    def __init__(self, names):
        self.estimator = _Inner(_StubEstimator(len(names)))
        self._names = names
        self.seen = []

    def get_feature_names(self):
        return self._names

    def predict_proba(self, X):
        self.seen.append(X.copy())
        num = X.select_dtypes(include="number")
        if num.shape[1] == 0:
            half = np.full(len(X), 0.5)
            return np.column_stack([half, half])
        p1 = 1.0 / (1.0 + np.exp(-_nan_score(num)))
        return np.column_stack([1.0 - p1, p1])


@pytest.fixture
def mixed_dtype_clf():
    """Numeric + categorical frame. Importance order is m0 > m1 > m2, so the
    categorical is blanked at k=1 and k=2 and retained at k=3."""
    rng = np.random.RandomState(0)
    n = 200
    X = pd.DataFrame(
        {
            "m0": rng.randn(n),
            "m1": rng.randn(n),
            "m2": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        }
    )
    y = (X["m0"] + rng.randn(n) * 0.4 > 0).astype(int).values
    return _RecordingClfWrapper(list(X.columns)), X, y

@pytest.fixture
def clf_bundle():
    rng = np.random.RandomState(0)
    cols = [f"c{i}" for i in range(6)]
    X = pd.DataFrame(rng.randn(300, 6), columns=cols)
    y = (X["c0"] + X["c1"] + rng.randn(300) * 0.4 > 0).astype(int).values
    return _StubClfWrapper(cols), X, y


@pytest.fixture
def reg_bundle():
    rng = np.random.RandomState(0)
    cols = [f"r{i}" for i in range(6)]
    X = pd.DataFrame(rng.randn(300, 6), columns=cols)
    y = (X["r0"] * 2 + X["r1"] + rng.randn(300) * 0.4).values
    return _StubRegressor(cols), X, y


def test_requires_y(clf_bundle):
    model, X, _ = clf_bundle
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(model=model, X=X, y=None)


def test_both_model_and_yprobs_raises(clf_bundle):
    model, X, y = clf_bundle
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(model=model, X=X, y=y, y_probs={1: y})


def test_neither_model_nor_yprobs_raises(clf_bundle):
    _, _, y = clf_bundle
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(y=y)


def test_model_mode_returns_scores_df(clf_bundle):
    model, X, y = clf_bundle
    df = show_cumulative_feature_performance(model, X, y, return_df=True)
    assert "n_features" in df.columns and len(df) >= 1


def test_return_retention_df(clf_bundle):
    model, X, y = clf_bundle
    ret = show_cumulative_feature_performance(model, X, y, return_retention=True)
    assert ret.index.name == "retain_level"


def test_return_both_is_dict(clf_bundle):
    model, X, y = clf_bundle
    out = show_cumulative_feature_performance(
        model, X, y, return_df=True, return_retention=True
    )
    assert set(out.keys()) == {"scores", "retention"}


def test_yprobs_mode_runs(clf_bundle):
    _, _, y = clf_bundle
    yprobs = {k: np.random.RandomState(k).rand(len(y)) for k in range(1, 5)}
    df = show_cumulative_feature_performance(y=y, y_probs=yprobs, return_df=True)
    assert len(df) == 4


def test_yprobs_must_be_dict(clf_bundle):
    _, _, y = clf_bundle
    with pytest.raises(TypeError):
        show_cumulative_feature_performance(y=y, y_probs=[0.1, 0.2, 0.3])


def test_task_classifier_is_classification(clf_bundle):
    model, _, _ = clf_bundle
    assert _resolve_task("auto", model, None) == "classification"


def test_task_regressor_is_regression(reg_bundle):
    model, _, _ = reg_bundle
    assert _resolve_task("auto", model, None) == "regression"


def test_family_reg_metric_on_classifier_raises(clf_bundle):
    model, X, y = clf_bundle
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(model, X, y, metrics=["roc_auc", "mae"])


def test_family_clf_metric_on_regressor_raises(reg_bundle):
    model, X, y = reg_bundle
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(model, X, y, metrics=["r2", "roc_auc"])


def test_yprobs_mixed_family_raises(clf_bundle):
    _, _, y = clf_bundle
    yprobs = {k: np.random.RandomState(k).rand(len(y)) for k in range(1, 4)}
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(
            y=y, y_probs=yprobs, metrics=["roc_auc", "mae"]
        )


def test_validate_metrics_direct():
    with pytest.raises(ValueError):
        _validate_metrics_for_task(["mae"], "classification")
    with pytest.raises(ValueError):
        _validate_metrics_for_task(["roc_auc"], "regression")
    _validate_metrics_for_task(["roc_auc", "precision"], "classification")
    _validate_metrics_for_task(["r2", "rmse"], "regression")


def test_label_metrics_run(clf_bundle):
    model, X, y = clf_bundle
    df = show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "precision", "recall", "f1", "accuracy"],
        return_df=True,
    )
    for col in ["ROC AUC", "Precision", "Recall", "F1", "Accuracy"]:
        assert col in df.columns


def test_regression_defaults_run(reg_bundle):
    model, X, y = reg_bundle
    df = show_cumulative_feature_performance(model, X, y, return_df=True)
    assert any("R" in c for c in df.columns)


def test_display_absolute_and_gains(clf_bundle):
    model, X, y = clf_bundle
    show_cumulative_feature_performance(model, X, y, display="absolute")
    show_cumulative_feature_performance(model, X, y, display="cumulative_gains")


def test_display_invalid_raises(clf_bundle):
    model, X, y = clf_bundle
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(model, X, y, display="bogus")


def test_x_as_percent_and_smooth(clf_bundle):
    model, X, y = clf_bundle
    show_cumulative_feature_performance(model, X, y, x_as_percent=True, smooth=True)


def test_retain_threshold_runs(clf_bundle):
    model, X, y = clf_bundle
    show_cumulative_feature_performance(model, X, y, retain_threshold=0.95)


def test_saves_via_arbitrary_extension(tmp_path, clf_bundle):
    model, X, y = clf_bundle
    show_cumulative_feature_performance(
        model, X, y, image_filename=str(tmp_path / "perf.pdf")
    )
    assert (tmp_path / "perf.pdf").exists()


def test_accepts_ax(clf_bundle):
    model, X, y = clf_bundle
    fig, ax = plt.subplots()
    show_cumulative_feature_performance(model, X, y, ax=ax)


def test_retained_fractions_reach_one_at_full():
    results = pd.DataFrame({"n_features": [1, 2, 3], "ROC AUC": [0.7, 0.85, 0.95]})
    resolved = [("ROC AUC", None, True, "score")]
    frac = _retained_fractions(results, resolved)
    assert frac["ROC AUC"].iloc[-1] == pytest.approx(1.0)


def test_retained_fractions_inverts_lower_is_better():
    results = pd.DataFrame({"n_features": [1, 2], "Brier": [0.2, 0.1]})
    resolved = [("Brier", None, False, "score")]
    frac = _retained_fractions(results, resolved)
    assert frac["Brier"].iloc[0] == pytest.approx(0.5)
    assert frac["Brier"].iloc[-1] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# order= as a subset (regression coverage)
# --------------------------------------------------------------------------- #
def test_subset_order_holds_out_unlisted_features(flat_clf):
    """A partial `order` must blank everything it does not name.

    Before the fix, unlisted features stayed in play, so the final row was the
    full-model score wearing a top-k label.
    """
    model, X, y = flat_clf
    full = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], return_df=True
    )
    sub = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], order=["f0", "f1"], return_df=True
    )
    assert len(sub) == 2
    assert sub["ROC AUC"].iloc[-1] != pytest.approx(full["ROC AUC"].iloc[-1])


def test_subset_order_matches_manual_blanking(flat_clf):
    model, X, y = flat_clf
    keep = ["f0", "f1", "f2"]
    sub = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], order=keep, return_df=True
    )
    Xm = X.copy()
    for c in X.columns:
        if c not in keep:
            Xm[c] = np.nan
    manual = roc_auc_score(y, model.predict_proba(Xm)[:, 1])
    assert sub["ROC AUC"].iloc[-1] == pytest.approx(manual)


def test_subset_order_warns_about_held_out(flat_clf, capsys):
    model, X, y = flat_clf
    show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], order=["f0", "f1"]
    )
    assert "not in the ranking" in capsys.readouterr().out


def test_full_order_is_unchanged(flat_clf):
    """A complete `order` (just a reordering) must behave as before."""
    model, X, y = flat_clf
    default = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], return_df=True
    )
    full_order = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], order=list(X.columns), return_df=True
    )
    assert len(default) == len(full_order)
    assert default["ROC AUC"].iloc[-1] == pytest.approx(full_order["ROC AUC"].iloc[-1])


# --------------------------------------------------------------------------- #
# grouped sweeps
# --------------------------------------------------------------------------- #
def test_grouped_sweep_counts_variables_and_blanks_together(encoded_clf):
    model, Xt, y, ct = encoded_clf
    res = show_cumulative_feature_performance(
        model,
        Xt,
        y,
        metrics=["roc_auc"],
        feature_groups="auto",
        column_transformer=ct,
        return_df=True,
    )
    assert res["n_features"].max() == 3  # variables, not the 5 columns
    assert res.iloc[-1]["features"] == ["CKD Stage", "age", "egfr"] or set(
        res.iloc[-1]["features"]
    ) == {"age", "egfr", "CKD Stage"}

    # a grouped step must match manual blanking of all member columns
    mapping = _resolve_feature_groups("auto", list(Xt.columns), ct)
    row = res.iloc[1]
    keep_cols = {c for c in Xt.columns if mapping.get(c, c) in set(row["features"])}
    Xm = Xt.copy()
    for c in Xt.columns:
        if c not in keep_cols:
            Xm[c] = np.nan
    assert roc_auc_score(y, model.predict_proba(Xm)[:, 1]) == pytest.approx(
        row["ROC AUC"]
    )


# --------------------------------------------------------------------------- #
# include_retained_pct and the features column
# --------------------------------------------------------------------------- #
def test_features_column_is_ranked_prefix_and_last(flat_clf):
    model, X, y = flat_clf
    res = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], return_df=True
    )
    assert list(res.columns)[-1] == "features"
    order = res.iloc[-1]["features"]
    for _, row in res.iterrows():
        assert row["features"] == order[: row["n_features"]]


def test_features_column_still_last_with_pct(flat_clf):
    model, X, y = flat_clf
    res = show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "brier"],
        return_df=True,
        include_retained_pct=True,
    )
    assert list(res.columns)[-1] == "features"


def test_retained_pct_default_off(flat_clf):
    model, X, y = flat_clf
    res = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], return_df=True
    )
    assert not any("% of full" in c for c in res.columns)


def test_retained_pct_higher_is_better_ratio(flat_clf):
    model, X, y = flat_clf
    res = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], return_df=True, include_retained_pct=True
    )
    full = res["ROC AUC"].iloc[-1]
    assert np.allclose(res["ROC AUC (% of full)"], res["ROC AUC"] / full * 100)
    assert res["ROC AUC (% of full)"].iloc[-1] == pytest.approx(100.0)


def test_retained_pct_lower_is_better_is_inverted(flat_clf):
    model, X, y = flat_clf
    res = show_cumulative_feature_performance(
        model, X, y, metrics=["brier"], return_df=True, include_retained_pct=True
    )
    b = "Brier Score (lower is better)"
    full = res[b].iloc[-1]
    assert np.allclose(res[f"{b} (% of full)"], full / res[b] * 100)
    assert res[f"{b} (% of full)"].iloc[-1] == pytest.approx(100.0)


def test_no_features_column_in_yprobs_mode(flat_clf):
    _, _, y = flat_clf
    yp = {k: np.random.RandomState(k).rand(len(y)) for k in range(1, 4)}
    res = show_cumulative_feature_performance(
        y=y, y_probs=yp, metrics=["roc_auc"], return_df=True, include_retained_pct=True
    )
    assert "features" not in res.columns
    assert "ROC AUC (% of full)" in res.columns


# --------------------------------------------------------------------------- #
# retain dict
# --------------------------------------------------------------------------- #
def test_retain_dict_equals_separate_args(flat_clf):
    model, X, y = flat_clf
    a = show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "average_precision"],
        retain={"average_precision": 0.95},
        return_features=True,
    )
    b = show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "average_precision"],
        retain_metric="average_precision",
        retain_threshold=0.95,
        return_features=True,
    )
    assert a == b


def test_retain_with_separate_args_raises(flat_clf):
    model, X, y = flat_clf
    with pytest.raises(ValueError, match="not both"):
        show_cumulative_feature_performance(
            model,
            X,
            y,
            metrics=["roc_auc"],
            retain={"roc_auc": 0.95},
            retain_threshold=0.9,
        )
    with pytest.raises(ValueError, match="not both"):
        show_cumulative_feature_performance(
            model,
            X,
            y,
            metrics=["roc_auc"],
            retain={"roc_auc": 0.95},
            retain_metric="roc_auc",
        )


def test_retain_must_be_nonempty_dict(flat_clf):
    model, X, y = flat_clf
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(
            model, X, y, metrics=["roc_auc"], retain=0.95
        )
    with pytest.raises(ValueError):
        show_cumulative_feature_performance(model, X, y, metrics=["roc_auc"], retain={})


def test_retain_single_metric_only(flat_clf):
    model, X, y = flat_clf
    with pytest.raises(ValueError, match="single metric"):
        show_cumulative_feature_performance(
            model,
            X,
            y,
            metrics=["roc_auc", "average_precision"],
            retain={"roc_auc": 0.9, "average_precision": 0.9},
        )


def test_unknown_retain_metric_raises_with_input_keys(flat_clf):
    model, X, y = flat_clf
    with pytest.raises(ValueError) as exc:
        show_cumulative_feature_performance(
            model, X, y, metrics=["roc_auc", "brier"], retain={"average_precision": 0.9}
        )
    msg = str(exc.value)
    assert "'roc_auc'" in msg and "'brier'" in msg
    assert "lower is better" not in msg  # display labels must not leak


# --------------------------------------------------------------------------- #
# per-metric styling
# --------------------------------------------------------------------------- #
def _markers(fig):
    return [
        ln.get_marker()
        for ax in fig.axes
        for ln in ax.get_lines()
        if ln.get_marker() not in (None, "None")
    ]


def test_default_markers_are_circles(flat_clf):
    model, X, y = flat_clf
    show_cumulative_feature_performance(model, X, y, metrics=["roc_auc"])
    assert set(_markers(plt.gcf())) == {"o"}


def test_flat_marker_kwgs_applies_to_all(flat_clf):
    model, X, y = flat_clf
    show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "average_precision"],
        marker_kwgs={"marker": "^", "markersize": 9},
    )
    assert set(_markers(plt.gcf())) == {"^"}


def test_per_metric_marker_kwgs(flat_clf):
    model, X, y = flat_clf
    show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "average_precision"],
        marker_kwgs={"roc_auc": {"marker": "^"}, "average_precision": {"marker": "s"}},
    )
    assert set(_markers(plt.gcf())) == {"^", "s"}


def test_per_metric_curve_colors(flat_clf):
    import matplotlib.colors as mc

    model, X, y = flat_clf
    show_cumulative_feature_performance(
        model,
        X,
        y,
        metrics=["roc_auc", "average_precision"],
        curve_kwgs={
            "roc_auc": {"color": "navy"},
            "average_precision": {"color": "orange"},
        },
    )
    colors = {
        mc.to_hex(ln.get_color()) for ax in plt.gcf().axes for ln in ax.get_lines()
    }
    assert mc.to_hex("navy") in colors and mc.to_hex("orange") in colors


def test_markers_honoured_in_smooth_path(flat_clf):
    """The smoothed branch used to hardcode 'o', ignoring marker_kwgs."""
    model, X, y = flat_clf
    show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], smooth=True, marker_kwgs={"marker": "D"}
    )
    assert set(_markers(plt.gcf())) == {"D"}


def test_unknown_per_metric_style_key_raises(flat_clf):
    model, X, y = flat_clf
    with pytest.raises(ValueError, match="unknown metric keys"):
        show_cumulative_feature_performance(
            model, X, y, metrics=["roc_auc"], marker_kwgs={"nope": {"marker": "^"}}
        )

# --------------------------------------------------------------------------- #
# y_probs length validation
# --------------------------------------------------------------------------- #
def test_yprobs_length_mismatch_raises_and_names_the_key(clf_bundle):
    _, _, y = clf_bundle
    yp = {
        1: np.random.RandomState(1).rand(len(y)),
        2: np.random.RandomState(2).rand(len(y) - 5),
    }
    with pytest.raises(ValueError) as exc:
        show_cumulative_feature_performance(y=y, y_probs=yp, metrics=["roc_auc"])
    msg = str(exc.value)
    assert "y_probs[2]" in msg
    assert str(len(y) - 5) in msg and str(len(y)) in msg


def test_yprobs_validates_before_scoring(clf_bundle):
    """The bad key must be caught even when it sorts last, so no metric runs
    on a mismatched vector first."""
    _, _, y = clf_bundle
    yp = {1: np.random.RandomState(1).rand(len(y)), 9: np.random.RandomState(9).rand(3)}
    with pytest.raises(ValueError, match=r"y_probs\[9\]"):
        show_cumulative_feature_performance(y=y, y_probs=yp, metrics=["roc_auc"])


def test_yprobs_equal_lengths_pass(clf_bundle):
    _, _, y = clf_bundle
    yp = {k: np.random.RandomState(k).rand(len(y)) for k in range(1, 4)}
    df = show_cumulative_feature_performance(
        y=y, y_probs=yp, metrics=["roc_auc"], return_df=True
    )
    assert len(df) == 3


# --------------------------------------------------------------------------- #
# dtype preservation in the copy path
# --------------------------------------------------------------------------- #
def test_blanked_categorical_keeps_its_dtype(mixed_dtype_clf):
    """A plain scalar assignment replaced the column outright and turned a
    Categorical into float64 NaN, which breaks models fitted with declared
    categorical features."""
    model, X, y = mixed_dtype_clf
    show_cumulative_feature_performance(model, X, y, metrics=["roc_auc"])
    assert len(model.seen) == 3
    for frame in model.seen:
        assert isinstance(frame["m2"].dtype, pd.CategoricalDtype)


def test_blanked_categorical_is_all_nan_and_retained_is_intact(mixed_dtype_clf):
    model, X, y = mixed_dtype_clf
    show_cumulative_feature_performance(model, X, y, metrics=["roc_auc"])
    first, last = model.seen[0], model.seen[-1]
    assert first["m0"].notna().all()
    assert first["m1"].isna().all()
    assert first["m2"].isna().all()
    assert last["m2"].notna().all()
    assert list(last["m2"].astype(str)) == list(X["m2"].astype(str))


def test_categorical_categories_survive_blanking(mixed_dtype_clf):
    model, X, y = mixed_dtype_clf
    show_cumulative_feature_performance(model, X, y, metrics=["roc_auc"])
    assert list(model.seen[0]["m2"].cat.categories) == list(X["m2"].cat.categories)


# --------------------------------------------------------------------------- #
# missing_value castability guard on the fast path
# --------------------------------------------------------------------------- #
def test_non_castable_missing_value_matches_nan_blanking(clf_bundle):
    """None is not castable to float, so the sweep drops to the copy path; on a
    float frame the blanked cells are still NaN and the scores must match."""
    model, X, y = clf_bundle
    fast = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], return_df=True
    )
    slow = show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], missing_value=None, return_df=True
    )
    assert np.allclose(fast["ROC AUC"], slow["ROC AUC"])


def test_string_missing_value_reaches_the_model(clf_bundle):
    """Before the guard this died inside np.full(..., dtype=float) rather than
    reaching predict."""
    model, X, y = clf_bundle
    seen = []

    def _pf(X_in):
        seen.append(X_in.dtypes.copy())
        return np.zeros(len(X_in))

    show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], missing_value="MISSING", proba_func=_pf
    )
    # object under pandas < 3, StringDtype under pandas >= 3
    c5 = seen[0]["c5"]
    assert pd.api.types.is_object_dtype(c5) or pd.api.types.is_string_dtype(c5)
    assert seen[-1].map(pd.api.types.is_numeric_dtype).all()


def test_numeric_sentinel_still_takes_the_fast_path(clf_bundle):
    """-999 is castable, so the buffer path stays in play and every column stays
    float."""
    model, X, y = clf_bundle
    seen = []

    def _pf(X_in):
        seen.append(X_in.copy())
        return np.zeros(len(X_in))

    show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], missing_value=-999.0, proba_func=_pf
    )
    assert seen[0].dtypes.map(pd.api.types.is_numeric_dtype).all()
    assert (seen[0]["c5"] == -999.0).all()

def test_non_castable_missing_value_takes_the_copy_path(clf_bundle):
    model, X, y = clf_bundle
    seen = []

    def _pf(X_in):
        seen.append(X_in.dtypes.copy())
        return np.zeros(len(X_in))

    show_cumulative_feature_performance(
        model, X, y, metrics=["roc_auc"], missing_value=None, proba_func=_pf
    )
    # the fast path would have produced a uniformly float buffer
    assert seen[0]["c5"] != np.dtype("float64")

# -----------------------------------------------------------------------------------
# scores_df mode: redraw from a precomputed scores table, no sweep
# -----------------------------------------------------------------------------------
@pytest.fixture
def clf_scores(clf_bundle):
    model, X, y = clf_bundle
    return show_cumulative_feature_performance(
        model=model, X=X, y=y, progress=False, return_df=True
    )


def test_scores_df_roundtrip_matches_model_mode(clf_bundle, clf_scores):
    model, X, y = clf_bundle
    direct = show_cumulative_feature_performance(
        model=model,
        X=X,
        y=y,
        progress=False,
        retention_levels=(0.9, 0.99),
        include_retained_pct=True,
        return_df=True,
        return_retention=True,
    )
    redrawn = show_cumulative_feature_performance(
        scores_df=clf_scores,
        retention_levels=(0.9, 0.99),
        include_retained_pct=True,
        return_df=True,
        return_retention=True,
    )
    pd.testing.assert_frame_equal(direct["scores"], redrawn["scores"])
    pd.testing.assert_frame_equal(direct["retention"], redrawn["retention"])


def test_scores_df_needs_no_y(clf_scores):
    # no model, X, or y: the table alone is enough
    out = show_cumulative_feature_performance(scores_df=clf_scores, return_df=True)
    assert list(out["n_features"]) == list(clf_scores["n_features"])


def test_scores_df_with_model_raises(clf_bundle, clf_scores):
    model, X, y = clf_bundle
    with pytest.raises(ValueError, match="exactly one"):
        show_cumulative_feature_performance(
            model=model, X=X, y=y, scores_df=clf_scores
        )


def test_scores_df_with_yprobs_raises(clf_bundle, clf_scores):
    _, _, y = clf_bundle
    with pytest.raises(ValueError, match="exactly one"):
        show_cumulative_feature_performance(
            y=y, y_probs={1: y}, scores_df=clf_scores
        )


def test_scores_df_missing_n_features_raises(clf_scores):
    with pytest.raises(ValueError, match="n_features"):
        show_cumulative_feature_performance(
            scores_df=clf_scores.drop(columns="n_features")
        )


def test_scores_df_metric_key_or_label(clf_scores):
    by_key = show_cumulative_feature_performance(
        scores_df=clf_scores, metrics=["roc_auc"], return_df=True
    )
    by_label = show_cumulative_feature_performance(
        scores_df=clf_scores, metrics=["ROC AUC"], return_df=True
    )
    pd.testing.assert_frame_equal(by_key, by_label)
    assert list(by_key.columns) == ["n_features", "ROC AUC", "features"]


def test_scores_df_unknown_metric_raises(clf_scores):
    with pytest.raises(ValueError, match="not found in scores_df"):
        show_cumulative_feature_performance(scores_df=clf_scores, metrics=["r2"])


def test_scores_df_callable_metric_raises(clf_scores):
    with pytest.raises(ValueError, match="not found in scores_df"):
        show_cumulative_feature_performance(
            scores_df=clf_scores, metrics=[roc_auc_score]
        )


def test_scores_df_stringified_features_from_csv(clf_scores, tmp_path):
    path = tmp_path / "scores.csv"
    clf_scores.to_csv(path, index=False)
    loaded = pd.read_csv(path)
    assert isinstance(loaded["features"].iloc[0], str)
    out = show_cumulative_feature_performance(
        scores_df=loaded, return_df=True, return_features=True
    )
    assert out["scores"]["features"].tolist() == clf_scores["features"].tolist()
    assert out["features"] == clf_scores["features"].iloc[-1]


def test_scores_df_return_features_with_retain(clf_bundle, clf_scores):
    model, X, y = clf_bundle
    direct = show_cumulative_feature_performance(
        model=model, X=X, y=y, progress=False,
        retain={"roc_auc": 0.95}, return_features=True,
    )
    redrawn = show_cumulative_feature_performance(
        scores_df=clf_scores, retain={"roc_auc": 0.95}, return_features=True
    )
    assert redrawn == direct


def test_scores_df_without_features_column_return_features_raises(clf_scores):
    with pytest.raises(ValueError, match="return_features requires"):
        show_cumulative_feature_performance(
            scores_df=clf_scores.drop(columns="features"), return_features=True
        )


def test_scores_df_stale_pct_columns_recomputed(clf_scores):
    stale = clf_scores.copy()
    stale["ROC AUC (% of full)"] = -1.0
    out = show_cumulative_feature_performance(
        scores_df=stale, include_retained_pct=True, return_df=True
    )
    assert (out["ROC AUC (% of full)"] > 0).all()
    plain = show_cumulative_feature_performance(scores_df=stale, return_df=True)
    assert "ROC AUC (% of full)" not in plain.columns


def test_scores_df_unsorted_input(clf_scores):
    shuffled = clf_scores.sample(frac=1, random_state=0)
    out = show_cumulative_feature_performance(scores_df=shuffled, return_df=True)
    pd.testing.assert_frame_equal(out, clf_scores)


def test_scores_df_on_supplied_ax(clf_scores):
    fig, ax = plt.subplots()
    show_cumulative_feature_performance(
        scores_df=clf_scores, display="cumulative_gains", x_as_percent=True, ax=ax
    )
    assert len(ax.get_lines()) >= 2
    plt.close(fig)


def test_scores_df_regression_r2_split(reg_bundle):
    model, X, y = reg_bundle
    scores = show_cumulative_feature_performance(
        model=model, X=X, y=y, progress=False, metrics=["r2", "mae"], return_df=True
    )
    fig, ax = plt.subplots()
    show_cumulative_feature_performance(scores_df=scores, ax=ax)
    assert len(fig.axes) == 2  # R2 on its own twin axis
    plt.close(fig)


@pytest.mark.parametrize(
    "marker, n_text, has_line",
    [(True, 1, True), ("line", 0, True), ("label", 1, False), (False, 0, False)],
)
def test_retain_marker(clf_scores, marker, n_text, has_line):
    fig, ax = plt.subplots()
    out = show_cumulative_feature_performance(
        scores_df=clf_scores,
        retain_threshold=0.95,
        retain_marker=marker,
        return_features=True,
        ax=ax,
    )
    assert len(ax.texts) == n_text
    assert any(l.get_linestyle() == "--" for l in ax.get_lines()) == has_line
    assert out == show_cumulative_feature_performance(
        scores_df=clf_scores, retain_threshold=0.95, return_features=True, ax=ax
    )  # threshold still drives the outputs
    plt.close(fig)


def test_retain_marker_invalid_raises(clf_scores):
    with pytest.raises(ValueError, match="retain_marker"):
        show_cumulative_feature_performance(
            scores_df=clf_scores, retain_threshold=0.95, retain_marker="both"
        )


def test_xlim_ylim_applied(clf_scores):
    fig, ax = plt.subplots()
    show_cumulative_feature_performance(
        scores_df=clf_scores, xlim=(0, 3), ylim=(0.4, 1.0), ax=ax
    )
    assert ax.get_xlim() == (0, 3)
    assert ax.get_ylim() == (0.4, 1.0)
    plt.close(fig)


def test_ylim_sets_retain_label_floor(clf_scores):
    fig, ax = plt.subplots()
    show_cumulative_feature_performance(
        scores_df=clf_scores, retain_threshold=0.95, ylim=(0.3, 1.0), ax=ax
    )
    assert ax.texts[0].get_position()[1] == 0.3
    plt.close(fig)


def test_limits_default_unchanged(clf_scores):
    fig1, ax1 = plt.subplots()
    show_cumulative_feature_performance(scores_df=clf_scores, ax=ax1)
    fig2, ax2 = plt.subplots()
    show_cumulative_feature_performance(
        scores_df=clf_scores, xlim=None, ylim=None, ax=ax2
    )
    assert ax1.get_xlim() == ax2.get_xlim() and ax1.get_ylim() == ax2.get_ylim()
    plt.close(fig1)
    plt.close(fig2)