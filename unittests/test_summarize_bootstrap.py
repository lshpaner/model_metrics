"""Tests for bootstrap confidence intervals in summarize_model_performance."""

import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import bootstrap
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import model_metrics.metrics_utils as mu
from model_metrics import summarize_model_performance
from model_metrics.metrics_utils import (
    BOOTSTRAP_METRICS,
    _auc_jackknife,
    _bootstrap_metric_cis,
    _jackknife_replicates,
    _metric_values,
    compute_classification_metrics,
)

PROB = ["AUC ROC", "Average Precision", "Brier Score"]
CELL = re.compile(r"^(-?\d+\.\d+) \((-?\d+\.\d+), (-?\d+\.\d+)\)$")


@pytest.fixture(scope="module")
def binary():
    rng = np.random.default_rng(0)
    n = 1500
    p = rng.beta(1, 6, n)
    y = rng.binomial(1, p)
    return y, p


def _cell(s):
    """Parse 'est (lo, hi)' into three floats."""
    m = CELL.match(s)
    assert m, f"not an 'estimate (lower, upper)' cell: {s!r}"
    return tuple(float(v) for v in m.groups())


def _boot(y, p, **kw):
    kw = {"return_df": True, "bootstrap_ci": True, "progress_bar": False, **kw}
    return summarize_model_performance(y_prob=p, y=y, **kw)


################################################################################
################################ Table format ##################################
################################################################################


def test_every_metric_has_estimate_and_ci_in_one_cell(binary):
    y, p = binary
    df = _boot(y, p, n_bootstraps=200, random_state=1).set_index("Metrics")
    assert df.index.tolist() == list(BOOTSTRAP_METRICS) + ["Model Threshold"]
    plain = summarize_model_performance(y_prob=p, y=y, return_df=True).set_index(
        "Metrics"
    )
    for metric in BOOTSTRAP_METRICS:
        est, lo, hi = _cell(df.loc[metric, "Model 1"])
        assert est == pytest.approx(plain.loc[metric, "Model 1"], abs=1e-3)
        assert lo <= est <= hi
    assert (
        df.loc["Model Threshold", "Model 1"] == plain.loc["Model Threshold", "Model 1"]
    )


def test_no_extra_rows(binary):
    y, p = binary
    df = _boot(y, p, n_bootstraps=50, random_state=1)
    assert not any("CI" in m for m in df["Metrics"])


def test_decimal_places_apply_to_cells(binary):
    y, p = binary
    df = _boot(y, p, n_bootstraps=50, random_state=1, decimal_places=4)
    cell = df.set_index("Metrics").loc["AUC ROC", "Model 1"]
    assert re.match(r"^\d\.\d{4} \(\d\.\d{4}, \d\.\d{4}\)$", cell)


def test_default_output_unchanged(binary):
    y, p = binary
    df = summarize_model_performance(y_prob=p, y=y, return_df=True)
    assert all(not isinstance(v, str) for v in df["Model 1"])


def test_printed_footnote(binary, capsys):
    y, p = binary
    summarize_model_performance(
        y_prob=p,
        y=y,
        bootstrap_ci=True,
        n_bootstraps=50,
        ci_method="bca",
        stratified=True,
        random_state=1,
        progress_bar=False,
    )
    out = capsys.readouterr().out
    assert "Values: estimate (95% CI); BCa bootstrap, 50 resamples, stratified." in out


def test_grouped_cells(binary):
    y, p = binary
    grp = pd.Series(np.where(np.arange(len(y)) % 2, "A", "B"))
    df = _boot(y, p, group_category=grp, n_bootstraps=100, random_state=1)
    m = df.set_index("Metrics")
    for g in ("A", "B"):
        est, lo, hi = _cell(m.loc["AUC ROC", g])
        assert lo <= est <= hi


def test_multiple_models_share_resamples(binary):
    y, p = binary
    df = _boot(
        y, [p, p**0.5], model_title=["a", "b"], n_bootstraps=100, random_state=1
    ).set_index("Metrics")
    # monotone transform: same AUC, and paired resamples give the same CI
    assert df.loc["AUC ROC", "a"] == df.loc["AUC ROC", "b"]


def test_random_state_reproducible(binary):
    y, p = binary
    a = _boot(y, p, n_bootstraps=100, random_state=7)
    b = _boot(y, p, n_bootstraps=100, random_state=7)
    pd.testing.assert_frame_equal(a, b)


def test_ci_level_changes_width(binary):
    y, p = binary
    w = {}
    for level in (0.8, 0.99):
        df = _boot(y, p, n_bootstraps=300, ci_level=level, random_state=3)
        _, lo, hi = _cell(df.set_index("Metrics").loc["AUC ROC", "Model 1"])
        w[level] = hi - lo
    assert w[0.99] > w[0.8]


def test_threshold_metrics_use_model_threshold(binary):
    y, p = binary
    df = _boot(y, p, model_threshold=0.25, n_bootstraps=300, random_state=4)
    m = df.set_index("Metrics")["Model 1"]
    for metric in ("Precision/PPV", "Sensitivity/Recall", "Specificity", "F1-Score"):
        est, lo, hi = _cell(m[metric])
        assert lo <= est <= hi


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"model_type": "regression"}, "binary classification"),
        ({"n_bootstraps": 0}, "n_bootstraps"),
        ({"ci_level": 1}, "ci_level"),
        ({"ci_method": "t"}, "ci_method"),
    ],
)
def test_validation(kwargs, match):
    args = {
        "y_prob": np.array([0.1, 0.8, 0.6, 0.3]),
        "y": np.array([0, 1, 1, 0]),
        "bootstrap_ci": True,
        "return_df": True,
        "progress_bar": False,
        **kwargs,
    }
    if kwargs.get("model_type") == "regression":
        args["y_pred"] = args.pop("y_prob")
    with pytest.raises(ValueError, match=match):
        summarize_model_performance(**args)


def test_multiclass_rejected():
    p = np.tile([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]], (5, 1))
    y = np.tile([0, 1, 2], 5)
    with pytest.raises(ValueError, match="multiclass"):
        summarize_model_performance(y_prob=p, y=y, bootstrap_ci=True)


################################################################################
############################### Progress bar ###################################
################################################################################


def test_progress_bar_shown_and_labelled(binary, capsys):
    y, p = binary
    summarize_model_performance(
        y_prob=p,
        y=y,
        model_title="RF",
        bootstrap_ci=True,
        n_bootstraps=20,
        random_state=1,
        return_df=True,
    )
    assert "Bootstrapping RF" in capsys.readouterr().err


def test_progress_bar_per_group(binary, capsys):
    y, p = binary
    grp = pd.Series(np.where(np.arange(len(y)) % 2, "F", "M"))
    summarize_model_performance(
        y_prob=p,
        y=y,
        model_title="RF",
        group_category=grp,
        bootstrap_ci=True,
        n_bootstraps=10,
        random_state=1,
        return_df=True,
    )
    err = capsys.readouterr().err
    assert "Bootstrapping RF (F)" in err and "Bootstrapping RF (M)" in err


def test_progress_bar_off(binary, capsys):
    y, p = binary
    _boot(y, p, n_bootstraps=20, random_state=1)
    assert "Bootstrapping" not in capsys.readouterr().err


################################################################################
############################ Bootstrap internals ###############################
################################################################################


def test_metric_values_match_table(binary):
    y, p = binary
    yp = (p > 0.3).astype(int)
    v = _metric_values(list(BOOTSTRAP_METRICS), y, yp, p)
    ref = compute_classification_metrics(y, yp, p, 0.3, decimal_places=12)
    for k in BOOTSTRAP_METRICS:
        assert v[k] == pytest.approx(ref[k], abs=1e-10)


def test_auc_jackknife_matches_brute_force(binary):
    y, p = binary
    y, p = y[:300], p[:300]
    bf = [roc_auc_score(np.delete(y, i), np.delete(p, i)) for i in range(len(y))]
    np.testing.assert_allclose(_auc_jackknife(y, p), bf, atol=1e-12)


def test_brier_and_ap_jackknife_match_brute_force(binary):
    y, p = binary
    y, p = y[:200], p[:200]
    bf_b = [brier_score_loss(np.delete(y, i), np.delete(p, i)) for i in range(200)]
    bf_ap = [
        average_precision_score(np.delete(y, i), np.delete(p, i)) for i in range(200)
    ]
    np.testing.assert_allclose(
        _jackknife_replicates("Brier Score", y, p), bf_b, atol=1e-12
    )
    np.testing.assert_allclose(
        _jackknife_replicates("Average Precision", y, p), bf_ap, atol=1e-12
    )


@pytest.mark.parametrize(
    "metric, func",
    [
        ("Precision/PPV", lambda a, b: precision_score(a, b, zero_division=0)),
        ("Sensitivity/Recall", lambda a, b: recall_score(a, b)),
        ("Specificity", lambda a, b: recall_score(a, b, pos_label=0)),
        ("F1-Score", lambda a, b: f1_score(a, b)),
    ],
)
def test_count_metric_jackknife_matches_brute_force(binary, metric, func):
    y, p = binary
    y, p = y[:250], p[:250]
    yp = (p > 0.25).astype(int)
    bf = [func(np.delete(y, i), np.delete(yp, i)) for i in range(len(y))]
    np.testing.assert_allclose(_jackknife_replicates(metric, y, p, yp), bf, atol=1e-12)


def test_ap_jackknife_uses_blocks_for_large_n(binary):
    y, p = binary
    reps = _jackknife_replicates("Average Precision", y, p, max_groups=100)
    assert len(reps) == 100


def test_basic_interval_is_reflected_percentile(binary):
    y, p = binary
    kw = dict(metrics=PROB, n_bootstraps=300, random_state=5, progress_bar=False)
    est, plo, phi = _bootstrap_metric_cis(y, p, ci_method="percentile", **kw)["AUC ROC"]
    _, blo, bhi = _bootstrap_metric_cis(y, p, ci_method="basic", **kw)["AUC ROC"]
    assert blo == pytest.approx(2 * est - phi)
    assert bhi == pytest.approx(2 * est - plo)


@pytest.mark.parametrize("method", ["percentile", "basic", "bca"])
def test_methods_close_to_scipy(binary, method):
    """With many resamples, each method agrees with scipy.stats.bootstrap."""
    y, p = binary
    y, p = y[:400], p[:400]
    _, lo, hi = _bootstrap_metric_cis(
        y,
        p,
        metrics=PROB,
        n_bootstraps=4000,
        random_state=1,
        ci_method=method,
        progress_bar=False,
    )["AUC ROC"]
    ref = bootstrap(
        (y, p),
        lambda a, b: roc_auc_score(a, b),
        paired=True,
        vectorized=False,
        n_resamples=4000,
        method="BCa" if method == "bca" else method,
        random_state=2,
    ).confidence_interval
    assert lo == pytest.approx(ref.low, abs=0.01)
    assert hi == pytest.approx(ref.high, abs=0.01)


def test_auc_interval_width_reasonable(binary):
    y, p = binary
    est, lo, hi = _bootstrap_metric_cis(
        y, p, metrics=PROB, n_bootstraps=1000, random_state=0, progress_bar=False
    )["AUC ROC"]
    assert est == pytest.approx(roc_auc_score(y, p))
    assert lo < est < hi and 0.03 < hi - lo < 0.12


def test_bca_for_threshold_metrics(binary):
    y, p = binary
    yp = (p > 0.25).astype(int)
    out = _bootstrap_metric_cis(
        y,
        p,
        y_pred=yp,
        n_bootstraps=300,
        ci_method="bca",
        random_state=2,
        progress_bar=False,
    )
    assert set(out) == set(BOOTSTRAP_METRICS)
    assert all(lo <= est <= hi for est, lo, hi in out.values())


def test_stratified_keeps_event_count(binary, monkeypatch):
    y, p = binary
    seen = []
    real = mu.roc_auc_score

    def spy(yt, yp):
        seen.append(int(np.sum(yt)))
        return real(yt, yp)

    monkeypatch.setattr(mu, "roc_auc_score", spy)
    _bootstrap_metric_cis(
        y,
        p,
        metrics=["AUC ROC"],
        n_bootstraps=50,
        random_state=0,
        stratified=True,
        progress_bar=False,
    )
    assert set(seen) == {int(y.sum())}


def test_rare_outcome_unstratified_skips_single_class():
    y = np.zeros(60, int)
    y[0] = 1
    p = np.linspace(0, 1, 60)
    _, lo, hi = _bootstrap_metric_cis(
        y, p, metrics=PROB, n_bootstraps=100, random_state=0, progress_bar=False
    )["AUC ROC"]
    assert np.isfinite(lo) and np.isfinite(hi)


def test_y_pred_required_for_threshold_metrics(binary):
    y, p = binary
    with pytest.raises(ValueError, match="y_pred"):
        _bootstrap_metric_cis(y, p, metrics=["Sensitivity/Recall"], progress_bar=False)


def test_unknown_metric_rejected(binary):
    y, p = binary
    with pytest.raises(ValueError, match="Unknown bootstrap metric"):
        _bootstrap_metric_cis(y, p, metrics=["Kappa"], progress_bar=False)
