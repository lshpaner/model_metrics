"""Tests for bootstrap confidence intervals in summarize_model_performance."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from model_metrics import summarize_model_performance
from model_metrics.metrics_utils import _bootstrap_metric_cis


@pytest.fixture(scope="module")
def binary():
    rng = np.random.default_rng(0)
    n = 1500
    p = rng.beta(1, 6, n)
    y = rng.binomial(1, p)
    return y, p


def _ci(s):
    lo, hi = map(float, s.strip("()").split(", "))
    return lo, hi


def test_ci_rows_sit_below_their_metric(binary):
    y, p = binary
    df = summarize_model_performance(
        y_prob=p,
        y=y,
        return_df=True,
        bootstrap_ci=True,
        n_bootstraps=200,
        random_state=1,
    )
    rows = df["Metrics"].tolist()
    for metric in ("Average Precision", "AUC ROC", "Brier Score"):
        assert rows[rows.index(metric) + 1] == f"{metric} 95% CI"


def test_intervals_contain_point_estimates(binary):
    y, p = binary
    df = summarize_model_performance(
        y_prob=p,
        y=y,
        return_df=True,
        bootstrap_ci=True,
        n_bootstraps=300,
        random_state=1,
    ).set_index("Metrics")["Model 1"]
    for metric in ("Average Precision", "AUC ROC", "Brier Score"):
        lo, hi = _ci(df[f"{metric} 95% CI"])
        assert lo <= df[metric] <= hi


def test_random_state_reproducible(binary):
    y, p = binary
    kw = dict(y_prob=p, y=y, return_df=True, bootstrap_ci=True, n_bootstraps=100)
    a = summarize_model_performance(random_state=7, **kw)
    b = summarize_model_performance(random_state=7, **kw)
    pd.testing.assert_frame_equal(a, b)


def test_ci_level_changes_label_and_width(binary):
    y, p = binary
    w = {}
    for level in (0.8, 0.99):
        df = summarize_model_performance(
            y_prob=p,
            y=y,
            return_df=True,
            bootstrap_ci=True,
            n_bootstraps=300,
            ci_level=level,
            random_state=3,
        ).set_index("Metrics")["Model 1"]
        lo, hi = _ci(df[f"AUC ROC {level * 100:g}% CI"])
        w[level] = hi - lo
    assert w[0.99] > w[0.8]


def test_auc_interval_close_to_analytic(binary):
    """Bootstrap AUC interval should be close to a DeLong-width interval."""
    y, p = binary
    out = _bootstrap_metric_cis(y, p, n_bootstraps=1000, random_state=0)
    lo, hi = _ci(out["AUC ROC 95% CI"])
    auc = roc_auc_score(y, p)
    assert lo < auc < hi
    assert 0.03 < hi - lo < 0.12


def test_default_output_unchanged(binary):
    y, p = binary
    df = summarize_model_performance(y_prob=p, y=y, return_df=True)
    assert not any("CI" in m for m in df["Metrics"])


def test_grouped_output_gets_intervals(binary):
    y, p = binary
    grp = pd.Series(np.where(np.arange(len(y)) % 2, "A", "B"))
    df = summarize_model_performance(
        y_prob=p,
        y=y,
        group_category=grp,
        return_df=True,
        bootstrap_ci=True,
        n_bootstraps=100,
        random_state=1,
    )
    row = df[df["Metrics"] == "AUC ROC 95% CI"]
    assert len(row) == 1 and row["A"].iloc[0].startswith("(")


def test_multiple_models(binary):
    y, p = binary
    df = summarize_model_performance(
        y_prob=[p, p**0.5],
        y=y,
        model_title=["a", "b"],
        return_df=True,
        bootstrap_ci=True,
        n_bootstraps=100,
        random_state=1,
    )
    ci = df.set_index("Metrics").loc["AUC ROC 95% CI"]
    # monotone transform: same AUC, and paired resamples give the same CI
    assert ci["a"] == ci["b"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"model_type": "regression", "y_pred": np.ones(4)}, "binary classification"),
        ({"n_bootstraps": 0}, "n_bootstraps"),
        ({"ci_level": 1}, "ci_level"),
    ],
)
def test_validation(kwargs, match):
    base = {
        "y_prob": np.array([0.1, 0.8, 0.6, 0.3]),
        "y": np.array([0, 1, 1, 0]),
        "bootstrap_ci": True,
        "return_df": True,
    }
    args = {**base, **kwargs}
    if "y_pred" in kwargs:
        args.pop("y_prob")
    with pytest.raises(ValueError, match=match):
        summarize_model_performance(**args)


def test_multiclass_rejected():
    p = np.tile([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]], (5, 1))
    y = np.tile([0, 1, 2], 5)
    with pytest.raises(ValueError, match="multiclass"):
        summarize_model_performance(y_prob=p, y=y, bootstrap_ci=True)


################################################################################
######################### Interval methods and strata ##########################
################################################################################

from model_metrics.metrics_utils import _auc_jackknife, _jackknife_replicates
from sklearn.metrics import brier_score_loss, average_precision_score


def test_auc_jackknife_matches_brute_force(binary):
    y, p = binary
    y, p = y[:300], p[:300]
    jk = _auc_jackknife(y, p)
    bf = [roc_auc_score(np.delete(y, i), np.delete(p, i)) for i in range(len(y))]
    np.testing.assert_allclose(jk, bf, atol=1e-12)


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


def test_ap_jackknife_uses_blocks_for_large_n(binary):
    y, p = binary
    reps = _jackknife_replicates("Average Precision", y, p, max_groups=100)
    assert len(reps) == 100


def test_basic_interval_is_reflected_percentile(binary):
    y, p = binary
    kw = dict(n_bootstraps=300, random_state=5, decimal_places=10)
    perc = _bootstrap_metric_cis(y, p, ci_method="percentile", **kw)
    basic = _bootstrap_metric_cis(y, p, ci_method="basic", **kw)
    auc = roc_auc_score(y, p)
    plo, phi = _ci(perc["AUC ROC 95% CI"])
    blo, bhi = _ci(basic["AUC ROC 95% CI"])
    assert blo == pytest.approx(2 * auc - phi, abs=1e-9)
    assert bhi == pytest.approx(2 * auc - plo, abs=1e-9)


@pytest.mark.parametrize("method", ["percentile", "basic", "bca"])
def test_methods_close_to_scipy(binary, method):
    """With many resamples, each method agrees with scipy.stats.bootstrap."""
    from scipy.stats import bootstrap

    y, p = binary
    y, p = y[:400], p[:400]
    ours = _bootstrap_metric_cis(
        y, p, n_bootstraps=4000, random_state=1, ci_method=method, decimal_places=6
    )
    ref = bootstrap(
        (y, p),
        lambda a, b: roc_auc_score(a, b),
        paired=True,
        vectorized=False,
        n_resamples=4000,
        method="BCa" if method == "bca" else method,
        random_state=2,
    ).confidence_interval
    lo, hi = _ci(ours["AUC ROC 95% CI"])
    assert lo == pytest.approx(ref.low, abs=0.01)
    assert hi == pytest.approx(ref.high, abs=0.01)


def test_stratified_keeps_event_count(binary, monkeypatch):
    y, p = binary
    seen = []
    import model_metrics.metrics_utils as mu

    real = mu.roc_auc_score

    def spy(yt, yp):
        seen.append(int(np.sum(yt)))
        return real(yt, yp)

    monkeypatch.setattr(mu, "roc_auc_score", spy)
    _bootstrap_metric_cis(y, p, n_bootstraps=50, random_state=0, stratified=True)
    # first call is the full-sample estimate; every resample keeps the count
    assert set(seen) == {int(y.sum())}


def test_summarize_passes_method_and_strata(binary):
    y, p = binary
    kw = dict(y_prob=p, y=y, return_df=True, bootstrap_ci=True, n_bootstraps=200)
    a = summarize_model_performance(
        random_state=3, ci_method="bca", stratified=True, **kw
    )
    b = summarize_model_performance(random_state=3, **kw)
    ca = a.set_index("Metrics").loc["AUC ROC 95% CI", "Model 1"]
    cb = b.set_index("Metrics").loc["AUC ROC 95% CI", "Model 1"]
    assert ca != cb


def test_rare_outcome_unstratified_skips_single_class():
    y = np.zeros(60, int)
    y[0] = 1
    p = np.linspace(0, 1, 60)
    out = _bootstrap_metric_cis(y, p, n_bootstraps=100, random_state=0)
    assert out["AUC ROC 95% CI"].startswith("(")


def test_unknown_method():
    with pytest.raises(ValueError, match="ci_method"):
        _bootstrap_metric_cis([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.7], ci_method="t")
