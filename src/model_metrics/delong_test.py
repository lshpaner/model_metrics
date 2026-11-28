import numpy as np
from scipy import stats
from scipy.stats import norm

from sklearn.metrics import roc_auc_score


def _compute_midrank(x):
    """Midranks with proper handling of ties (average rank within a tie group)."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted_transposed, m):
    """
    Fast DeLong (Sun & Xu, 2014).

    Parameters
    ----------
    preds_sorted_transposed : ndarray, shape (k_models, n)
        Scores for each model, columns ordered positives-first.
    m : int
        Number of positive samples (the first m columns).

    Returns
    -------
    aucs : ndarray, shape (k_models,)
    delong_cov : ndarray, shape (k_models, k_models)
        Covariance matrix of the AUC estimates (includes the between-model
        covariance that a single-AUC standard error ignores).
    """
    n = preds_sorted_transposed.shape[1] - m
    k = preds_sorted_transposed.shape[0]
    positive = preds_sorted_transposed[:, :m]
    negative = preds_sorted_transposed[:, m:]

    tx = np.empty([k, m])
    ty = np.empty([k, n])
    tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = _compute_midrank(positive[r, :])
        ty[r, :] = _compute_midrank(negative[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, np.atleast_2d(delong_cov)


def _validate_binary(y_true):
    """Cast labels to int and check they are binary with both classes present."""
    y_true = np.asarray(y_true).astype(int)
    if set(np.unique(y_true)) - {0, 1}:
        raise ValueError("y_true must be binary (0/1).")
    m = int(y_true.sum())
    if m == 0 or m == len(y_true):
        raise ValueError("y_true must contain both classes.")
    return y_true, m


def _z_test(diff, se, alpha):
    """Two-sided z-test and Wald CI for a difference with standard error ``se``."""
    if se > 0:
        z = diff / se
        p = float(2 * stats.norm.sf(abs(z)))
    else:
        # Zero variance: both AUCs are identical (or degenerate), no evidence
        # of a difference.
        z, p = 0.0, 1.0
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci = (diff - z_crit * se, diff + z_crit * se)
    return float(z), p, (float(ci[0]), float(ci[1]))


def delong_roc_test(
    y_true,
    y_scores_1,
    y_scores_2,
    model_names=None,
    verbose=True,
    return_values=False,
    return_dict=False,
    alpha=0.05,
    decimal_places=4,
):
    """
    DeLong test for the difference between two correlated ROC AUCs.

    Implements DeLong, DeLong & Clarke-Pearson (1988) using the fast midrank
    algorithm of Sun & Xu (2014). It uses empirical placement values (no
    distributional assumption) and the full covariance between the two AUCs,
    so it is the correct test when both models are scored on the same samples.
    Results match pROC's ``roc.test(method="delong", paired=TRUE)``.

    Scores are assumed to be oriented so that a higher score means the
    positive class (label 1). The function never flips a model whose AUC is
    below 0.5. To reproduce these results in pROC, build each curve with
    ``roc(..., levels=c(0, 1), direction="<")``; pROC's default
    ``direction="auto"`` silently flips such models and will disagree.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0/1).
    y_scores_1, y_scores_2 : array-like
        Predicted probabilities or decision scores from the two models,
        aligned to ``y_true``. Higher means more likely positive.
    model_names : tuple of str, optional
        Names for the printed summary. Defaults to ("Model 1", "Model 2").
    verbose : bool, default=True
        Print a formatted summary.
    return_values : bool, default=False
        If True, return ``(auc1, auc2, p_value)``.
    return_dict : bool, default=False
        If True, return a dict with ``auc1``, ``auc2``, ``auc_diff``
        (auc1 - auc2), ``se_diff``, ``z``, ``p_value``, ``ci_lower``,
        ``ci_upper`` and ``alpha``. Takes precedence over ``return_values``.
    alpha : float, default=0.05
        Significance level for the two-sided CI on ``auc1 - auc2``.
    decimal_places : int, default=4
        Rounding for the printed summary.

    Returns
    -------
    tuple of float or dict, optional
        ``(auc1, auc2, p_value)`` when ``return_values=True``; the full dict
        when ``return_dict=True``.

    References
    ----------
    DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or
    more correlated receiver operating characteristic curves: a nonparametric
    approach. Biometrics. 1988;44(3):837-845.

    Sun X, Xu W. Fast implementation of DeLong's algorithm for comparing the
    areas under correlated receiver operating characteristic curves. IEEE
    Signal Processing Letters. 2014;21(11):1389-1393.
    """
    y_true, m = _validate_binary(y_true)

    order = (-y_true).argsort(kind="mergesort")  # positives first, stable
    preds = np.vstack((np.asarray(y_scores_1)[order], np.asarray(y_scores_2)[order]))
    aucs, cov = _fast_delong(preds, m)

    L = np.array([[1.0, -1.0]])
    var = max(float((L @ cov @ L.T).item()), 0.0)
    auc1, auc2 = float(aucs[0]), float(aucs[1])
    diff = auc1 - auc2
    se = float(np.sqrt(var))
    z, p, (ci_lo, ci_hi) = _z_test(diff, se, alpha)

    if model_names is None:
        model_names = ("Model 1", "Model 2")

    if verbose:
        ci_pct = int(round((1 - alpha) * 100))
        print(
            f"\nDeLong Test for Two Correlated ROC AUCs:\n"
            f"  {model_names[0]} AUC = {auc1:.{decimal_places}f}\n"
            f"  {model_names[1]} AUC = {auc2:.{decimal_places}f}\n"
            f"  difference   = {diff:+.{decimal_places}f}"
            f" ({ci_pct}% CI {ci_lo:+.{decimal_places}f} to"
            f" {ci_hi:+.{decimal_places}f})\n"
            f"  z            = {z:.{decimal_places}f}\n"
            f"  p-value      = {p:.{decimal_places}f}\n"
        )

    if return_dict:
        return {
            "auc1": auc1,
            "auc2": auc2,
            "auc_diff": diff,
            "se_diff": se,
            "z": z,
            "p_value": p,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "alpha": alpha,
        }
    if return_values:
        return auc1, auc2, p


def _hanley_mcneil_se(auc, n_pos, n_neg):
    """Hanley & McNeil (1982) standard error of a single AUC."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (
        auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)
    ) / (n_pos * n_neg)
    return float(np.sqrt(max(var, 0.0)))


def hanley_mcneil_auc_test(
    y_true,
    y_scores_1,
    y_scores_2,
    model_names=None,
    verbose=True,
    return_values=False,
    return_dict=False,
    r=0.0,
    alpha=0.05,
    decimal_places=4,
):
    """
    Hanley & McNeil z-test for the difference between two AUCs.

    Each AUC gets its own Hanley & McNeil (1982) exponential-approximation
    standard error, and the two are combined as in Hanley & McNeil (1983)::

        SE(diff) = sqrt(SE1**2 + SE2**2 - 2 * r * SE1 * SE2)

    where ``r`` is the correlation between the two AUC estimates. With the
    default ``r=0`` the test treats the AUCs as independent, which is exact
    for models scored on separate samples. When both models are scored on the
    same samples their AUCs are usually positively correlated, so ``r=0``
    overstates the SE and the test is conservative. For paired data, prefer
    ``delong_roc_test``, which estimates the covariance directly. If you have
    ``r`` from Hanley & McNeil (1983, Table 1), pass it here.

    Parameters
    ----------
    y_true : array-like
        True binary class labels (0/1).
    y_scores_1 : array-like
        Predicted probabilities or decision scores from the first model.
    y_scores_2 : array-like
        Predicted probabilities or decision scores from the second model.
    model_names : list or tuple of str, optional
        Optional names for the models, used for printed output.
        Defaults to ("Model 1", "Model 2") if not provided.
    verbose : bool, default=True
        If True, prints a formatted summary of the comparison.
    return_values : bool, default=False
        If True, returns ``(auc1, auc2, p_value)``.
    return_dict : bool, default=False
        If True, returns a dict with ``auc1``, ``auc2``, ``se1``, ``se2``,
        ``r``, ``auc_diff``, ``se_diff``, ``z``, ``p_value``, ``ci_lower``,
        ``ci_upper`` and ``alpha``. Takes precedence over ``return_values``.
    r : float, default=0.0
        Correlation between the two AUC estimates, in [-1, 1].
    alpha : float, default=0.05
        Significance level for the two-sided CI on ``auc1 - auc2``.
    decimal_places : int, default=4
        Rounding for the printed summary.

    Returns
    -------
    tuple of float or dict, optional
        ``(auc1, auc2, p_value)`` when ``return_values=True``; the full dict
        when ``return_dict=True``.

    References
    ----------
    Hanley JA, McNeil BJ. The meaning and use of the area under a receiver
    operating characteristic (ROC) curve. Radiology. 1982;143(1):29-36.

    Hanley JA, McNeil BJ. A method of comparing the areas under receiver
    operating characteristic curves derived from the same cases. Radiology.
    1983;148(3):839-843.
    """
    if not -1.0 <= r <= 1.0:
        raise ValueError("r must be between -1 and 1.")
    y_true, n_pos = _validate_binary(y_true)
    n_neg = len(y_true) - n_pos

    auc1 = float(roc_auc_score(y_true, y_scores_1))
    auc2 = float(roc_auc_score(y_true, y_scores_2))
    se1 = _hanley_mcneil_se(auc1, n_pos, n_neg)
    se2 = _hanley_mcneil_se(auc2, n_pos, n_neg)
    var = se1**2 + se2**2 - 2 * r * se1 * se2
    se = float(np.sqrt(max(var, 0.0)))
    diff = auc1 - auc2
    z, p, (ci_lo, ci_hi) = _z_test(diff, se, alpha)

    if model_names is None:
        model_names = ("Model 1", "Model 2")

    if verbose:
        ci_pct = int(round((1 - alpha) * 100))
        print(
            f"\nHanley & McNeil AUC Comparison (r = {r:.{decimal_places}f}):\n"
            f"  {model_names[0]} AUC = {auc1:.{decimal_places}f}"
            f" (SE {se1:.{decimal_places}f})\n"
            f"  {model_names[1]} AUC = {auc2:.{decimal_places}f}"
            f" (SE {se2:.{decimal_places}f})\n"
            f"  difference   = {diff:+.{decimal_places}f}"
            f" ({ci_pct}% CI {ci_lo:+.{decimal_places}f} to"
            f" {ci_hi:+.{decimal_places}f})\n"
            f"  z            = {z:.{decimal_places}f}\n"
            f"  p-value      = {p:.{decimal_places}f}\n"
        )

    if return_dict:
        return {
            "auc1": auc1,
            "auc2": auc2,
            "se1": se1,
            "se2": se2,
            "r": r,
            "auc_diff": diff,
            "se_diff": se,
            "z": z,
            "p_value": p,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "alpha": alpha,
        }
    if return_values:
        return auc1, auc2, p
