import numpy as np
import pandas as pd
from scipy import stats

from .metrics_utils import _binary_model_inputs

################################################################################
###################### Reclassification Table (NRI / IDI) ######################
################################################################################


def _risk_category_labels(cutoffs):
    """Readable labels for the categories defined by `cutoffs`."""

    def fmt(c):
        return f"{c * 100:g}%" if all(0 < x < 1 for x in cutoffs) else f"{c:g}"

    labels = [f"<{fmt(cutoffs[0])}"]
    labels += [f"{fmt(a)} to <{fmt(b)}" for a, b in zip(cutoffs[:-1], cutoffs[1:])]
    labels.append(f">={fmt(cutoffs[-1])}")
    return labels


def _nri_component(up, down, n):
    """Proportion moving in the right direction minus the wrong one, with SE."""
    p_up, p_down = up / n, down / n
    return p_up - p_down, np.sqrt((p_up + p_down) / n)


def reclassification_table(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    risk_cutoffs=None,
    ci_level=0.95,
    decimal_places=3,
    return_df=False,
):
    """
    Compare how a new model reclassifies patients relative to a reference
    model, with the net reclassification improvement (NRI) and integrated
    discrimination improvement (IDI).

    Patients are placed in risk categories (set by `risk_cutoffs`) under each
    model. Among patients with the event, moving up a category is the right
    direction; among patients without it, moving down is. The reports are:

    - Reclassification tables: reference categories (rows) against new
      categories (columns), separately for events and non-events.
    - Categorical NRI: (proportion of events moving up minus moving down)
      plus (proportion of non-events moving down minus moving up). Reported
      overall and for each component.
    - Continuous NRI: the same, counting any increase or decrease in
      predicted risk as a move, so no cutoffs are involved.
    - IDI: the gain in mean predicted risk among events minus the gain among
      non-events. It measures improved separation without cutoffs.

    Standard errors follow Pencina et al. (2008), as in R's ``PredictABEL``.

    Parameters
    ----------
    model : list of two estimators, optional
        [reference, new] trained binary classifiers. Ignored if `y_prob` is
        given.
    X : array-like, optional
        Feature matrix used with `model`.
    y_prob : list of two array-like, optional
        [reference, new] predicted probabilities of the positive class.
    y : array-like
        True binary labels (0/1), shared by both models.
    model_title : list of two str, optional
        Names for [reference, new]. Defaults to "Model 1" and "Model 2".
    risk_cutoffs : list of float
        Increasing cutoffs that define the risk categories, for example
        ``[0.05, 0.10, 0.20]`` for <5%, 5% to <10%, 10% to <20%, and >=20%.
        A patient whose risk equals a cutoff falls in the higher category.
    ci_level : float, default=0.95
        Confidence level for the intervals.
    decimal_places : int, default=3
        Rounding for the summary table.
    return_df : bool, default=False
        If True, return the tables; otherwise print them.

    Returns
    -------
    dict of pandas.DataFrame or None
        When `return_df=True`: "summary" (one row per statistic with
        estimate, CI, z, and p-value), "events" and "non_events" (the
        reclassification tables with totals).

    Raises
    ------
    ValueError
        If not exactly two models are given, inputs are missing, labels are
        not binary 0/1 with both classes present, the models are scored on
        different outcomes, `risk_cutoffs` is missing, not increasing, or
        outside (0, 1), or `ci_level` is not between 0 and 1.

    References
    ----------
    Pencina MJ, D'Agostino RB Sr, D'Agostino RB Jr, Vasan RS. Evaluating the
    added predictive ability of a new marker: from area under the ROC curve
    to reclassification and beyond. Statistics in Medicine.
    2008;27(2):157-172.

    Pencina MJ, D'Agostino RB Sr, Steyerberg EW. Extensions of net
    reclassification improvement calculations to measure usefulness of new
    biomarkers. Statistics in Medicine. 2011;30(1):11-21.
    """
    if risk_cutoffs is None:
        raise ValueError("`risk_cutoffs` is required, for example [0.05, 0.10, 0.20].")
    cutoffs = [float(c) for c in np.atleast_1d(risk_cutoffs)]
    if np.any(np.diff(cutoffs) <= 0):
        raise ValueError("`risk_cutoffs` must be strictly increasing.")
    if min(cutoffs) <= 0 or max(cutoffs) >= 1:
        raise ValueError("`risk_cutoffs` must lie strictly between 0 and 1.")
    if not 0 < ci_level < 1:
        raise ValueError(f"`ci_level` must be between 0 and 1, got {ci_level!r}.")

    inputs = _binary_model_inputs(model, X, y_prob, y, model_title)
    if len(inputs) != 2:
        raise ValueError(
            f"Reclassification compares exactly two models [reference, new]; "
            f"got {len(inputs)}."
        )
    (ref_name, y_ref, p_ref), (new_name, y_new, p_new) = inputs
    if len(y_ref) != len(y_new) or not np.array_equal(y_ref, y_new):
        raise ValueError("Both models must be scored on the same outcome vector.")
    y_true = y_ref
    event = y_true == 1
    n_e, n_ne = int(event.sum()), int((~event).sum())
    if n_e == 0 or n_ne == 0:
        raise ValueError("`y` must contain both events and non-events.")

    # risk categories (a risk equal to a cutoff falls in the higher category)
    labels = _risk_category_labels(cutoffs)
    cat_ref = np.digitize(p_ref, cutoffs)
    cat_new = np.digitize(p_new, cutoffs)

    def crosstab(mask):
        tab = pd.crosstab(
            pd.Categorical(np.asarray(labels)[cat_ref[mask]], categories=labels),
            pd.Categorical(np.asarray(labels)[cat_new[mask]], categories=labels),
            rownames=[ref_name],
            colnames=[new_name],
            margins=True,
            margins_name="Total",
            dropna=False,
        )
        return tab

    # categorical NRI
    up, down = cat_new > cat_ref, cat_new < cat_ref
    nri_e, se_e = _nri_component(up[event].sum(), down[event].sum(), n_e)
    nri_ne, se_ne = _nri_component(down[~event].sum(), up[~event].sum(), n_ne)

    # continuous (category-free) NRI
    c_up, c_down = p_new > p_ref, p_new < p_ref
    cnri_e, cse_e = _nri_component(c_up[event].sum(), c_down[event].sum(), n_e)
    cnri_ne, cse_ne = _nri_component(c_down[~event].sum(), c_up[~event].sum(), n_ne)

    # IDI
    diff = p_new - p_ref
    idi = diff[event].mean() - diff[~event].mean()
    idi_se = np.sqrt(
        np.var(diff[event], ddof=1) / n_e + np.var(diff[~event], ddof=1) / n_ne
    )

    z_crit = stats.norm.ppf(1 - (1 - ci_level) / 2)
    pct = f"{ci_level * 100:g}%"
    d = decimal_places

    def row(label, est, se):
        z = est / se if se > 0 else np.nan
        p = float(2 * stats.norm.sf(abs(z))) if se > 0 else np.nan
        return {
            "Metric": label,
            "Estimate": round(float(est), d),
            f"{pct} CI": f"({est - z_crit * se:.{d}f}, {est + z_crit * se:.{d}f})",
            "z": round(float(z), d) if se > 0 else np.nan,
            "p-value": round(p, d) if se > 0 else np.nan,
        }

    summary = pd.DataFrame(
        [
            row("NRI (events)", nri_e, se_e),
            row("NRI (non-events)", nri_ne, se_ne),
            row("NRI (categorical)", nri_e + nri_ne, np.hypot(se_e, se_ne)),
            row("Continuous NRI", cnri_e + cnri_ne, np.hypot(cse_e, cse_ne)),
            row("IDI", idi, idi_se),
        ]
    )
    tables = {
        "summary": summary,
        "events": crosstab(event),
        "non_events": crosstab(~event),
    }
    if return_df:
        return tables

    print(f"Reclassification: {new_name} vs. {ref_name} (reference)\n")
    print(f"Events (n = {n_e:,}):")
    print(tables["events"].to_string())
    print(f"\nNon-events (n = {n_ne:,}):")
    print(tables["non_events"].to_string())
    print("\nSummary:")
    print(summary.to_string(index=False))
