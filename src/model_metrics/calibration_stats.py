import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from .metrics_utils import (
    _binary_model_inputs,
    _calibration_bins,
    _calibration_ci,
)

################################################################################
############################ Calibration Statistics ############################
################################################################################


def _logit(p, eps=1e-8):
    """Log-odds of `p`, with `p` clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _format_ci(lo, hi, decimal_places):
    return f"({lo:.{decimal_places}f}, {hi:.{decimal_places}f})"


def _slope_citl(y_true, y_prob, ci_level=0.95):
    """
    Calibration slope and calibration-in-the-large, each with Wald CI bounds.

    Slope: coefficient of a logistic regression of the outcome on the model's
    log-odds. CITL: intercept of a logistic regression with the log-odds as a
    fixed offset.

    Returns:
    - ((slope, (lo, hi)), (citl, (lo, hi)))
    """
    y = np.asarray(y_true, dtype=float)
    lp = _logit(y_prob)
    alpha = 1 - ci_level
    binom = sm.families.Binomial()

    slope_fit = sm.GLM(y, sm.add_constant(lp, has_constant="add"), family=binom).fit()
    slope = float(slope_fit.params[1])
    slope_ci = tuple(float(v) for v in slope_fit.conf_int(alpha)[1])

    citl_fit = sm.GLM(y, np.ones((len(y), 1)), family=binom, offset=lp).fit()
    citl = float(citl_fit.params[0])
    citl_ci = tuple(float(v) for v in citl_fit.conf_int(alpha)[0])
    return (slope, slope_ci), (citl, citl_ci)


def _calibration_stats(y_true, y_prob, ci_level=0.95, smoother_frac=2 / 3):
    """
    Calibration statistics for one set of binary predictions.

    Returns a dict of floats: n, events, observed and mean predicted rates,
    O/E ratio, calibration-in-the-large and calibration slope (each with
    Wald CI bounds), ICI, E50, E90, Emax, and Spiegelhalter's z and p-value.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y)

    (slope, (slope_lo, slope_hi)), (citl, (citl_lo, citl_hi)) = _slope_citl(
        y, p, ci_level
    )

    # smoothed calibration curve (Austin & Steyerberg 2019). it=0: no
    # robustness reweighting, which is meant for continuous outcomes
    smoothed = lowess(y, p, frac=smoother_frac, it=0, return_sorted=False)
    abs_diff = np.abs(np.clip(smoothed, 0.0, 1.0) - p)

    # Spiegelhalter's z-test
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    z = float(num / den) if den > 0 else np.nan
    z_p = float(2 * stats.norm.sf(abs(z))) if den > 0 else np.nan

    events = float(y.sum())
    expected = float(p.sum())
    return {
        "n": n,
        "events": int(events),
        "observed_rate": events / n,
        "mean_predicted": expected / n,
        "oe_ratio": events / expected if expected > 0 else np.nan,
        "citl": citl,
        "citl_ci": (citl_lo, citl_hi),
        "slope": slope,
        "slope_ci": (slope_lo, slope_hi),
        "ici": float(np.mean(abs_diff)),
        "e50": float(np.median(abs_diff)),
        "e90": float(np.quantile(abs_diff, 0.9)),
        "emax": float(np.max(abs_diff)),
        "spiegelhalter_z": z,
        "spiegelhalter_p": z_p,
    }


def calibration_metrics(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    ci_level=0.95,
    smoother_frac=2 / 3,
    decimal_places=3,
    return_df=False,
):
    """
    Summarize calibration for one or more binary classifiers in one table.

    For each model, reports:

    - N, events, observed event rate, mean predicted risk, and the O/E ratio
      (observed over expected events).
    - Calibration-in-the-large (CITL): the intercept of a logistic regression
      of the outcome with the model's log-odds as an offset. 0 is ideal;
      negative means risks are too high on average, positive too low.
    - Calibration slope: the coefficient from a logistic regression of the
      outcome on the model's log-odds. 1 is ideal; below 1 means predictions
      are too extreme (typical of overfitting), above 1 too modest.
    - ICI, E50, E90, and Emax (Austin & Steyerberg 2019): the mean, median,
      90th percentile, and maximum absolute difference between a smoothed
      observed-risk curve and the predicted risk.
    - Spiegelhalter's z-test, which tests whether predictions are calibrated
      overall. A small p-value is evidence of miscalibration.

    Parameters
    ----------
    model : estimator or list of estimators, optional
        Trained binary classifier(s). Ignored if `y_prob` is given.
    X : array-like, optional
        Feature matrix used with `model`.
    y_prob : array-like or list of array-like, optional
        Predicted probabilities of the positive class, one array per model.
    y : array-like, or list of array-like
        True binary labels (0/1). Pass one array per model when models are
        scored on different cohorts.
    model_title : str or list of str, optional
        Model names. Defaults to "Model 1", "Model 2", and so on.
    ci_level : float, default=0.95
        Confidence level for the CITL and slope intervals.
    smoother_frac : float, default=2/3
        Fraction of the data used for each local fit of the LOWESS smoother
        behind ICI, E50, E90, and Emax. The default matches R's ``lowess``
        and ``rms::val.prob``, whose Eavg, E90, and Emax correspond to ICI,
        E90, and Emax here. Austin & Steyerberg used ``loess``, a
        local-quadratic smoother, so their values can differ slightly.
    decimal_places : int, default=3
        Rounding for the table.
    return_df : bool, default=False
        If True, return the table; otherwise print it.

    Returns
    -------
    pandas.DataFrame or None
        Metrics as rows and models as columns, with a leading "Metrics"
        column, when `return_df=True`.

    Raises
    ------
    ValueError
        If inputs are missing, labels are not binary 0/1, a model is
        multiclass, or `ci_level` is not between 0 and 1.

    References
    ----------
    Austin PC, Steyerberg EW. The Integrated Calibration Index (ICI) and
    related metrics for quantifying the calibration of logistic regression
    models. Statistics in Medicine. 2019;38(21):4051-4065.

    Spiegelhalter DJ. Probabilistic prediction in patient management and
    clinical trials. Statistics in Medicine. 1986;5(5):421-433.

    Van Calster B, McLernon DJ, van Smeden M, et al. Calibration: the Achilles
    heel of predictive analytics. BMC Medicine. 2019;17:230.
    """
    if not 0 < ci_level < 1:
        raise ValueError(f"`ci_level` must be between 0 and 1, got {ci_level!r}.")

    pct = f"{ci_level * 100:g}%"
    d = decimal_places
    columns = {}
    for name, y_true, p in _binary_model_inputs(model, X, y_prob, y, model_title):
        s = _calibration_stats(y_true, p, ci_level, smoother_frac)
        columns[name] = {
            "N": s["n"],
            "Events": s["events"],
            "Observed Rate": round(s["observed_rate"], d),
            "Mean Predicted": round(s["mean_predicted"], d),
            "O/E Ratio": round(s["oe_ratio"], d),
            "CITL": round(s["citl"], d),
            f"CITL {pct} CI": _format_ci(*s["citl_ci"], d),
            "Calibration Slope": round(s["slope"], d),
            f"Slope {pct} CI": _format_ci(*s["slope_ci"], d),
            "ICI": round(s["ici"], d),
            "E50": round(s["e50"], d),
            "E90": round(s["e90"], d),
            "Emax": round(s["emax"], d),
            "Spiegelhalter Z": round(s["spiegelhalter_z"], d),
            "Spiegelhalter p": round(s["spiegelhalter_p"], d),
        }

    df = pd.DataFrame(columns).astype(object).rename_axis("Metrics").reset_index()
    if return_df:
        return df
    print("Calibration Metrics:")
    print(df.to_string(index=False))


################################################################################
############################### Risk Group Table ###############################
################################################################################


def risk_decile_table(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    n_groups=10,
    ci_level=0.95,
    decimal_places=3,
    return_df=False,
):
    """
    Observed and expected events by predicted-risk group (deciles by default).

    Patients are ranked by predicted risk and split into `n_groups` groups of
    roughly equal size, using the same quantile bins as
    ``show_calibration_curve(..., strategy="quantile")``. Each row reports the
    group's size, events, predicted-risk range, mean predicted risk, observed
    event rate with a Wilson confidence interval, expected events, and the
    O/E ratio.

    Parameters
    ----------
    model : estimator or list of estimators, optional
        Trained binary classifier(s). Ignored if `y_prob` is given.
    X : array-like, optional
        Feature matrix used with `model`.
    y_prob : array-like or list of array-like, optional
        Predicted probabilities of the positive class, one array per model.
    y : array-like, or list of array-like
        True binary labels (0/1), shared or one array per model.
    model_title : str or list of str, optional
        Model names. Defaults to "Model 1", "Model 2", and so on.
    n_groups : int, default=10
        Number of risk groups. Tied predictions can produce fewer non-empty
        groups; only non-empty groups are reported.
    ci_level : float, default=0.95
        Confidence level for the observed-rate interval.
    decimal_places : int, default=3
        Rounding for the table.
    return_df : bool, default=False
        If True, return the table; otherwise print it.

    Returns
    -------
    pandas.DataFrame or None
        One row per model and risk group when `return_df=True`. Group 1 holds
        the lowest predicted risks.

    Raises
    ------
    ValueError
        If inputs are missing, labels are not binary 0/1, a model is
        multiclass, `n_groups` is below 2, or `ci_level` is not between 0
        and 1.
    """
    if not isinstance(n_groups, (int, np.integer)) or n_groups < 2:
        raise ValueError(
            f"`n_groups` must be an integer of at least 2, got {n_groups!r}."
        )

    pct = f"{ci_level * 100:g}%"
    d = decimal_places
    rows = []
    for name, y_true, p in _binary_model_inputs(model, X, y_prob, y, model_title):
        cal = _calibration_bins(y_true, p, n_groups, "quantile")
        lo, hi = _calibration_ci(cal["events"], cal["n"], "wilson", ci_level)
        expected = cal["mean_pred"] * cal["n"]
        for i in range(len(cal["n"])):
            rows.append(
                {
                    "Model": name,
                    "Risk Group": i + 1,
                    "N": int(cal["n"][i]),
                    "Events": int(cal["events"][i]),
                    "Min Risk": round(cal["min_pred"][i], d),
                    "Max Risk": round(cal["max_pred"][i], d),
                    "Mean Predicted": round(cal["mean_pred"][i], d),
                    "Observed Rate": round(cal["frac_pos"][i], d),
                    f"Observed {pct} CI": _format_ci(lo[i], hi[i], d),
                    "Expected Events": round(expected[i], d),
                    "O/E": (
                        round(cal["events"][i] / expected[i], d)
                        if expected[i] > 0
                        else np.nan
                    ),
                }
            )

    df = pd.DataFrame(rows)
    if return_df:
        return df
    print("Risk Group Table:")
    print(df.to_string(index=False))
