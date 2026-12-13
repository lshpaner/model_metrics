import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from .calibration_stats import _slope_citl
from .delong_test import _fast_delong
from .metrics_utils import _binary_model_inputs
from .plot_utils import (
    save_plot_images,
    apply_axis_limits,
    apply_plot_title,
    apply_legend,
    apply_gridlines,
    normalize_curve_styles,
)

################################################################################
############################# Subgroup Forest Plot #############################
################################################################################

_FOREST_METRICS = {"auc": "AUC ROC", "calibration_slope": "Calibration Slope"}


def _auc_with_ci(y_true, y_prob, ci_level):
    """ROC AUC with a DeLong (1988) Wald interval, clipped to [0, 1]."""
    y_true = np.asarray(y_true).astype(int)
    m = int(y_true.sum())
    order = (-y_true).argsort(kind="mergesort")  # positives first
    aucs, cov = _fast_delong(np.asarray(y_prob, dtype=float)[order][None, :], m)
    auc = float(aucs[0])
    if m < 2 or len(y_true) - m < 2:
        return auc, (np.nan, np.nan)  # variance needs two of each class
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    z = stats.norm.ppf(1 - (1 - ci_level) / 2)
    return auc, (max(auc - z * se, 0.0), min(auc + z * se, 1.0))


def _forest_metric(y_true, y_prob, metric, ci_level):
    if metric == "auc":
        return _auc_with_ci(y_true, y_prob, ci_level)
    (slope, ci), _ = _slope_citl(y_true, y_prob, ci_level)
    return slope, ci


def show_subgroup_forest(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    group_category=None,
    metric="auc",
    ci_level=0.95,
    show_overall=True,
    show_counts=True,
    decimal_places=2,
    xlabel=None,
    title=None,
    xlim=None,
    marker_kwgs=None,
    reference_line_kwgs=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    text_wrap=None,
    gridlines=True,
    legend_loc="best",
    ax=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
):
    """
    Forest plot of AUC or calibration slope, with confidence intervals, for
    each subgroup.

    Each row is a subgroup (plus "Overall" at the top). The point is the
    estimate and the horizontal bar is its confidence interval. With several
    models, their estimates are drawn side by side within each row.

    - ``metric="auc"``: ROC AUC with a DeLong standard error. The dashed
      reference line is the first model's overall AUC.
    - ``metric="calibration_slope"``: the calibration slope (see
      ``calibration_metrics``) with a Wald interval. The dashed reference
      line is the ideal slope of 1.

    Parameters
    ----------
    model : estimator or list of estimators, optional
        Trained binary classifier(s). Ignored if `y_prob` is given.
    X : array-like, optional
        Feature matrix used with `model`, or holding the `group_category`
        column.
    y_prob : array-like or list of array-like, optional
        Predicted probabilities of the positive class, one array per model.
    y : array-like
        True binary labels (0/1), shared by all models.
    model_title : str or list of str, optional
        Model names. Defaults to "Model 1", "Model 2", and so on.
    group_category : str or array-like
        Subgroup for each row: a column name in `X`, or an array aligned with
        `y`.
    metric : {"auc", "calibration_slope"}, default="auc"
        Statistic to plot.
    ci_level : float, default=0.95
        Confidence level for the intervals.
    show_overall : bool, default=True
        Add an "Overall" row computed on all rows.
    show_counts : bool, default=True
        For a single model, print each row's n, events, and estimate with its
        interval at the right of the plot.
    decimal_places : int, default=2
        Rounding for the printed estimates.
    xlabel, title : str, optional
        Axis label and title. Pass ``title=""`` to suppress the title.
    xlim : tuple, optional
        X-axis limits.
    marker_kwgs : dict or list of dict, optional
        Point and error-bar styling per model, keyed by model title or given
        as a list (passed to ``Axes.errorbar``).
    reference_line_kwgs : dict, optional
        Styling for the dashed reference line.
    figsize : tuple, optional
        Figure size; defaults to a height that fits the number of rows.
    label_fontsize, tick_fontsize : int
        Font sizes for labels/title and ticks/legend.
    text_wrap : int, optional
        Wrap the title after this many characters.
    gridlines : bool, default=True
        Show vertical gridlines.
    legend_loc : str, default="best"
        Legend location (shown for several models).
    ax : matplotlib.axes.Axes, optional
        Draw into these axes (for example inside ``combine_plots``). The plot
        is then not shown or saved.
    save_plot : bool, default=False
        Save the figure (only when the function creates it).
    image_path_png, image_path_svg : str, optional
        Directories for saved images.
    image_filename : str, optional
        File name for saved images. Defaults to "subgroup_forest_<metric>".
    return_df : bool, default=False
        If True, also return the estimates: one row per model and subgroup.

    Returns
    -------
    pandas.DataFrame or None
        Model, Group, N, Events, Estimate, CI Lower, and CI Upper, when
        `return_df=True`.

    Raises
    ------
    ValueError
        If `group_category` is missing or misaligned with `y`, `metric` is
        unknown, inputs are missing, labels are not binary 0/1, or models
        are scored on different outcomes.

    Notes
    -----
    Subgroups that lack events or non-events are skipped with a warning.
    Intervals need at least two events and two non-events; smaller groups
    are plotted without a bar.
    """
    if metric not in _FOREST_METRICS:
        raise ValueError(
            f"`metric` must be one of {tuple(_FOREST_METRICS)}, got {metric!r}."
        )
    if group_category is None:
        raise ValueError("`group_category` is required.")
    if not 0 < ci_level < 1:
        raise ValueError(f"`ci_level` must be between 0 and 1, got {ci_level!r}.")

    inputs = _binary_model_inputs(model, X, y_prob, y, model_title)
    y_ref = inputs[0][1]
    for name, y_true, _ in inputs[1:]:
        if len(y_true) != len(y_ref) or not np.array_equal(y_true, y_ref):
            raise ValueError(
                "Subgroup forest plots compare models on one cohort; "
                f"'{name}' was scored on a different outcome vector."
            )
    groups = (
        X[group_category]
        if isinstance(group_category, str) and isinstance(X, pd.DataFrame)
        else group_category
    )
    groups = pd.Series(np.asarray(groups)).astype(str)
    if len(groups) != len(y_ref):
        raise ValueError(
            f"`group_category` has {len(groups)} rows but `y` has {len(y_ref)}."
        )

    levels = sorted(groups.unique())
    row_labels = (["Overall"] if show_overall else []) + levels

    records = []
    for name, y_true, p in inputs:
        for label in row_labels:
            mask = (
                np.ones(len(y_true), bool)
                if label == "Overall"
                else (groups.to_numpy() == label)
            )
            yt, pp = y_true[mask], p[mask]
            n_ev = int(yt.sum())
            if n_ev == 0 or n_ev == len(yt):
                warnings.warn(
                    f"Skipping subgroup {label!r} for '{name}': it needs both "
                    "events and non-events.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            est, (lo, hi) = _forest_metric(yt, pp, metric, ci_level)
            records.append(
                {
                    "Model": name,
                    "Group": label,
                    "N": int(mask.sum()),
                    "Events": n_ev,
                    "Estimate": est,
                    "CI Lower": lo,
                    "CI Upper": hi,
                }
            )
    results = pd.DataFrame(records)

    # Figure setup: one row per subgroup, top to bottom
    if ax is None:
        height = figsize[1] if figsize else 1.2 + 0.45 * len(row_labels)
        width = figsize[0] if figsize else 9
        fig, ax = plt.subplots(figsize=(width, height))
        created_fig = True
    else:
        created_fig = False

    names = [name for name, _, _ in inputs]
    styles = normalize_curve_styles(marker_kwgs, names, len(names))
    ypos = {label: len(row_labels) - 1 - i for i, label in enumerate(row_labels)}
    k = len(names)
    # first model on top within each row, matching the legend order
    offsets = np.linspace(0.15, -0.15, k) if k > 1 else np.zeros(1)

    for name, style, off in zip(names, styles, offsets):
        r = results[results["Model"] == name]
        if r.empty:
            continue
        yy = np.array([ypos[g] for g in r["Group"]]) + off
        est = r["Estimate"].to_numpy()
        lo = r["CI Lower"].to_numpy()
        hi = r["CI Upper"].to_numpy()
        xerr = np.vstack([np.nan_to_num(est - lo), np.nan_to_num(hi - est)])
        ax.errorbar(
            est,
            yy,
            xerr=xerr,
            label=name,
            **{"fmt": "o", "capsize": 3, **(style or {})},
        )

    # Reference line: first model's overall AUC, or the ideal slope of 1
    ref_x = 1.0
    if metric == "auc":
        overall = results[
            (results["Model"] == names[0]) & (results["Group"] == "Overall")
        ]
        ref_x = (
            float(overall["Estimate"].iloc[0])
            if not overall.empty
            else float(results.loc[results["Model"] == names[0], "Estimate"].mean())
        )
    ax.axvline(
        ref_x, **{"color": "gray", "linestyle": "--", **(reference_line_kwgs or {})}
    )

    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels(list(ypos.keys()), fontsize=tick_fontsize)
    ax.set_ylim(-0.7, len(row_labels) - 0.3)
    ax.set_xlabel(
        xlabel or f"{_FOREST_METRICS[metric]} ({ci_level * 100:g}% CI)",
        fontsize=label_fontsize,
    )
    apply_axis_limits(ax, xlim=xlim)
    ax.tick_params(axis="x", labelsize=tick_fontsize)
    apply_gridlines(ax, gridlines, axis="x")

    # n, events, and estimate text for a single model
    if show_counts and k == 1 and not results.empty:
        d = decimal_places
        for _, r in results.iterrows():
            ci = (
                f" ({r['CI Lower']:.{d}f}, {r['CI Upper']:.{d}f})"
                if np.isfinite(r["CI Lower"])
                else ""
            )
            ax.annotate(
                f"{r['Estimate']:.{d}f}{ci}   n = {r['N']:,}, events = {r['Events']:,}",
                xy=(1.02, ypos[r["Group"]]),
                xycoords=("axes fraction", "data"),
                va="center",
                fontsize=tick_fontsize,
            )

    apply_plot_title(
        title,
        default_title=f"{_FOREST_METRICS[metric]} by Subgroup",
        text_wrap=text_wrap,
        fontsize=label_fontsize,
        ax=ax,
    )
    if k > 1:
        apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)

    if created_fig:
        save_plot_images(
            f"subgroup_forest_{metric}",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()

    if return_df:
        return results
