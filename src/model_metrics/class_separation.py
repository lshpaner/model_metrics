import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from .metrics_utils import _binary_model_inputs
from .plot_utils import (
    save_plot_images,
    apply_axis_limits,
    apply_plot_title,
    apply_legend,
    apply_gridlines,
    setup_subplots,
)

################################################################################
############################### Class Separation ###############################
################################################################################

_SEPARATION_PLOT_TYPES = ("kde", "hist")


def _separation_stats(y_true, y_prob):
    """Mean risk by class, discrimination slope, and the two-sample KS test."""
    p_ev, p_ne = y_prob[y_true == 1], y_prob[y_true == 0]
    ks = stats.ks_2samp(p_ev, p_ne)
    return {
        "N": len(y_true),
        "Events": int(len(p_ev)),
        "Mean Risk (Events)": float(p_ev.mean()),
        "Mean Risk (Non-events)": float(p_ne.mean()),
        "Discrimination Slope": float(p_ev.mean() - p_ne.mean()),
        "KS Statistic": float(ks.statistic),
        "KS p-value": float(ks.pvalue),
    }


def _threshold_for(threshold, name):
    if isinstance(threshold, dict):
        return threshold.get(name)
    return threshold


def show_class_separation(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    plot_type="kde",
    bins=30,
    threshold=None,
    show_stats=True,
    class_labels=("Non-events", "Events"),
    colors=("tab:blue", "tab:red"),
    fill_alpha=0.3,
    decimal_places=3,
    xlabel="Predicted Probability",
    ylabel="Density",
    title=None,
    xlim=(0, 1),
    ylim=None,
    threshold_kwgs=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    text_wrap=None,
    gridlines=True,
    legend_loc="best",
    subplots=False,
    n_cols=2,
    n_rows=None,
    ax=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
):
    """
    Plot the distribution of predicted risk separately for events and
    non-events.

    A model that separates the classes well puts the two distributions far
    apart: non-events near 0 and events near 1. Overlap shows where the model
    cannot tell them apart. An optional threshold line shows where the
    decision falls: events to its left are false negatives and non-events to
    its right are false positives.

    With ``show_stats=True``, a second title line reports:

    - Discrimination slope (Yates slope): mean predicted risk among events
      minus mean among non-events. It ranges from -1 to 1, higher is better,
      and its change between two models is the IDI.
    - KS statistic: the largest vertical gap between the two classes'
      cumulative risk distributions (0 to 1, higher is better), from a
      two-sample Kolmogorov-Smirnov test.

    Each legend entry gives the class size and mean predicted risk.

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
    plot_type : {"kde", "hist"}, default="kde"
        Smoothed densities or histograms. The KDE is drawn on [0, 1], so
        density that would spill past the bounds is not shown.
    bins : int, default=30
        Number of histogram bins on [0, 1] when `plot_type="hist"`.
    threshold : float or dict, optional
        Decision threshold to mark with a vertical line. A dict maps model
        titles to thresholds.
    show_stats : bool, default=True
        Add the discrimination slope and KS statistic as a second title line.
    class_labels : tuple of str, default=("Non-events", "Events")
        Legend names for label 0 and label 1.
    colors : tuple of str, default=("tab:blue", "tab:red")
        Colors for label 0 and label 1.
    fill_alpha : float, default=0.3
        Opacity of the filled areas (KDE) or bars (histogram).
    decimal_places : int, default=3
        Rounding for the statistics in the title, legend, and returned table.
    xlabel, ylabel : str
        Axis labels.
    title : str, optional
        First title line. Defaults to the model title. Pass "" to drop it
        (the statistics line is still shown when `show_stats=True`).
    xlim : tuple, default=(0, 1)
        X-axis limits.
    ylim : tuple, optional
        Y-axis limits.
    threshold_kwgs : dict, optional
        Styling for the threshold line.
    figsize : tuple, optional
        Figure size. Defaults to (8, 5) per plot, or 6 by 4 per panel with
        `subplots=True`.
    label_fontsize, tick_fontsize : int
        Font sizes for labels/title and ticks/legend.
    text_wrap : int, optional
        Wrap the first title line after this many characters.
    gridlines : bool, default=True
        Show gridlines.
    legend_loc : str, default="best"
        Legend location.
    subplots : bool, default=False
        Put each model in its own panel of one figure. Otherwise each model
        gets its own figure.
    n_cols, n_rows : int, optional
        Panel layout with `subplots=True`.
    ax : matplotlib.axes.Axes, optional
        Draw a single model into these axes (for example inside
        ``combine_plots``). The plot is then not shown or saved.
    save_plot : bool, default=False
        Save the figure(s) (only when the function creates them).
    image_path_png, image_path_svg : str, optional
        Directories for saved images.
    image_filename : str, optional
        File name for saved images. Defaults to "<model>_class_separation",
        or "class_separation_subplots".
    return_df : bool, default=False
        If True, also return one row per model with N, events, mean risk by
        class, discrimination slope, and the KS statistic and p-value.

    Returns
    -------
    pandas.DataFrame or None
        Separation statistics when `return_df=True`.

    Raises
    ------
    ValueError
        If `plot_type` is unknown, `ax` is given with several models and
        `subplots=False`, `ax` and `subplots` are combined, inputs are
        missing, labels are not binary 0/1 with both classes present, or a
        model is multiclass.

    References
    ----------
    Yates JF. External correspondence: decompositions of the mean probability
    score. Organizational Behavior and Human Performance. 1982;30(1):132-156.

    Pencina MJ, D'Agostino RB Sr, D'Agostino RB Jr, Vasan RS. Evaluating the
    added predictive ability of a new marker: from area under the ROC curve
    to reclassification and beyond. Statistics in Medicine.
    2008;27(2):157-172.
    """
    if plot_type not in _SEPARATION_PLOT_TYPES:
        raise ValueError(
            f"`plot_type` must be one of {_SEPARATION_PLOT_TYPES}, got {plot_type!r}."
        )
    if ax is not None and subplots:
        raise ValueError("`ax` cannot be combined with `subplots=True`.")

    inputs = _binary_model_inputs(model, X, y_prob, y, model_title)
    if ax is not None and len(inputs) > 1:
        raise ValueError(
            "`ax` takes a single model; use `subplots=True` for several models."
        )
    for name, y_true, _ in inputs:
        if y_true.min() == y_true.max():
            raise ValueError(f"'{name}' needs both events and non-events in `y`.")

    if subplots:
        fig, axes = setup_subplots(len(inputs), n_cols, n_rows, figsize)

    d = decimal_places
    grid = np.linspace(0, 1, 512)
    records = []
    for idx, (name, y_true, p) in enumerate(inputs):
        s = _separation_stats(y_true, p)
        records.append({"Model": name, **s})

        if subplots:
            cur_ax, created = axes[idx], False
        elif ax is not None:
            cur_ax, created = ax, False
        else:
            fig, cur_ax = plt.subplots(figsize=figsize or (8, 5))
            created = True

        for label_val, cls_name, color in zip((0, 1), class_labels, colors):
            vals = p[y_true == label_val]
            mean = s["Mean Risk (Events)" if label_val else "Mean Risk (Non-events)"]
            legend = f"{cls_name} (n = {len(vals):,}; mean = {mean:.{d}f})"
            if plot_type == "hist":
                cur_ax.hist(
                    vals,
                    bins=np.linspace(0, 1, bins + 1),
                    density=True,
                    alpha=fill_alpha,
                    color=color,
                    edgecolor=color,
                    label=legend,
                )
            elif len(vals) > 1 and np.ptp(vals) > 0:
                dens = stats.gaussian_kde(vals)(grid)
                cur_ax.plot(grid, dens, color=color, label=legend)
                cur_ax.fill_between(grid, dens, color=color, alpha=fill_alpha)
            else:  # a single or constant value: mark it
                cur_ax.axvline(vals[0], color=color, label=legend)

        thr = _threshold_for(threshold, name)
        if thr is not None:
            cur_ax.axvline(
                thr,
                label=f"Threshold = {thr:g}",
                **{"color": "black", "linestyle": "--", **(threshold_kwgs or {})},
            )

        first = name if title is None else title
        if text_wrap and first:
            first = "\n".join(textwrap.wrap(first, width=text_wrap))
        if show_stats:
            stats_line = (
                f"Discrimination slope = {s['Discrimination Slope']:.{d}f}; "
                f"KS = {s['KS Statistic']:.{d}f}"
            )
            full_title = f"{first}\n{stats_line}" if first else stats_line
        else:
            full_title = first
        apply_plot_title(
            full_title,
            default_title=name,
            fontsize=label_fontsize,
            ax=cur_ax,
        )
        cur_ax.set_xlabel(xlabel, fontsize=label_fontsize)
        cur_ax.set_ylabel(ylabel, fontsize=label_fontsize)
        apply_axis_limits(cur_ax, xlim=xlim, ylim=ylim)
        apply_legend(legend_loc, fontsize=tick_fontsize, ax=cur_ax)
        cur_ax.tick_params(axis="both", labelsize=tick_fontsize)
        apply_gridlines(cur_ax, gridlines)

        if created:
            save_plot_images(
                f"{name.lower().replace(' ', '_')}_class_separation",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    if subplots:
        for extra in axes[len(inputs) :]:
            extra.axis("off")
        plt.tight_layout()
        save_plot_images(
            "class_separation_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()

    if return_df:
        df = pd.DataFrame(records)
        num = df.select_dtypes("number").columns.drop(["N", "Events"])
        df[num] = df[num].round(d)
        return df
