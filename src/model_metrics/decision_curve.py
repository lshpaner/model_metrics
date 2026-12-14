import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
########################### Decision Curve Analysis ############################
################################################################################

_DCA_PLOT_TYPES = ("net_benefit", "interventions_avoided")


def _require_dcurves():
    """
    Import `dca` from the optional `dcurves` dependency.

    Raises:
    - ImportError: If `dcurves` is not installed.
    """
    try:
        from dcurves import dca
    except ImportError as e:
        raise ImportError(
            "Decision curve analysis requires the optional 'dcurves' dependency. "
            "Install it with: pip install dcurves (or pip install model_metrics[dca])"
        ) from e
    return dca


def show_decision_curve(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    thresholds=None,
    time_to_event=None,
    time_horizon=None,
    harm=None,
    plot_type="net_benefit",
    nper=100,
    show_treat_all=True,
    show_treat_none=True,
    xlabel=None,
    ylabel=None,
    title=None,
    xlim=None,
    ylim=None,
    curve_kwgs=None,
    treat_all_kwgs=None,
    treat_none_kwgs=None,
    figsize=(8, 6),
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
    Plot decision curves (net benefit across threshold probabilities).

    Decision curve analysis asks whether acting on a model's predictions does
    more good than harm. At a threshold probability pt (the risk at which a
    clinician would intervene), the net benefit is

        NB = TP / n - FP / n * pt / (1 - pt)

    which counts true positives and charges each false positive at the odds
    of the threshold. A model is useful over the range of thresholds where
    its curve lies above both "Treat All" and "Treat None" (NB = 0).

    Net benefit and interventions avoided are computed by ``dcurves``
    (Vickers' group, MSKCC), including the Kaplan-Meier based net benefit for
    time-to-event outcomes. This function handles model inputs and plotting.

    Parameters
    ----------
    model : estimator or list of estimators, optional
        Trained binary classifier(s). Ignored if `y_prob` is given.
    X : array-like, optional
        Feature matrix used with `model`.
    y_prob : array-like or list of array-like, optional
        Predicted probabilities of the positive class, one array per model.
    y : array-like
        True binary labels (0/1), shared by all models. For time-to-event
        outcomes, the event indicator (1 = event, 0 = censored).
    model_title : str or list of str, optional
        Model names. Defaults to "Model 1", "Model 2", and so on.
    thresholds : array-like, optional
        Threshold probabilities to evaluate, in [0, 1). Defaults to 0 to 0.99
        in steps of 0.01.
    time_to_event : array-like, optional
        Follow-up time for each patient. Supplying it (with `time_horizon`)
        switches to survival decision curve analysis, where event rates come
        from Kaplan-Meier estimates at `time_horizon`.
    time_horizon : float, optional
        Time point for survival decision curve analysis, in the units of
        `time_to_event`. Required when `time_to_event` is given.
    harm : dict, optional
        Harm of applying each model, keyed by model title, in net-benefit
        units (for example, the burden of the test itself).
    plot_type : {"net_benefit", "interventions_avoided"}, default="net_benefit"
        "net_benefit" plots net benefit with Treat All and Treat None.
        "interventions_avoided" plots net interventions avoided per `nper`
        patients, compared with treating everyone.
    nper : int, default=100
        Scale for interventions avoided (per `nper` patients).
    show_treat_all, show_treat_none : bool, default=True
        Draw the reference strategies on net-benefit plots.
    xlabel, ylabel : str, optional
        Axis labels. Defaults describe the plot type.
    title : str, optional
        Plot title. Pass "" to suppress it.
    xlim, ylim : tuple, optional
        Axis limits. By default the x-axis spans the thresholds, and the
        net-benefit y-axis runs from a little below 0 to a little above the
        highest net benefit, so the steep negative tail of Treat All does
        not flatten the model curves.
    curve_kwgs : dict or list of dict, optional
        Line styling per model, keyed by model title or given as a list.
    treat_all_kwgs, treat_none_kwgs : dict, optional
        Line styling for the reference strategies.
    figsize : tuple, default=(8, 6)
        Figure size when the function creates its own figure.
    label_fontsize, tick_fontsize : int
        Font sizes for labels/title and ticks/legend.
    text_wrap : int, optional
        Wrap the title after this many characters.
    gridlines : bool, default=True
        Show gridlines.
    legend_loc : str, default="best"
        Legend location.
    ax : matplotlib.axes.Axes, optional
        Draw into these axes (for example inside ``combine_plots``). The plot
        is then not shown or saved.
    save_plot : bool, default=False
        Save the figure (only when the function creates it).
    image_path_png, image_path_svg : str, optional
        Directories for saved images.
    image_filename : str, optional
        File name for saved images. Defaults to "decision_curve".
    return_df : bool, default=False
        If True, also return the ``dcurves`` results: one row per model
        (plus "Treat All" and "Treat None") and threshold, with net benefit,
        true and false positive rates, and interventions avoided.

    Returns
    -------
    pandas.DataFrame or None
        The decision curve results when `return_df=True`.

    Raises
    ------
    ImportError
        If the optional ``dcurves`` dependency is not installed. Install it
        with ``pip install model_metrics[dca]``.
    ValueError
        If inputs are missing, labels are not binary 0/1, models are scored
        on different outcomes, `plot_type` is unknown, thresholds fall
        outside [0, 1), or only one of `time_to_event` and `time_horizon` is
        given.

    References
    ----------
    Vickers AJ, Elkin EB. Decision curve analysis: a novel method for
    evaluating prediction models. Medical Decision Making. 2006;26(6):565-574.

    Vickers AJ, van Calster B, Steyerberg EW. A simple, step-by-step guide to
    interpreting decision curve analysis. Diagnostic and Prognostic Research.
    2019;3:18.
    """
    if plot_type not in _DCA_PLOT_TYPES:
        raise ValueError(
            f"`plot_type` must be one of {_DCA_PLOT_TYPES}, got {plot_type!r}."
        )
    if (time_to_event is None) != (time_horizon is None):
        raise ValueError(
            "`time_to_event` and `time_horizon` must be given together for "
            "survival decision curve analysis."
        )
    thresholds = (
        np.round(np.arange(0, 1, 0.01), 2)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )
    if thresholds.min() < 0 or thresholds.max() >= 1:
        raise ValueError("`thresholds` must lie in [0, 1).")

    dca = _require_dcurves()

    inputs = _binary_model_inputs(model, X, y_prob, y, model_title)
    y_ref = inputs[0][1]
    for name, y_true, _ in inputs[1:]:
        if len(y_true) != len(y_ref) or not np.array_equal(y_true, y_ref):
            raise ValueError(
                "Decision curves compare models on one cohort; "
                f"'{name}' was scored on a different outcome vector."
            )
    names = [name for name, _, _ in inputs]

    outcome_col, time_col = "__dca_outcome__", "__dca_time__"
    data = pd.DataFrame({outcome_col: y_ref})
    for name, _, p in inputs:
        data[name] = np.clip(p, 0.0, 1.0)
    dca_kwargs = {}
    if time_to_event is not None:
        data[time_col] = np.asarray(time_to_event, dtype=float).ravel()
        dca_kwargs = {"time": time_horizon, "time_to_outcome_col": time_col}

    results = dca(
        data=data,
        outcome=outcome_col,
        modelnames=names,
        thresholds=thresholds,
        harm=harm,
        nper=nper,
        **dca_kwargs,
    )
    results["model"] = results["model"].replace(
        {"all": "Treat All", "none": "Treat None"}
    )

    # Figure setup
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created_fig = True
    else:
        created_fig = False

    y_col = "net_benefit" if plot_type == "net_benefit" else "net_intervention_avoided"
    styles = normalize_curve_styles(curve_kwgs, names, len(names))
    for name, style in zip(names, styles):
        r = results[results["model"] == name]
        ax.plot(r["threshold"], r[y_col], label=name, **(style or {}))

    if plot_type == "net_benefit":
        if show_treat_all:
            r = results[results["model"] == "Treat All"]
            ax.plot(
                r["threshold"],
                r["net_benefit"],
                label="Treat All",
                **{"color": "gray", "linestyle": "--", **(treat_all_kwgs or {})},
            )
        if show_treat_none:
            r = results[results["model"] == "Treat None"]
            ax.plot(
                r["threshold"],
                r["net_benefit"],
                label="Treat None",
                **{"color": "black", "linestyle": ":", **(treat_none_kwgs or {})},
            )

    # Default limits keep the model curves readable
    if xlim is None:
        xlim = (float(thresholds.min()), float(thresholds.max()))
    if ylim is None and plot_type == "net_benefit":
        top = float(np.nanmax(results["net_benefit"]))
        top = top if top > 0 else 0.01
        ylim = (-0.2 * top, 1.1 * top)
    apply_axis_limits(ax, xlim=xlim, ylim=ylim)

    if xlabel is None:
        xlabel = "Threshold Probability"
    if ylabel is None:
        ylabel = (
            "Net Benefit"
            if plot_type == "net_benefit"
            else f"Net Interventions Avoided per {nper} Patients"
        )
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    default_title = (
        "Decision Curve Analysis"
        if plot_type == "net_benefit"
        else "Net Interventions Avoided"
    )
    apply_plot_title(
        title,
        default_title=default_title,
        text_wrap=text_wrap,
        fontsize=label_fontsize,
        ax=ax,
    )
    apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    apply_gridlines(ax, gridlines)

    if created_fig:
        save_plot_images(
            "decision_curve",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()

    if return_df:
        return results.reset_index(drop=True)
