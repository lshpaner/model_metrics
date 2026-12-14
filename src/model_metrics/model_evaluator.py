import ast
import warnings

import pandas as pd
import numpy as np
import math
from scipy import stats
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colorbar as mcolorbar
from matplotlib.lines import Line2D

from unittest.mock import patch

from sklearn.cluster import KMeans
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    brier_score_loss,
    average_precision_score,
)

from model_metrics.delong_test import delong_roc_test, hanley_mcneil_auc_test

from model_metrics.calibration_stats import _slope_citl
from model_metrics.metrics_utils import (
    normalize_model_titles,
    get_predictions,
    extract_model_name,
    validate_and_normalize_inputs,
    _y_for_model,
    _prepare_group_category,
    _single_class_group_warning,
    compute_classification_metrics,
    compute_multiclass_metrics,
    compute_multiclass_metrics_by_class,
    get_multiclass_proba,
    _is_multiclass_input,
    _reject_multiclass,
    _ovr_curves,
    _macro_average_curve,
    _resolve_classes,
    _is_multiclass_model,
    _class_support,
    _require_venn2,
    _bootstrap_metric_cis,
    _resolve_bootstrap_metrics,
    _calibration_bins,
    _calibration_ci,
    _CALIBRATION_STRATEGIES,
    _CALIBRATION_CI_METHODS,
    compute_regression_metrics,
    compute_leverage_and_cooks_distance,
    compute_residual_diagnostics,
    print_resid_diagnostics_table,
    check_heteroskedasticity,
    has_feature_importances,
    get_feature_importances,
    get_coef_and_intercept,
    _VENN_CATEGORY_SPEC,
    _venn_resolve_side,
    _venn_category_counts,
    _draw_one_venn,
    _venn_default_figsize,
    _overlap_table_categorize,
    _print_overlap_summary_legend,
    _draw_crosstab_matrix,
    _draw_crosstab_summary,
    _draw_crosstab_legend,
    _print_overlap_crosstab_legend,
    _resolve_font_family,
    _ALL_METRICS,
    _DEFAULT_METRICS,
    _resolve_task,
    _validate_metrics_for_task,
)

from .feature_selection_utils import (
    _rank_features_by_importance,
    _plot_perf_series,
    _retained_fractions,
    _resolve_feature_groups,
    _clean_feature_labels,
    _group_importance_df,
    _expand_groups,
    _retention_cutoff,
)

from model_metrics.plot_utils import (
    save_plot_images,
    apply_axis_limits,
    apply_gridlines,
    apply_plot_title,
    apply_legend,
    _should_show_in_resid_legend,
    _get_resid_legend_formatting_kwgs,
    setup_subplots,
    normalize_curve_styles,
)

################################################################################
######################### Summarize Model Performance ##########################
################################################################################


def summarize_model_performance(
    model=None,
    X=None,
    y_prob=None,
    y_pred=None,
    y=None,
    model_type="classification",
    model_threshold=None,
    model_title=None,
    custom_threshold=None,
    score=None,
    return_df=False,
    overall_only=False,
    decimal_places=3,
    group_category=None,
    include_adjusted_r2=False,
    average="macro",
    per_class=False,
    split_by_model=False,
    class_labels=None,
    bootstrap_ci=False,
    n_bootstraps=1000,
    ci_level=0.95,
    random_state=None,
    ci_method="percentile",
    stratified=False,
    bootstrap_metrics=None,
    progress_bar=True,
):
    """
    Summarize performance metrics for classification or regression models.

    Computes and displays or returns key metrics for one or more models.
    Supports classification and regression, operating from trained model
    objects or directly from prediction/probability inputs. Optionally
    computes group-specific metrics for classification tasks.

    Parameters
    ----------
    model : estimator, list of estimators, or None, default=None
        Trained model or list of models. If None, `y_prob` or `y_pred` must be provided.
    X : array-like or None, default=None
        Feature matrix. Required if `model` is provided without predictions.
    y_prob : array-like or list, default=None
        Predicted probabilities for classification models.
    y_pred : array-like or list, default=None
        Predicted class labels or regression outputs.
    y : array-like
        True target values.
    model_type : {"classification", "regression"}, default="classification"
        Specifies which type of metrics to compute.
    model_threshold : float, dict, or None, default=None
        Classification decision threshold(s). Ignored if `custom_threshold` is set.
    custom_threshold : float or None, default=None
        Overrides `model_threshold` across all models.
    model_title : str, list, or None, default=None
        Custom model names. Defaults to "Model 1", "Model 2", etc.
    score : str or None, default=None
        Optional scoring metric for threshold tuning.
    return_df : bool, default=False
        If True, returns a pandas DataFrame; otherwise prints a summary table.
    overall_only : bool, default=False
        For regression only. If True, returns only overall metrics.
    decimal_places : int, default=3
        Number of decimal places to round displayed metrics.
    group_category : str, array-like, or None, default=None
        Optional grouping variable for classification metrics.
        Can be a column name in `X` or an array matching `y` in length.
    include_adjusted_r2 : bool, default=False
        For regression only. If True, computes and includes adjusted R-squared score.
        Requires both model and X to be provided for proper calculation.
    average : {"macro", "weighted", "micro"}, default="macro"
        For multiclass classification only. How per-class metrics are combined.
        Multiclass is detected automatically: a 2D `y_prob` with more than two
        columns, or more than two classes in `y` when `model` and `X` are given.
        Predictions are the argmax class, so thresholds do not apply. When
        `y_prob` is passed directly, its columns must follow the sorted class
        labels (scikit-learn's `classes_` order).
    per_class : bool, default=False
        For multiclass classification only. If True, reports one-vs-rest
        metrics for each class instead of averaged metrics, plus a "Support"
        row with the number of true cases per class. Brier Score in this view
        is the binary one-vs-rest score per class (range 0 to 1). `average`
        is not used. Cannot be combined with `group_category`.
    split_by_model : bool, default=False
        Requires `per_class=True`. If True, returns a dict of DataFrames keyed
        by model title, one per model with classes as columns, in place of the
        single (model, class) MultiIndex table. When `return_df=False`, prints
        one table per model.
    class_labels : list of str, optional
        For multiclass models. Names for the model's classes in `classes_`
        order (position i names encoded class i). `y` may hold these names or
        the model's encoded labels. Output uses the names, and no label-
        mapping warning is raised.
    bootstrap_ci : bool, default=False
        Binary classification only. If True, adds bootstrap confidence
        intervals as rows directly below each metric (for example
        "AUC ROC 95% CI"), for the metrics chosen in `bootstrap_metrics`.
        Grouped output gets intervals for each group. Rows are resampled with
        replacement, each resample the size of the original data; resamples
        containing a single class are skipped. Threshold-based metrics keep
        the model's threshold fixed across resamples.
    n_bootstraps : int, default=1000
        Number of bootstrap resamples when `bootstrap_ci=True`.
    ci_level : float, default=0.95
        Confidence level for the bootstrap intervals.
    random_state : int or None, default=None
        Seed for the bootstrap resampling, for reproducible intervals.
    ci_method : {"percentile", "basic", "bca"}, default="percentile"
        Bootstrap interval method. "percentile" uses the quantiles of the
        bootstrap estimates. "basic" reflects them around the estimate.
        "bca" (bias-corrected and accelerated, Efron 1987) adjusts for bias
        and skew in the bootstrap distribution, using jackknife replicates
        for the acceleration; it is the better choice for small samples or
        metrics near their bounds (for example AUC close to 1).
    stratified : bool, default=False
        If True, resample events and non-events separately so every
        resample keeps the original event count. Useful for rare outcomes.
    bootstrap_metrics : None, "all", str, or list of str, default=None
        Metrics to bootstrap. None or "all" covers every metric in the
        table: Precision/PPV, Average Precision, Sensitivity/Recall,
        Specificity, F1-Score, AUC ROC, and Brier Score. Pass a subset by
        table name or alias, for example ``["auc", "brier", "recall"]``
        (aliases: precision, ppv, average_precision, ap, recall,
        sensitivity, specificity, f1, auc, roc_auc, brier).
    progress_bar : bool, default=True
        Show a tqdm progress bar for each model (and group) while
        bootstrapping.

    Returns
    -------
    pandas.DataFrame or None
        If `return_df=True`, returns metrics as a DataFrame:
        - Classification (no groups): metrics as rows, models as columns.
        - Classification (per_class): metrics as rows, classes as columns.
          With several models, columns are a (model, class) MultiIndex.
        - Classification (per_class, split_by_model): dict of DataFrames keyed
          by model title, each with metrics as rows and classes as columns.
        - Classification (grouped): metrics as rows, groups as columns.
        - Regression: rows for metrics, coefficients, and/or feature importances.
        If `return_df=False`, prints a formatted summary table.

    Raises
    ------
    ValueError
        - If `model_type` is not "classification" or "regression".
        - If `overall_only=True` is used with classification models.
        - If neither (`model` and `X`) nor (`y_prob` or `y_pred`) are provided.
        - If `average` is not "macro", "weighted", or "micro".
        - If a threshold is passed for a multiclass model.
        - If `per_class=True` is used with a binary model or with
          `group_category`.
        - If `split_by_model=True` is used without `per_class=True`.
        - If `bootstrap_ci=True` is used with regression or multiclass
          models, or `n_bootstraps` / `ci_level` / `ci_method` /
          `bootstrap_metrics` are invalid.
    NotImplementedError
        If a k-fold model is passed for a multiclass task.
    """

    # --- Input validation ---
    if not (
        (model is not None and X is not None)
        or y_prob is not None
        or y_pred is not None
    ):
        raise ValueError("You need to provide model and X or y_pred")

    if model is not None and not isinstance(model, list):
        model = [model]

    # Normalize prediction inputs to a list of arrays. A bare list of scalars
    # is one model's predictions, not a list of models, so wrap it before any
    # length is read off it.
    if isinstance(y_prob, np.ndarray):
        y_prob = [y_prob]
    elif isinstance(y_prob, list) and y_prob and np.isscalar(y_prob[0]):
        y_prob = [np.asarray(y_prob)]

    if isinstance(y_pred, np.ndarray):
        y_pred = [y_pred]
    elif isinstance(y_pred, list) and y_pred and np.isscalar(y_pred[0]):
        y_pred = [np.asarray(y_pred)]

    model_type = model_type.lower()
    if model_type not in ["classification", "regression"]:
        raise ValueError("model_type must be 'classification' or 'regression'")

    if model_type == "classification" and overall_only:
        raise ValueError("'overall_only' only applies to regression models")

    if bootstrap_ci and model_type != "classification":
        raise ValueError("`bootstrap_ci` applies to binary classification only.")
    if bootstrap_ci:
        _resolve_bootstrap_metrics(bootstrap_metrics)  # fail fast on bad names

    if average not in ("macro", "weighted", "micro"):
        raise ValueError("average must be 'macro', 'weighted', or 'micro'")

    if per_class and group_category is not None:
        raise ValueError("per_class cannot be combined with group_category")

    if split_by_model and not per_class:
        raise ValueError("split_by_model requires per_class=True")

    # When no estimator is supplied, the number of models is the number of
    # prediction arrays passed. `[model]` would collapse that to one entry and
    # silently evaluate only the first set of predictions.
    if model is None:
        if y_prob is not None:
            models = [None] * len(y_prob)
        elif y_pred is not None:
            models = [None] * len(y_pred)
        else:
            models = [None]
    else:
        models = model if isinstance(model, list) else [model]

    metrics_data = []

    # --- Normalize model titles ---
    # Use "Model {i}" (space) to match the default used everywhere else,
    # ensuring model_threshold dict lookups against auto-generated names work.
    model_title = normalize_model_titles(
        model_title, len(models), format_template="Model {i}"
    )

    # --- Main loop ---
    for i, m in enumerate(models):
        name = model_title[i]

        if model_type == "classification":
            # Multiclass: a 2D y_prob with >2 columns, or >2 classes in y when
            # predictions come from model + X.
            if X is None:
                is_multiclass = (
                    np.ndim(y_prob[i]) == 2 and np.shape(y_prob[i])[1] > 2
                )
            else:
                is_multiclass = _is_multiclass_model(m, y)

            if is_multiclass:
                if bootstrap_ci:
                    raise ValueError(
                        "`bootstrap_ci` applies to binary classification only; "
                        f"'{name}' is multiclass."
                    )
                if model_threshold is not None or custom_threshold is not None:
                    raise ValueError(
                        "Thresholds do not apply to multiclass models; "
                        "predictions are the argmax class. Remove "
                        "`model_threshold` / `custom_threshold`."
                    )
                classes = None
                if X is None:
                    y_true = _y_for_model(y, i, len(models), len(y_prob[i]), name)
                    y_prob_m = np.asarray(y_prob[i])
                else:
                    y_true = y
                    y_prob_m, classes = get_multiclass_proba(m, X)
                classes, y_true = _resolve_classes(
                    classes, y_true, np.shape(y_prob_m)[1], class_labels
                )
                y_pred_m = np.asarray(classes)[np.argmax(y_prob_m, axis=1)]

                def _clf_metrics(yt, yp, pr, desc=None):
                    return compute_multiclass_metrics(
                        yt, yp, pr, classes, average, decimal_places
                    )

                def _skip_group(yt):
                    return np.setdiff1d(classes, np.unique(yt)).size > 0

            else:
                if X is None:
                    y_true = _y_for_model(y, i, len(models), len(y_prob[i]), name)
                    y_prob_m = y_prob[i]
                    threshold = custom_threshold or (
                        model_threshold[name]
                        if (
                            model_threshold
                            and isinstance(model_threshold, dict)
                            and name in model_threshold
                        )
                        else 0.5
                    )
                else:
                    y_true, y_prob_m, _, threshold = get_predictions(
                        m, X, y, model_threshold, custom_threshold, score
                    )
                y_pred_m = (np.asarray(y_prob_m) > float(threshold)).astype(int)

                def _clf_metrics(yt, yp, pr, desc=name):
                    out = compute_classification_metrics(yt, yp, pr, threshold)
                    if bootstrap_ci:
                        out.update(
                            _bootstrap_metric_cis(
                                yt,
                                pr,
                                y_pred=yp,
                                metrics=bootstrap_metrics,
                                n_bootstraps=n_bootstraps,
                                ci_level=ci_level,
                                random_state=random_state,
                                decimal_places=decimal_places,
                                ci_method=ci_method,
                                stratified=stratified,
                                progress_bar=progress_bar,
                                desc=f"Bootstrapping {desc}",
                            )
                        )
                    return out

                def _skip_group(yt):
                    return len(np.unique(yt)) < 2

            # per-class rows (multiclass only); replaces the averaged row
            if per_class:
                if not is_multiclass:
                    raise ValueError(
                        f"per_class applies to multiclass models only; "
                        f"'{name}' is binary."
                    )
                by_class = compute_multiclass_metrics_by_class(
                    y_true, y_pred_m, y_prob_m, classes, decimal_places
                )
                for c, c_metrics in by_class.items():
                    metrics_data.append({"Model": name, "Class": str(c), **c_metrics})
                continue

            # overall row
            overall_row = {"Model": name, "Group": "Overall"}
            overall_row.update(_clf_metrics(y_true, y_pred_m, y_prob_m))
            metrics_data.append(overall_row)

            # group rows
            if group_category is not None:
                group_series = (
                    X[group_category].reset_index(drop=True)
                    if isinstance(group_category, str) and isinstance(X, pd.DataFrame)
                    else pd.Series(group_category).reset_index(drop=True)
                )
                if len(group_series) != len(y_true):
                    raise ValueError(
                        "Length mismatch between group_category and y_true"
                    )

                for g in group_series.unique():
                    idx = group_series[group_series == g].index.to_numpy()
                    y_true_g = np.asarray(y_true)[idx]
                    # skip groups lacking a class to avoid AUC/AP errors
                    if _skip_group(y_true_g):
                        continue
                    y_prob_g = np.asarray(y_prob_m)[idx]
                    y_pred_g = np.asarray(y_pred_m)[idx]
                    g_row = {"Model": name, "Group": str(g)}
                    g_row.update(
                        _clf_metrics(y_true_g, y_pred_g, y_prob_g, f"{name} ({g})")
                    )
                    metrics_data.append(g_row)

        else:  # regression
            # Get number of features for adjusted r-squared
            n_features = None
            if include_adjusted_r2 and X is not None:
                n_features = (
                    X.shape[1]
                    if hasattr(X, "shape")
                    else len(X[0]) if len(X) > 0 else None
                )

            # predictions
            if (m is not None) and isinstance(m, sm.OLS):
                Xc = sm.add_constant(X)
                y_pred_m = m.predict(Xc)
                coef_series = pd.Series(m.params.round(decimal_places))
                coefficients = coef_series.to_dict()
            else:
                if X is None:
                    y_pred_m = y_pred[i]
                else:
                    try:
                        Xc = sm.add_constant(X)
                        y_pred_m = m.predict(Xc)
                    except Exception:
                        y_pred_m = m.predict(X)

                coef_, intercept_ = get_coef_and_intercept(m)
                if coef_ is not None:
                    feature_names = (
                        X.columns if isinstance(X, pd.DataFrame) else range(len(coef_))
                    )
                    coefficients = (
                        pd.Series(coef_, index=feature_names)
                        .round(decimal_places)
                        .to_dict()
                    )
                    if intercept_ is not None:
                        coefficients["const"] = round(float(intercept_), decimal_places)
                else:
                    coefficients = {}

            # metrics row
            y_arr = np.asarray(y).ravel()
            y_pred_arr = np.asarray(y_pred_m).ravel()
            reg_metrics = compute_regression_metrics(
                y_arr, y_pred_arr, n_features, include_adjusted_r2, decimal_places
            )

            base_row = {
                "Model": name,
                "Metric": "Overall Metrics",
                "Variable": "",
                "Coefficient": "",
                **reg_metrics,
            }
            metrics_data.append(base_row)

            if not overall_only:
                # Define empty metrics dictionary FIRST
                empty_metrics = {
                    "MAE": "",
                    "MAPE": "",
                    "MSE": "",
                    "RMSE": "",
                    "Expl. Var.": "",
                    "R^2": "",
                }
                if include_adjusted_r2:
                    empty_metrics["Adj. R^2"] = ""

                # coefficients rows (const first if present)
                if "const" in coefficients:
                    metrics_data.append(
                        {
                            "Model": name,
                            "Metric": "Coefficient",
                            "Variable": "const",
                            "Coefficient": coefficients["const"],
                            **empty_metrics,
                        }
                    )
                for var, val in coefficients.items():
                    if var == "const":
                        continue
                    metrics_data.append(
                        {
                            "Model": name,
                            "Metric": "Coefficient",
                            "Variable": var,
                            "Coefficient": val,
                            **empty_metrics,
                        }
                    )

                # feature importances (tree models)
                if has_feature_importances(m) and isinstance(X, pd.DataFrame):
                    fi = get_feature_importances(m, X.columns, decimal_places)
                    for var, val in fi.items():
                        metrics_data.append(
                            {
                                "Model": name,
                                "Metric": "Feat. Imp.",
                                "Variable": var,
                                "Coefficient": "",
                                "Feat. Imp.": val,
                                **empty_metrics,
                            }
                        )
    # --- Build DataFrame ---
    metrics_df = pd.DataFrame(metrics_data)

    # --- Handle regression column ordering and NaN feature importances ---
    if model_type == "regression":
        # Reorder columns to put Feat. Imp. after Coefficient
        desired_cols = [
            "Model",
            "Metric",
            "Variable",
            "Coefficient",
            "Feat. Imp.",
            "MAE",
            "MAPE",
            "MSE",
            "RMSE",
            "Expl. Var.",
            "R^2",
        ]
        if include_adjusted_r2:
            desired_cols.append("Adj. R^2")
        existing_cols = [col for col in desired_cols if col in metrics_df.columns]
        metrics_df = metrics_df[existing_cols]

        # Replace NaN with "-" in Feat. Imp. column if it exists
        if "Feat. Imp." in metrics_df.columns:
            metrics_df["Feat. Imp."] = metrics_df["Feat. Imp."].fillna("")

    # --- Shape classification output (ordering + grouped vs non-grouped) ---
    if model_type == "classification":
        metric_order = [
            "Precision/PPV",
            "Average Precision",
            "Sensitivity/Recall",
            "Specificity",
            "F1-Score",
            "AUC ROC",
            "Brier Score",
            "Model Threshold",
        ]
        # bootstrap interval rows sit directly below their metric
        if bootstrap_ci:
            boot_selected = _resolve_bootstrap_metrics(bootstrap_metrics)
            pct = f"{ci_level * 100:g}%"
            with_ci = []
            for c in metric_order:
                with_ci.append(c)
                if c in boot_selected:
                    with_ci.append(f"{c} {pct} CI")
            metric_order = with_ci
        # multiclass rows carry no threshold
        metric_order = [c for c in metric_order if c in metrics_df.columns]
        if per_class:
            # metrics as rows; classes as columns, or (model, class) for
            # several models
            # object dtype keeps Support as an integer count after transposing
            metrics_df = (
                metrics_df.set_index(["Model", "Class"])[metric_order + ["Support"]]
                .astype(object)
                .T
            )
            if split_by_model:
                # one DataFrame per model, keyed by model title
                metrics_df = {
                    mname: metrics_df[mname]
                    .rename_axis(columns=None)
                    .rename_axis("Metrics")
                    .reset_index()
                    for mname in metrics_df.columns.get_level_values(0).unique()
                }
            else:
                if metrics_df.columns.get_level_values(0).nunique() == 1:
                    metrics_df.columns = metrics_df.columns.get_level_values(1)
                metrics_df.columns.names = [None] * metrics_df.columns.nlevels
                metrics_df = metrics_df.rename_axis("Metrics").reset_index()
        elif group_category is not None:
            # Warn before silently dropping extra models in grouped path.
            if "Model" in metrics_df.columns and len(metrics_df["Model"].unique()) > 1:
                warnings.warn(
                    "group_category with multiple models is not fully supported; "
                    "returning results for the first model only.",
                    UserWarning,
                    stacklevel=2,
                )
                first_model = metrics_df["Model"].iloc[0]
                metrics_df = metrics_df[metrics_df["Model"] == first_model].copy()

            # drop Overall row for grouped display
            metrics_df = metrics_df[metrics_df["Group"] != "Overall"].copy()

            metrics_df = (
                metrics_df.melt(
                    id_vars=["Group"],
                    value_vars=metric_order,
                    var_name="Metrics",
                    value_name="Value",
                )
                .pivot(index="Metrics", columns="Group", values="Value")
                .reset_index()
            )
            # enforce order
            metrics_df["Metrics"] = pd.Categorical(
                metrics_df["Metrics"], categories=metric_order, ordered=True
            )
            metrics_df = metrics_df.sort_values("Metrics").reset_index(drop=True)
            metrics_df.columns.name = None
        else:
            # non-grouped: drop Group col if present and transpose (models as columns)
            if "Group" in metrics_df.columns:
                metrics_df = metrics_df.drop(columns=["Group"], errors="ignore")
            if bootstrap_ci:
                metrics_df = metrics_df[["Model"] + metric_order]
            metrics_df = metrics_df.set_index("Model").T.reset_index()
            metrics_df.rename(columns={"index": "Metrics"}, inplace=True)
            metrics_df.columns.name = None
            metrics_df.index = [""] * len(metrics_df)

    # --- Regression: nothing to reshape; preserve rows (incl. Coeff/Feat. Imp.) ---
    if model_type == "regression":
        pass

    # --- per_class split: dict of DataFrames, one per model ---
    if isinstance(metrics_df, dict):
        for df_m in metrics_df.values():
            df_m.index = [""] * len(df_m)
        if return_df:
            return metrics_df
        for mname, df_m in metrics_df.items():
            print(f"Per-Class Performance Metrics: {mname}")
            print(df_m.to_string(index=False))
            print()
        return

    # **Manual formatting**
    if not return_df:
        if model_type == "classification":
            # Handle grouped vs non-grouped separately
            if "Model" not in metrics_df.columns:
                # Grouped cases: skip transposed printing, just print the table as-is
                print("Grouped Model Performance Metrics:")
                print(metrics_df.to_string(index=False))
                return

            # Non-grouped classification: safe to transpose
            print("Model Performance Metrics:")
            metrics_print = metrics_df.set_index("Model").T
            col_widths = {
                col: max(metrics_print[col].astype(str).map(len).max(), len(str(col)))
                + 2
                for col in metrics_print.columns
            }
            col_widths["Metrics"] = (
                max(metrics_print.index.astype(str).map(len).max(), len("Metrics")) + 2
            )
            separator = "-" * (sum(col_widths.values()) + len(col_widths) * 3)

            print(separator)
            header = (
                "Metrics".rjust(col_widths["Metrics"])
                + " | "
                + " | ".join(
                    f"{str(col).rjust(col_widths[col])}"
                    for col in metrics_print.columns
                )
            )
            print(header)
            print(separator)

            for metric, row_data in metrics_print.iterrows():
                row = f"{metric.rjust(col_widths['Metrics'])} | " + " | ".join(
                    f"{str(row_data[col]).rjust(col_widths[col])}"
                    for col in metrics_print.columns
                )
                print(row)
            print(separator)

        else:
            # Regression formatting with all columns right-aligned
            col_widths = {
                col: max(metrics_df[col].astype(str).map(len).max(), len(col)) + 2
                for col in metrics_df.columns
            }
            separator = "-" * (sum(col_widths.values()) + len(col_widths) * 3)

            print("Model Performance Metrics")
            print(separator)
            print(
                " | ".join(
                    f"{col.rjust(col_widths[col])}" for col in metrics_df.columns
                ),
            )
            print(separator)

            prev_model = None
            for i, (_, row_data) in enumerate(metrics_df.iterrows()):
                current_model = row_data["Model"] if "Model" in row_data else None
                if (
                    model_type == "regression"
                    and current_model
                    and current_model != prev_model
                    and i > 0
                ):
                    print(separator)
                row = " | ".join(
                    f"{str(row_data[col]).rjust(col_widths[col])}"
                    for col in metrics_df.columns
                )
                print(row)
                prev_model = current_model if model_type == "regression" else prev_model
            print(separator)
    else:
        if model_type == "classification":
            if "Model" in metrics_df.columns:
                # non-grouped already shaped above
                metrics_df.index = [""] * len(metrics_df)
                return metrics_df
            else:
                # grouped already pivoted to (Metrics + group columns)
                metrics_df.index = [""] * len(metrics_df)
                return metrics_df
        else:
            # regression: return as-is (keep coefficient / feat. imp. rows)
            return metrics_df.reset_index(drop=True)


################################################################################
############################## Confusion Matrix ################################
################################################################################


def show_confusion_matrix(
    model=None,
    X=None,
    y=None,
    y_prob=None,
    model_title=None,
    title=None,
    model_threshold=None,
    custom_threshold=None,
    class_labels=None,
    cmap="Blues",
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    text_wrap=None,
    figsize=(5, 5),
    labels=True,
    label_fontsize=12,
    tick_fontsize=10,
    inner_fontsize=10,
    subplots=False,
    score=None,
    class_report=False,
    show_colorbar=False,
    ax=None,
    return_df=False,
    xtick_rotation=None,
    normalize=None,
    highlight_diagonal=False,
    diagonal_kwgs=None,
    cell_values=None,
    **kwargs,
):
    """
    Generate and display confusion matrices for one or multiple models.

    This function computes confusion matrices for classifiers and visualizes
    them with customizable formatting, threshold adjustments, and optional
    classification reports. Supports both individual and subplot-based plots.

    Parameters:
    - model (estimator or list, optional): A single model or a list of
      models or pipelines.
    - X (array-like, optional): Feature matrix for predictions. Required
      when `model` is provided and `y_prob` is not.
    - y_prob (array-like or list of array-like, optional): Predicted
      probabilities for the positive class. Can be provided instead of
      `model` and `X`.
    - y (array-like): True labels.
    - model_title (str or list of str, optional): Custom titles for models.
      If a single string is provided it is converted to a list. If None,
      defaults to "Model 1", "Model 2", etc.
    - title (str or None, optional): Plot title. If None, a default title
      including the applied threshold is used. If "", no title is shown.
    - model_threshold (float or dict, optional): Decision threshold to apply
      when converting probabilities to class labels. If a dict is provided,
      it may map by model title or model class name. Ignored if
      `custom_threshold` is provided.
    - custom_threshold (float or None, optional): Explicit threshold override
      applied to all models. If set, it takes precedence over
      `model_threshold`.
    - class_labels (list, optional): Custom class names for axis tick labels
      and display labels. For multiclass models, names the model's classes in
      `classes_` order (position i names encoded class i); `y` may hold these
      names or the encoded labels, and no label-mapping warning is raised.
    - cmap (str, default="Blues"): Colormap for visualization.
    - save_plot (bool, default=False): Whether to save plots to disk.
    - image_path_png (str, optional): Path to save PNG images.
    - image_path_svg (str, optional): Path to save SVG images.
    - image_filename (str, optional): Custom filename for saved image. When
      provided, saving is triggered regardless of `save_plot`.
    - text_wrap (int, optional): Maximum width for wrapping long titles.
    - figsize (tuple, default=(8, 6)): Figure size for each confusion matrix.
    - labels (bool, default=True): Whether to show TN, FP, FN, TP text
      labels inside the cells.
    - label_fontsize (int, default=12): Font size for axis labels and titles.
    - tick_fontsize (int, default=10): Font size for tick labels.
    - inner_fontsize (int, default=10): Font size for numbers inside cells.
    - subplots (bool, default=False): If True, display multiple plots in a
      subplot layout.
    - score (str, optional): Metric name used by threshold selection when
      predictions are derived via `get_predictions`.
    - class_report (bool, default=False): If True, print the scikit-learn
      classification report for each model.
    - show_colorbar (bool, default=False): Whether to show the colorbar.
    - **kwargs: Additional options.
        - n_cols (int, optional): Number of columns when `subplots=True`.
        - show_colorbar (bool, optional): Whether to show the colorbar.

    Multiclass:
    - Detected automatically: a 2D `y_prob` with more than two columns, or
      more than two classes in `y` when `model` and `X` are given.
    - Predictions are the argmax class and the matrix is N x N. Axis labels
      come from `class_labels` if given (one per class, in sorted class
      order), else the model's `classes_`.
    - The TN/FP/FN/TP overlay (`labels`) is binary only and is skipped.

    - return_df (bool, default=False): If True, also return the confusion
      matrices as a dict of DataFrames keyed by model title (rows "Actual
      <class>", columns "Predicted <class>"). Plots are still drawn.
    - xtick_rotation (float, optional): Rotation in degrees for the predicted
      (x-axis) class labels, right-aligned to their ticks. If None, 45 for
      multiclass models and 0 for binary.
    - normalize ({None, "true", "pred", "all"}, default=None): Show
      proportions instead of raw counts. "true" divides each row by its total
      (diagonal = per-class recall), "pred" divides each column (diagonal =
      per-class precision), "all" divides by the grand total. Cells show the
      proportion with the count beneath it, colors use a fixed 0 to 1 scale so
      panels are comparable, and `return_df` returns the normalized tables.
    - highlight_diagonal (bool, default=False): Draw a border around the
      diagonal (correct-prediction) cells.
    - diagonal_kwgs (dict, optional): Styling for the diagonal borders,
      passed to matplotlib.patches.Rectangle (default: black, linewidth 2).
    - cell_values ({"both", "proportion", "count"}, optional): What each cell
      prints when `normalize` is set: the proportion with the count beneath
      it ("both", the default), the proportion only, or the raw count only.
      Colors follow the normalized values in every case. Without `normalize`,
      cells always show counts.

    Returns:
    - dict of pandas.DataFrame if `return_df=True`, else None

    Raises:
    - ValueError: If neither (`model` and `X`) nor `y_prob` is provided.
    - ValueError: If a threshold is passed for a multiclass model, or
      `class_labels` does not match the number of classes.
    - ValueError: If `normalize` is not None, "true", "pred", or "all".
    - ValueError: If `cell_values` is invalid, or "proportion"/"both" is
      requested without `normalize`.
    """

    if not ((model is not None and X is not None) or y_prob is not None):
        raise ValueError("You need to provide model and X or y_prob")

    if normalize not in (None, "true", "pred", "all"):
        raise ValueError("normalize must be None, 'true', 'pred', or 'all'")
    if cell_values is None:
        cell_values = "both" if normalize is not None else "count"
    if cell_values not in ("both", "proportion", "count"):
        raise ValueError("cell_values must be 'both', 'proportion', or 'count'")
    if normalize is None and cell_values != "count":
        raise ValueError(f"cell_values={cell_values!r} requires `normalize`")

    # Save user-supplied ax before the loop variable shadows it
    _user_ax = ax

    if model is not None and not isinstance(model, list):
        model = [model]

    # Ensure y_prob is always a list of arrays:
    # if a single array/Series is passed, wrap it in a list so y_prob[0] works
    if isinstance(y_prob, np.ndarray):
        y_prob = [y_prob]

    if isinstance(y_prob, list) and isinstance(y_prob[0], float):
        y_probs = [y_prob]
    else:
        y_probs = y_prob

    num_models = len(model) if model else len(y_probs)

    if y_prob is not None:
        model = [None] * num_models

    # Normalize model_title input
    model_title = normalize_model_titles(model_title, len(model))

    # Setup subplots if enabled
    if subplots:
        n_cols = kwargs.get("n_cols", 2)
        n_rows = math.ceil(len(model) / n_cols)
        _, axes = setup_subplots(
            num_models=len(model),
            n_cols=n_cols,
            n_rows=n_rows,
            figsize=(figsize[0] * n_cols, figsize[1] * n_rows),
        )
    else:
        axes = [None] * len(model)

    cm_dfs = {}  # one confusion matrix DataFrame per model, for return_df
    for idx, (m, ax) in enumerate(zip(model, axes)):
        # Determine the model name
        if model_title:
            name = model_title[idx]
        else:
            name = extract_model_name(m)  # Fallback to model class name

        # Multiclass: a 2D y_prob with >2 columns, or >2 classes in y when
        # predictions come from model + X.
        is_mc = (
            _is_multiclass_input(y_prob=y_probs[idx])
            if X is None
            else _is_multiclass_model(m, y)
        )

        # use y_prob_curr to avoid clobbering the function-level y_prob param.
        if is_mc:
            if model_threshold is not None or custom_threshold is not None:
                raise ValueError(
                    "Thresholds do not apply to multiclass models; predictions "
                    "are the argmax class. Remove `model_threshold` / "
                    "`custom_threshold`."
                )
            classes = None
            if X is None:
                y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
                y_prob_curr = np.asarray(y_probs[idx])
            else:
                y_true = y
                y_prob_curr, classes = get_multiclass_proba(m, X)
            classes, y_true = _resolve_classes(
                classes, y_true, np.shape(y_prob_curr)[1], class_labels
            )
            y_pred = np.asarray(classes)[np.argmax(y_prob_curr, axis=1)]
            threshold = None
        elif X is None:
            y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
            y_prob_curr = y_probs[idx]
            threshold = 0.5
            if custom_threshold:
                threshold = custom_threshold
            if model_threshold is not None:
                if isinstance(model_threshold, dict):
                    threshold = model_threshold[name]
                elif isinstance(model_threshold, list):
                    threshold = model_threshold[idx]
                else:
                    threshold = model_threshold
            y_pred = (np.asarray(y_prob_curr) > float(threshold)).astype(int)
        else:
            # Extract per-model threshold from list if needed
            if isinstance(model_threshold, list):
                _threshold = model_threshold[idx]
            else:
                _threshold = model_threshold
            y_true, _, y_pred, threshold = get_predictions(
                m,
                X,
                y,
                _threshold,
                custom_threshold,
                score,
            )

        # Compute confusion matrix and tick labels
        if is_mc:
            tick_labels = [str(lbl) for lbl in (class_labels or classes)]
            if len(tick_labels) != len(classes):
                raise ValueError(
                    f"class_labels has {len(tick_labels)} entries but the model "
                    f"has {len(classes)} classes."
                )
            cm = confusion_matrix(y_true, y_pred, labels=classes)
        else:
            cm = confusion_matrix(y_true, y_pred)
            tick_labels = (
                [f"{label}" for label in class_labels] if class_labels else ["0", "1"]
            )

        # Optional normalization; cm keeps the raw counts for cell text
        if normalize is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                if normalize == "true":
                    cm_show = cm / cm.sum(axis=1, keepdims=True)
                elif normalize == "pred":
                    cm_show = cm / cm.sum(axis=0, keepdims=True)
                else:
                    cm_show = cm / cm.sum()
            cm_show = np.nan_to_num(cm_show)  # empty rows/columns -> 0
        else:
            cm_show = cm

        # Create confusion matrix DataFrame
        conf_matrix_df = pd.DataFrame(
            cm_show,
            index=[f"Actual {label}" for label in tick_labels],
            columns=[f"Predicted {label}" for label in tick_labels],
        )

        cm_dfs[name] = conf_matrix_df

        print(f"Confusion Matrix for {name}: \n")
        print(f"{conf_matrix_df.round(3) if normalize else conf_matrix_df}\n")
        if class_report:
            print(f"Classification Report for {name}: \n")
            print(classification_report(y_true, y_pred))

        # Plot the confusion matrix
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm_show, display_labels=tick_labels
        )
        _plot_kw = {"cmap": cmap}
        if "colorbar" in disp.plot.__code__.co_varnames:
            _plot_kw["colorbar"] = show_colorbar
        if normalize is not None and "im_kw" in disp.plot.__code__.co_varnames:
            _plot_kw["im_kw"] = {"vmin": 0, "vmax": 1}  # comparable across panels
        if subplots:
            disp.plot(ax=ax, **_plot_kw)
        else:
            if _user_ax is not None:
                ax = _user_ax
                _created_fig = False
            else:
                _, ax = plt.subplots(figsize=figsize)
                _created_fig = True
            disp.plot(ax=ax, **_plot_kw)

        # Ensure text annotations are not duplicated
        if hasattr(disp, "text_") and disp.text_ is not None:
            unique_texts = set()
            for text_obj in disp.text_.ravel():
                text_value = text_obj.get_text()
                if text_value in unique_texts:
                    text_obj.set_text("")  # Clear duplicate text
                else:
                    unique_texts.add(text_value)

        for i in range(disp.text_.shape[0]):
            for j in range(disp.text_.shape[1]):
                if cell_values == "both":
                    # proportion with the raw count beneath it
                    disp.text_[i, j].set_text(f"{cm_show[i, j]:.2f}\n({cm[i, j]:,})")
                elif cell_values == "proportion":
                    disp.text_[i, j].set_text(f"{cm_show[i, j]:.2f}")
                else:
                    disp.text_[i, j].set_text(f"{cm[i, j]:,}")

        # **Forcefully Remove the Colorbar If It Exists**
        if not show_colorbar:
            # Locate colorbar within the figure and remove it
            for cb in ax.figure.get_axes():
                if isinstance(cb, mcolorbar.Colorbar):
                    cb.remove()

            # Additional safeguard: clear colorbar from the ConfusionMatrixDisplay
            if hasattr(disp, "im_") and disp.im_ is not None:
                if hasattr(disp.im_, "colorbar") and disp.im_.colorbar is not None:
                    try:
                        disp.im_.colorbar.remove()
                    except Exception as e:
                        print(f"Warning: Failed to remove colorbar: {e}")

        _norm_note = {
            None: "",
            "true": " (row-normalized)",
            "pred": " (column-normalized)",
            "all": " (normalized)",
        }[normalize]
        apply_plot_title(
            title,
            default_title=(
                f"Confusion Matrix: {name}{_norm_note}"
                if is_mc
                else f"Confusion Matrix: {name} (Threshold = {threshold:.2f})"
                f"{_norm_note}"
            ),
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=ax,
        )

        # Adjust font sizes for axis labels and tick labels
        ax.xaxis.label.set_size(label_fontsize)
        ax.yaxis.label.set_size(label_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)

        # Rotate predicted-class labels so long names do not collide
        _rot = xtick_rotation if xtick_rotation is not None else (45 if is_mc else 0)
        if _rot:
            plt.setp(
                ax.get_xticklabels(),
                rotation=_rot,
                ha="right",
                rotation_mode="anchor",
            )

        # Adjust the font size for the numeric values directly
        if disp.text_ is not None:
            for text in disp.text_.ravel():
                text.set_fontsize(inner_fontsize)  # Apply inner_fontsize here

        # Add labels (TN, FP, FN, TP) only if `labels` is True; binary only
        if labels and not is_mc:
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    label_text = (
                        "TN"
                        if i == 0 and j == 0
                        else (
                            "FP"
                            if i == 0 and j == 1
                            else "FN" if i == 1 and j == 0 else "TP"
                        )
                    )
                    rgba_color = disp.im_.cmap(disp.im_.norm(cm_show[i, j]))
                    luminance = (
                        0.2126 * rgba_color[0]
                        + 0.7152 * rgba_color[1]
                        + 0.0722 * rgba_color[2]
                    )
                    ax.text(
                        j,
                        i - 0.3,  # Slight offset above numeric value
                        label_text,
                        ha="center",
                        va="center",
                        fontsize=inner_fontsize,
                        color="white" if luminance < 0.5 else "black",
                    )

        # Border the diagonal (correct-prediction) cells
        if highlight_diagonal:
            from matplotlib.patches import Rectangle

            _diag_style = {"edgecolor": "black", "linewidth": 2}
            _diag_style.update(diagonal_kwgs or {})
            for k in range(cm.shape[0]):
                ax.add_patch(
                    Rectangle(
                        (k - 0.48, k - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        clip_on=False,
                        zorder=3,
                        **_diag_style,
                    )
                )

        if not subplots:
            if _created_fig:
                save_plot_images(
                    f"confusion_matrix_{name}",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()

    if subplots:
        for ax in axes[len(model) :]:
            ax.axis("off")
        plt.tight_layout()
        save_plot_images(
            "confusion_matrix_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()

    if return_df:
        return cm_dfs


################################################################################
##################### ROC AUC and Precision Recall Curves ######################
################################################################################


def show_roc_curve(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    xlabel="False Positive Rate",
    ylabel="True Positive Rate",
    model_title=None,
    decimal_places=2,
    overlay=False,
    title=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    text_wrap=None,
    curve_kwgs=None,
    linestyle_kwgs=None,
    subplots=False,
    n_rows=None,
    n_cols=2,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    gridlines=True,
    group_category=None,
    delong=None,
    hanley_mcneil=None,
    show_operating_point=False,
    operating_point_method="youden",
    operating_point_kwgs=None,
    legend_loc="lower right",
    ax=None,
    class_labels=None,
    show_class_counts=True,
):
    """
    Plot Receiver Operating Characteristic (ROC) curves for models or pipelines
    with optional styling, subplot layout, and grouping by categories, including
    class counts in the legend.

    Parameters:
    - model: estimator or list of estimators
        A single model or a list of models/pipelines to plot ROC curves for.
        The model(s) must implement either `predict_proba()` or
        `decision_function()`.
    - X: array-like
        Feature data for prediction, typically a pandas DataFrame or NumPy array.
    - y_prob (array-like or list of array-like, optional): Predicted probabilities.
      Can be provided instead of model and X.
    - y: array-like
        True binary labels for evaluation,(e.g., a pandas Series or NumPy array).
    - model_title: str or list of str, optional
        Title or list of titles for the models. If a single string is provided,
        it is automatically converted to a one-element list. If None, defaults to
        "Model 1", "Model 2", etc. Required when using a nested dictionary for
        `curve_kwgs`.
    - xlabel: str, optional
        Label for the x-axis (default: "False Positive Rate").
    - ylabel: str, optional
        Label for the y-axis (default: "True Positive Rate").
    - decimal_places: int, optional
        Number of decimal places to round AUC values in the legend and print
        output (default: 2).
    - overlay: bool, optional
        Whether to overlay multiple models on a single plot (default: False).
    - title: str, optional
        Custom title for the plot when `overlay=True` or per-model title when
        `subplots=True`. If None, uses a default title; if "", disables the title.
    - save_plot: bool, optional
        Whether to save the plot to the specified paths (default: False).
    - image_path_png: str, optional
        Path to save the plot as a PNG image.
    - image_path_svg: str, optional
        Path to save the plot as an SVG image.
    - image_filename: str, optional
        Custom filename for saved image. When provided, saving is triggered
        regardless of `save_plot`.
    - text_wrap: int, optional
        Maximum width for wrapping titles if they are too long (default: None).
    - curve_kwgs: list or dict, optional
        Styling for individual model curves. If `model_title` is specified as a
        list, `curve_kwgs` must be a nested dictionary with model titles as keys
        and their respective style dictionaries (e.g., {'color': 'red',
        'linestyle': '--'}) as values. Otherwise, `curve_kwgs` must be a list of
        style dictionaries corresponding to the models.
    - linestyle_kwgs: dict, optional
        Styling for the random guess diagonal line (default: {'color': 'gray',
        'linestyle': '--', 'linewidth': 2}).
    - subplots: bool, optional
        Whether to organize plots in a subplot layout (default: False). Cannot be
        True if `overlay=True`.
    - n_rows: int, optional
        Number of rows in the subplot layout. If not specified, calculated
        automatically based on the number of models and `n_cols`.
    - n_cols: int, optional
        Number of columns in the subplot layout (default: 2).
    - figsize: tuple, optional
        Custom figure size (width, height) for the plot(s) (default: None, uses
        (8, 6) for overlay or calculated size for subplots).
    - label_fontsize: int, optional
        Font size for titles and axis labels (default: 12).
    - tick_fontsize: int, optional
        Font size for tick labels and legend (default: 10).
    - gridlines: bool, optional
        Whether to display grid lines on the plot (default: True).
    - group_category: array-like, optional
        Categorical data (e.g., pandas Series or NumPy array) to group ROC curves
        by unique values. Cannot be used with `subplots=True` or `overlay=True`.
        If provided, separate ROC curves are plotted for each group, with AUC
        and class counts (Total, Pos, Neg) shown in the legend.
    - delong: tuple or list of array-like, optional
        Two predicted probability arrays (e.g., [y_prob_model1, y_prob_model2])
        to run the exact DeLong test (delong_roc_test) comparing two correlated
        ROC AUCs. It accounts for the correlation between the two AUCs, since
        they are computed on the same samples, and reports whether the
        difference in AUC is statistically significant. Cannot be used when
        `group_category` is specified, since AUCs are computed on separate
        subsets of patients.
    - hanley_mcneil: tuple or list of array-like, optional
        Same as `delong`, but runs the Hanley & McNeil parametric approximation
        (hanley_mcneil_auc_test) instead of the exact test. Cheaper and
        conservative; prefer `delong` for reported results. Cannot be used when
        `group_category` is specified.
    - legend_loc: str, optional
        Location for the legend. Standard matplotlib locations like 'lower right',
        'upper left', etc., or 'bottom' to place legend below the plot
        (default: 'lower right').
    - class_labels (list of str, optional): For multiclass models. Names for
      the model's classes in `classes_` order (position i names encoded
      class i). `y` may hold these names or the encoded labels. Legends use
      the names, and no label-mapping warning is raised.
    - show_class_counts (bool, default=True): For multiclass models, append
      each class's one-vs-rest support (count and prevalence in `y`) to its
      legend entry.

    Multiclass:
        Detected automatically: a 2D `y_prob` with more than two columns, or
        more than two classes in `y` when `model` and `X` are given. Single
        and subplot modes draw one one-vs-rest ROC curve per class with its
        AUC and, when `show_class_counts=True`, its count and prevalence; a
        model-level `color` in `curve_kwgs` is not applied so classes stay
        distinguishable. Overlay mode draws each model's macro-average
        curve, labeled with the macro AUC (the mean of the per-class AUCs).
        `group_category`, `delong`, `hanley_mcneil`, and `show_operating_point`
        apply to binary models only.

    Raises:
        - ValueError: If `subplots=True` and `overlay=True` are both set, if
          `subplots=True` and `group_category` is provided, if `overlay=True`
          and `group_category` is provided, or if `overlay=True` and only one
          model is provided.
        - ValueError: If `delong` or `hanley_mcneil` is provided while
          `group_category` is specified, since AUCs from different groups cannot
          be compared using these tests.
        - ValueError: If a binary-only option is used with a multiclass model.
    """

    # Validate and normalize inputs
    model, y_probs, _ = validate_and_normalize_inputs(model, X, y_prob)

    if overlay and subplots:
        raise ValueError("`subplots` cannot be set to True when `overlay` is True.")

    if subplots and group_category is not None:
        raise ValueError(
            f"`subplots` cannot be set to True when `group_category` is provided. "
            f"When selecting `group_category`, make sure `subplots` and `overlay` "
            f"are set to `False`."
        )

    if overlay and len(model) == 1:
        raise ValueError(
            f"Cannot use `overlay=True` with only one model. "
            f"Use `overlay=False` to plot a single model, or provide multiple "
            f"models for overlay."
        )

    if overlay and group_category is not None:
        raise ValueError(
            f"`overlay` cannot be set to True when `group_category` is "
            f"provided. When selecting `group_category`, make sure `subplots` and "
            f"`overlay` are set to `False`."
        )

    if (delong is not None or hanley_mcneil is not None) and group_category is not None:
        raise ValueError(
            "Cannot run DeLong or Hanley & McNeil AUC comparison when "
            "`group_category` is specified, because AUCs are computed on "
            "separate subsets of patients."
        )

    # Normalize model_title input
    model_title = normalize_model_titles(model_title, len(model))

    # Normalize curve_kwgs input
    curve_styles = normalize_curve_styles(curve_kwgs, model_title, len(model))

    linestyle_kwgs = linestyle_kwgs or {
        "color": "gray",
        "linestyle": "--",
        "linewidth": 2,
    }

    if overlay:
        if ax is not None:
            _overlay_ax = ax
            _created_fig = False
        else:
            fig, _overlay_ax = plt.subplots(figsize=figsize or (8, 6))
            _created_fig = True

    if subplots and not overlay:
        _, axes = setup_subplots(
            num_models=len(model), n_cols=n_cols, n_rows=n_rows, figsize=figsize
        )

    _ax_param = (
        ax  # preserve caller's ax so each default-mode model gets its own figure
    )
    for idx, (mod, name, curve_style) in enumerate(
        zip(model, model_title, curve_styles)
    ):
        # Multiclass: one-vs-rest curve per class, or a macro-average curve
        # per model in overlay mode.
        is_mc = (
            _is_multiclass_input(y_prob=y_probs[idx])
            if X is None
            else _is_multiclass_model(mod, y)
        )
        if is_mc:
            if group_category is not None:
                raise ValueError(
                    "`group_category` is not supported for multiclass models."
                )
            if delong is not None or hanley_mcneil is not None:
                raise ValueError(
                    "DeLong and Hanley & McNeil comparisons apply to binary "
                    "models only."
                )
            if show_operating_point:
                raise ValueError(
                    "`show_operating_point` applies to binary models only."
                )
            classes = None
            if X is None:
                y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
                y_prob_curr = np.asarray(y_probs[idx])
            else:
                y_true = y
                y_prob_curr, classes = get_multiclass_proba(mod, X)
            classes, y_true = _resolve_classes(
                classes, y_true, np.shape(y_prob_curr)[1], class_labels
            )

            curves = _ovr_curves(y_true, y_prob_curr, classes, kind="roc")
            macro_auc = np.mean([v[2] for v in curves.values()])
            for c, (_, _, c_auc) in curves.items():
                print(f"AUC for {c} vs rest ({name}): {c_auc:.{decimal_places}f}")
            print(f"Macro AUC for {name}: {macro_auc:.{decimal_places}f}")

            if overlay:
                fx, fy = _macro_average_curve(curves)
                _overlay_ax.plot(
                    fx,
                    fy,
                    label=f"{name} (macro AUC = {macro_auc:.{decimal_places}f})",
                    **curve_style,
                )
                continue

            if subplots:
                ax = axes[idx]
                _created_fig = False
            elif _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False

            # one color per class, so a model-level color is not applied
            class_style = {
                k: v for k, v in curve_style.items() if k not in ("color", "label")
            }
            y_true_arr = np.asarray(y_true).ravel()
            for c, (c_fpr, c_tpr, c_auc) in curves.items():
                parts = [f"AUC = {c_auc:.{decimal_places}f}"]
                if show_class_counts:
                    parts.append(_class_support(y_true_arr, c))
                ax.plot(
                    c_fpr,
                    c_tpr,
                    label=f"{c} vs rest ({'; '.join(parts)})",
                    **class_style,
                )
            ax.plot([0, 1], [0, 1], label="Random Guess", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"ROC Curve: {name} (one-vs-rest)",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
            if _created_fig:
                save_plot_images(
                    f"{name.lower().replace(' ', '_')}_roc_auc",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()
            continue

        # use y_prob_curr to avoid clobbering the function-level y_prob param.
        if X is None:
            y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
            y_prob_curr = y_probs[idx]
        else:
            y_true, y_prob_curr, _, _ = get_predictions(
                mod,
                X,
                y,
                None,
                None,
                None,
            )

        # renamed idx --> grp_mask to avoid shadowing the enumerate
        # counter; prints are now per-group inside the loop rather than a single
        # unconditional statement that printed only the last group's AUC.
        if group_category is not None:
            fpr = {}
            tpr = {}
            auc_str = {}
            counts = {}
            grp_label, grp_masks = _prepare_group_category(
                group_category, y_true, name
            )
            y_arr = np.asarray(y_true)
            p_arr = np.asarray(y_prob_curr)
            for gr, grp_mask in grp_masks:
                y_grp = y_arr[grp_mask]
                p_grp = p_arr[grp_mask]
                n_total = int(grp_mask.sum())
                if np.unique(y_grp).size < 2:
                    _single_class_group_warning(gr, name, n_total, "AUC")
                    continue
                n_pos = int((y_grp == 1).sum())
                counts[gr] = [n_total, n_pos, n_total - n_pos]
                fpr[gr], tpr[gr], _ = roc_curve(y_grp, p_grp)
                roc_auc = roc_auc_score(y_grp, p_grp)
                auc_str[gr] = f"{roc_auc:.{decimal_places}f}"
                print(f"AUC for {gr} ({name}): {auc_str[gr]}")
            if not counts:
                raise ValueError(
                    f"No group in `group_category` has both classes present "
                    f"({name}); cannot plot grouped ROC curves."
                )

        else:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob_curr)
            roc_auc = roc_auc_score(y_true, y_prob_curr)
            auc_str = f"{roc_auc:.{decimal_places}f}"
            print(f"AUC for {name}: {auc_str}")

            if show_operating_point:
                if operating_point_method == "youden":
                    scores = tpr - fpr
                    idx_opt = np.argmax(scores)
                elif operating_point_method == "closest_topleft":
                    idx_opt = np.argmin((1 - tpr) ** 2 + fpr**2)
                else:
                    raise ValueError(
                        "operating_point_method must be 'youden' or 'closest_topleft'"
                    )

                op_fpr = fpr[idx_opt]
                op_tpr = tpr[idx_opt]
                op_thresh = thresholds[idx_opt]

                op_label = f"Op: {op_thresh:.{decimal_places}f} at ({op_fpr:.{decimal_places}f}, {op_tpr:.{decimal_places}f})"

        # Optional AUC comparison between two probability arrays (idx == 0 only).
        for _label, _arrays, _test_fn, _errname in (
            ("delong", delong, delong_roc_test, "DeLong test"),
            (
                "hanley_mcneil",
                hanley_mcneil,
                hanley_mcneil_auc_test,
                "Hanley & McNeil AUC comparison",
            ),
        ):
            if _arrays is not None and idx == 0:
                try:
                    if not isinstance(_arrays, (tuple, list)) or len(_arrays) != 2:
                        raise ValueError(
                            f"`{_label}` must be a tuple or list containing two y_prob arrays."
                        )
                    y_prob_1, y_prob_2 = _arrays
                    if model_title is not None and len(model_title) >= 2:
                        name1, name2 = model_title[0], model_title[1]
                    else:
                        name1, name2 = "Model 1", "Model 2"
                    _test_fn(
                        y_true,
                        y_prob_1,
                        y_prob_2,
                        model_names=(name1, name2),
                        return_values=True,
                        verbose=True,
                    )
                except Exception as e:
                    print(f"Error running {_errname}: {e}")

        if overlay:
            (line,) = _overlay_ax.plot(
                fpr,
                tpr,
                **curve_style,
            )

            if show_operating_point:
                point_kwgs = operating_point_kwgs or {
                    "s": 80,
                    "marker": "o",
                    "facecolor": "red",
                    "edgecolor": "black",
                }

                scatter = _overlay_ax.scatter(
                    op_fpr,
                    op_tpr,
                    zorder=10,
                    **point_kwgs,
                )

                combined_handle = (
                    line,
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor="red",
                        markeredgecolor="black",
                        markersize=8,
                        linestyle="None",
                    ),
                )
                line.set_label(f"{name} (AUC = {auc_str}, {op_label})")
            else:
                line.set_label(f"{name} (AUC = {auc_str})")

        elif subplots:
            ax = axes[idx]
            if group_category is not None:
                for gr in counts:
                    ax.plot(
                        fpr[gr],
                        tpr[gr],
                        label=f"AUC for {gr} = {auc_str[gr]}, "
                        f"Count: {counts[gr][0]:,}, "
                        f"Pos: {counts[gr][1]:,}, "
                        f"Neg: {counts[gr][2]:,}",
                        **curve_style,
                    )
            else:
                ax.plot(fpr, tpr, label=f"AUC = {auc_str}", **curve_style)
                if show_operating_point:
                    point_kwgs = operating_point_kwgs or {
                        "s": 80,
                        "marker": "o",
                        "facecolor": "white",
                        "edgecolor": "black",
                    }

                    ax.scatter(
                        op_fpr,
                        op_tpr,
                        label=op_label,
                        zorder=10,
                        **point_kwgs,
                    )

            ax.plot([0, 1], [0, 1], label="Random Guess", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"ROC Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            if group_category is not None:
                apply_legend("bottom", fontsize=tick_fontsize, ax=ax, ncol=1)
            else:
                handles, labels = ax.get_legend_handles_labels()

                ordered_labels = []
                for l in labels:
                    if "AUC" in l:
                        ordered_labels.append(l)
                for l in labels:
                    if "Random Guess" in l:
                        ordered_labels.append(l)
                for l in labels:
                    if "Op:" in l:
                        ordered_labels.append(l)

                ordered_handles = [handles[labels.index(l)] for l in ordered_labels]
                apply_legend(
                    legend_loc,
                    fontsize=tick_fontsize,
                    ax=ax,
                    handles=ordered_handles,
                    labels=ordered_labels,
                )
            apply_gridlines(ax, gridlines)
        else:
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False
            if group_category is not None:
                for gr in counts:
                    ax.plot(
                        fpr[gr],
                        tpr[gr],
                        label=f"AUC for {gr} = {auc_str[gr]}, "
                        f"Count: {counts[gr][0]:,}, "
                        f"Pos: {counts[gr][1]:,}, "
                        f"Neg: {counts[gr][2]:,}",
                        **curve_style,
                    )

            else:
                ax.plot(fpr, tpr, label=f"AUC = {auc_str}", **curve_style)
                if show_operating_point:
                    point_kwgs = operating_point_kwgs or {
                        "s": 80,
                        "marker": "o",
                        "facecolor": "white",
                        "edgecolor": "black",
                    }
                    ax.scatter(
                        op_fpr,
                        op_tpr,
                        label=op_label,
                        zorder=10,
                        **point_kwgs,
                    )
            ax.plot([0, 1], [0, 1], label="Random Guess", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"ROC Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )

            if group_category is not None:
                apply_legend("bottom", fontsize=tick_fontsize, ncol=1, ax=ax)
            else:
                handles, labels = ax.get_legend_handles_labels()

                ordered_labels = []
                for l in labels:
                    if "AUC" in l:
                        ordered_labels.append(l)
                for l in labels:
                    if "Random Guess" in l:
                        ordered_labels.append(l)
                for l in labels:
                    if "Op:" in l:
                        ordered_labels.append(l)

                ordered_handles = [handles[labels.index(l)] for l in ordered_labels]
                apply_legend(
                    legend_loc,
                    fontsize=tick_fontsize,
                    handles=ordered_handles,
                    labels=ordered_labels,
                    ax=ax,
                )
            apply_gridlines(ax, gridlines)
            name_clean = name.lower().replace(" ", "_")
            if _created_fig:
                if group_category is not None:
                    save_plot_images(
                        f"{name_clean}_{grp_label}_roc_auc",
                        save_plot,
                        image_path_png,
                        image_path_svg,
                        image_filename=image_filename,
                    )
                else:
                    save_plot_images(
                        f"{name_clean}_roc_auc",
                        save_plot,
                        image_path_png,
                        image_path_svg,
                        image_filename=image_filename,
                    )
                plt.show()

    if overlay:
        _overlay_ax.plot([0, 1], [0, 1], label="Random Guess", **linestyle_kwgs)
        _overlay_ax.set_xlabel(xlabel, fontsize=label_fontsize)
        _overlay_ax.set_ylabel(ylabel, fontsize=label_fontsize)
        _overlay_ax.tick_params(axis="both", labelsize=tick_fontsize)
        apply_plot_title(
            title,
            default_title="ROC Curves: Overlay",
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=_overlay_ax,
        )

        if group_category is not None:
            apply_legend("bottom", fontsize=tick_fontsize, ncol=1, ax=_overlay_ax)
        else:
            handles, labels = _overlay_ax.get_legend_handles_labels()

            ordered_labels = []
            for l in labels:
                if "AUC" in l:
                    ordered_labels.append(l)
            for l in labels:
                if "Random Guess" in l:
                    ordered_labels.append(l)
            for l in labels:
                if "Op:" in l:
                    ordered_labels.append(l)

            ordered_handles = [handles[labels.index(l)] for l in ordered_labels]
            apply_legend(
                legend_loc,
                fontsize=tick_fontsize,
                handles=ordered_handles,
                labels=ordered_labels,
                ax=_overlay_ax,
            )
        apply_gridlines(_overlay_ax, gridlines)
        if _created_fig:
            save_plot_images(
                "roc_auc_overlay_plot",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    elif subplots:
        for ax in axes[len(model) :]:
            ax.axis("off")
        plt.tight_layout()
        save_plot_images(
            "roc_auc_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()


def show_pr_curve(
    model=None,
    X=None,
    y=None,
    y_prob=None,
    xlabel="Recall",
    ylabel="Precision",
    model_title=None,
    decimal_places=2,
    overlay=False,
    title=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    text_wrap=None,
    curve_kwgs=None,
    subplots=False,
    n_cols=2,
    n_rows=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    gridlines=True,
    group_category=None,
    legend_metric="ap",
    legend_loc="lower left",
    ax=None,
    class_labels=None,
    show_class_counts=True,
    show_prevalence_baseline=True,
):
    """
    Plot Precision-Recall (PR) curves for models or pipelines with optional
    styling, subplot grid layout, and grouping by categories, including class
    counts and selected legend metrics.

    Parameters:
    - model: estimator or list of estimators
        A single model or a list of models/pipelines to plot PR curves for.
        The model(s) must implement either `predict_proba()` or
        `decision_function()`.
    - X: array-like
        Feature data for prediction, typically a pandas DataFrame or NumPy array.
    - y_prob (array-like or list of array-like, optional): Predicted probabilities.
      Can be provided instead of model and X.
    - y: array-like
        True binary labels for evaluation (e.g., a pandas Series or NumPy array).
    - group_category: array-like, optional
        Categorical data (e.g., pandas Series or NumPy array) to group PR curves
        by unique values. If provided, plots separate PR curves for each group
        with metric values and class counts (Total, Pos, Neg) in the legend.
    - model_title: str or list of str, optional
        Title or list of titles for the models. If a single string is provided,
        it is automatically converted to a one-element list. If None, defaults to
        "Model 1", "Model 2", etc. Required when using a nested dictionary for
        `curve_kwgs`.
    - xlabel: str, optional
        Label for the x-axis. Defaults to "Recall".
    - ylabel: str, optional
        Label for the y-axis. Defaults to "Precision".
    - decimal_places: int, optional
        Number of decimal places to display in the legend. Defaults to 3.
    - overlay: bool, optional
        Whether to overlay multiple models on a single plot. Defaults to False.
    - title: str, optional
        Custom title for the plot. If None, a default title is used.
        If "", the title is omitted.
    - save_plot: bool, optional
        Whether to save the plot(s) to file. Defaults to False.
    - image_path_png: str, optional
        File path to save the plot(s) as PNG.
    - image_path_svg: str, optional
        File path to save the plot(s) as SVG.
    - image_filename: str, optional
        Custom filename for saved image. When provided, saving is triggered
        regardless of `save_plot`.
    - text_wrap: int, optional
        Maximum width (in characters) to wrap long titles. If None, no wrapping.
    - curve_kwgs: list or dict, optional
        Styling for PR curves. Can be a list of dicts or a nested dict
        keyed by model title.
    - subplots: bool, optional
        Whether to organize the PR plots in a subplot grid layout. Cannot be
        used with `overlay=True` or `group_category`.
    - n_rows: int, optional
        Number of rows in the subplot layout. If not specified, calculated
        automatically.
    - n_cols: int, optional
        Number of columns in the subplot layout. Defaults to 2.
    - figsize: tuple, optional
        Figure size in inches (width, height). Defaults to (8, 6).
    - label_fontsize: int, optional
        Font size for axis labels and titles. Defaults to 12.
    - tick_fontsize: int, optional
        Font size for tick labels and legend text. Defaults to 10.
    - gridlines: bool, optional
        Whether to display grid lines on plots. Defaults to True.
    - legend_metric: str, optional
        Metric to show in the legend: either "ap" (Average Precision, default)
        or "aucpr" (area under the PR curve).
    - legend_loc: str, optional
        Location for the legend. Standard matplotlib locations like 'lower left',
        'upper right', etc., or 'bottom' to place legend below the plot
        (default: 'lower left').
    - class_labels (list of str, optional): For multiclass models. Names for
      the model's classes in `classes_` order (position i names encoded
      class i). `y` may hold these names or the encoded labels. Legends use
      the names, and no label-mapping warning is raised.
    - show_class_counts (bool, default=True): For multiclass models, append
      each class's one-vs-rest support (count and prevalence in `y`) to its
      legend entry.
    - show_prevalence_baseline (bool, default=True): For multiclass models,
      draw each class's no-skill baseline (its prevalence in `y`) as a dotted
      horizontal line in the class's color.

    Raises:
    - ValueError:
        - If `subplots=True` and `overlay=True` are both set.
        - If `group_category` is used with `subplots=True` or `overlay=True`.
        - If `legend_metric` is not one of {"ap", "aucpr"}.
        - If `group_category` is used with a multiclass model.
    - TypeError:
        - If `model_title` is not a string, list of strings, or None.

    Multiclass:
        Detected automatically: a 2D `y_prob` with more than two columns, or
        more than two classes in `y` when `model` and `X` are given. Single
        and subplot modes draw one one-vs-rest PR curve per class with its
        `legend_metric` and, when `show_class_counts=True`, its count and
        prevalence; a model-level `color` in `curve_kwgs` is not applied so
        classes stay distinguishable. Each class's no-skill baseline is drawn
        at its prevalence when `show_prevalence_baseline=True`. Overlay mode
        draws each model's macro-average curve (precision averaged over a
        common recall grid), labeled with the mean of the per-class AP or
        AUCPR.
    """

    # Validate and normalize inputs
    model, y_probs, _ = validate_and_normalize_inputs(model, X, y_prob)

    # Validate legend_metric
    valid_metrics = ["ap", "aucpr"]
    if legend_metric not in valid_metrics:
        raise ValueError(
            f"`legend_metric` must be one of {valid_metrics}, got {legend_metric}"
        )

    if overlay and subplots:
        raise ValueError("`subplots` cannot be set to True when `overlay` is True.")

    if subplots and group_category is not None:
        raise ValueError(
            f"`subplots` cannot be set to True when `group_category` is provided. "
            f"When selecting `group_category`, make sure `subplots` and `overlay` "
            f"are set to `False`."
        )

    if overlay and group_category is not None:
        raise ValueError(
            f"`overlay` cannot be set to True when `group_category` is "
            f"provided. When selecting `group_category`, make sure `subplots` and "
            f"`overlay` are set to `False`."
        )

    # Normalize model_title input
    model_title = normalize_model_titles(model_title, len(model))

    # Normalize curve_kwgs input
    curve_styles = normalize_curve_styles(curve_kwgs, model_title, len(model))

    if overlay:
        if ax is not None:
            _overlay_ax = ax
            _created_fig = False
        else:
            fig, _overlay_ax = plt.subplots(figsize=figsize or (8, 6))
            _created_fig = True

    if subplots and not overlay:
        _, axes = setup_subplots(len(model), n_cols, n_rows, figsize)

    _ax_param = (
        ax  # preserve caller's ax so each default-mode model gets its own figure
    )
    for idx, (mod, name, curve_style) in enumerate(
        zip(model, model_title, curve_styles)
    ):
        # Multiclass: one-vs-rest curve per class, or a macro-average curve
        # per model in overlay mode.
        is_mc = (
            _is_multiclass_input(y_prob=y_probs[idx])
            if X is None
            else _is_multiclass_model(mod, y)
        )
        if is_mc:
            if group_category is not None:
                raise ValueError(
                    "`group_category` is not supported for multiclass models."
                )
            classes = None
            if X is None:
                y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
                y_prob_curr = np.asarray(y_probs[idx])
            else:
                y_true = y
                y_prob_curr, classes = get_multiclass_proba(mod, X)
            classes, y_true = _resolve_classes(
                classes, y_true, np.shape(y_prob_curr)[1], class_labels
            )

            curves = _ovr_curves(y_true, y_prob_curr, classes, kind="pr")
            metric_label = "AP" if legend_metric == "ap" else "AUCPR"
            score_pos = 2 if legend_metric == "ap" else 3
            macro_score = np.mean([v[score_pos] for v in curves.values()])
            for c, vals in curves.items():
                print(
                    f"{metric_label} for {c} vs rest ({name}): "
                    f"{vals[score_pos]:.{decimal_places}f}"
                )
            print(f"Macro {metric_label} for {name}: {macro_score:.{decimal_places}f}")

            if overlay:
                fx, fy = _macro_average_curve(curves)
                _overlay_ax.plot(
                    fx,
                    fy,
                    label=(
                        f"{name} (macro {metric_label} = "
                        f"{macro_score:.{decimal_places}f})"
                    ),
                    **curve_style,
                )
                continue

            if subplots:
                ax = axes[idx]
                _created_fig = False
            elif _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False

            # one color per class, so a model-level color is not applied
            class_style = {
                k: v for k, v in curve_style.items() if k not in ("color", "label")
            }
            y_true_arr = np.asarray(y_true).ravel()
            for c, vals in curves.items():
                parts = [f"{metric_label} = {vals[score_pos]:.{decimal_places}f}"]
                if show_class_counts:
                    parts.append(_class_support(y_true_arr, c))
                (line,) = ax.plot(
                    vals[0],
                    vals[1],
                    label=f"{c} vs rest ({'; '.join(parts)})",
                    **class_style,
                )
                # no-skill baseline for this class: precision equals prevalence
                if show_prevalence_baseline:
                    ax.axhline(
                        np.mean(y_true_arr == c),
                        color=line.get_color(),
                        linestyle=":",
                        linewidth=1,
                        alpha=0.8,
                    )
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"PR Curve: {name} (one-vs-rest)",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
            if _created_fig:
                save_plot_images(
                    f"{name.lower().replace(' ', '_')}_precision_recall",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()
            continue

        # use y_prob_curr to avoid clobbering the function-level y_prob param.
        if X is None:
            y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
            y_prob_curr = y_probs[idx]
        else:
            y_true, y_prob_curr, _, _ = get_predictions(
                mod,
                X,
                y,
                None,
                None,
                None,
            )

        counts = {}
        # renamed idx --> grp_mask to avoid shadowing the enumerate
        # counter; prints are now per-group inside the loop rather than a single
        # unconditional statement that only printed the last group's metric.
        if group_category is not None:
            precision = {}
            recall = {}
            ap_str = {}
            aucpr_str = {}
            grp_label, grp_masks = _prepare_group_category(
                group_category, y_true, name
            )
            y_arr = np.asarray(y_true)
            p_arr = np.asarray(y_prob_curr)
            for gr, grp_mask in grp_masks:
                y_grp = y_arr[grp_mask]
                p_grp = p_arr[grp_mask]
                n_total = int(grp_mask.sum())
                if np.unique(y_grp).size < 2:
                    _single_class_group_warning(
                        gr, name, n_total, "the precision-recall curve"
                    )
                    continue
                n_pos = int((y_grp == 1).sum())
                counts[gr] = [n_total, n_pos, n_total - n_pos]
                precision[gr], recall[gr], _ = precision_recall_curve(y_grp, p_grp)
                avg_precision = average_precision_score(y_grp, p_grp)
                auc_val = auc(recall[gr], precision[gr])
                ap_str[gr] = f"{avg_precision:.{decimal_places}f}"
                aucpr_str[gr] = f"{auc_val:.{decimal_places}f}"
                if legend_metric == "aucpr":
                    print(f"AUCPR for {gr} ({name}): {aucpr_str[gr]}")
                else:
                    print(f"Average Precision for {gr} ({name}): {ap_str[gr]}")
            if not counts:
                raise ValueError(
                    f"No group in `group_category` has both classes present "
                    f"({name}); cannot plot grouped PR curves."
                )

        else:
            precision, recall, _ = precision_recall_curve(y_true, y_prob_curr)
            avg_precision = average_precision_score(y_true, y_prob_curr)
            auc_val = auc(recall, precision)
            ap_str = f"{avg_precision:.{decimal_places}f}"
            aucpr_str = f"{auc_val:.{decimal_places}f}"
            if legend_metric == "aucpr":
                print(f"AUCPR for {name}: {aucpr_str}")
            else:
                print(f"Average Precision for {name}: {ap_str}")

        # Determine the metric label and value based on legend_metric
        metric_label = "AP" if legend_metric == "ap" else "AUCPR"
        metric_str = ap_str if legend_metric == "ap" else aucpr_str

        if overlay:
            _overlay_ax.plot(
                recall,
                precision,
                label=f"{name} ({metric_label} = {metric_str})",
                **curve_style,
            )

        elif subplots:
            ax = axes[idx]
            if group_category is not None:
                for gr in counts:
                    ax.plot(
                        recall[gr],
                        precision[gr],
                        label=f"{metric_label} for {gr} = {metric_str[gr]}, "
                        f"Count: {counts[gr][0]:,}, "
                        f"Pos: {counts[gr][1]:,}, Neg: {counts[gr][2]:,}",
                        **curve_style,
                    )
            else:
                ax.plot(
                    recall,
                    precision,
                    label=f"{metric_label} = {metric_str}",
                    **curve_style,
                )

            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"PR Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )

            if group_category is not None:
                apply_legend("bottom", fontsize=tick_fontsize, ax=ax, ncol=1)
            else:
                apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)

        else:
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False
            if group_category is not None:
                for gr in counts:
                    ax.plot(
                        recall[gr],
                        precision[gr],
                        label=f"{metric_label} for {gr} = {metric_str[gr]}, "
                        f"Count: {counts[gr][0]:,}, "
                        f"Pos: {counts[gr][1]:,}, Neg: {counts[gr][2]:,}",
                        **curve_style,
                    )
            else:
                ax.plot(
                    recall,
                    precision,
                    label=f"{metric_label} = {metric_str}",
                    **curve_style,
                )

            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"PR Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )

            if group_category is not None:
                apply_legend("bottom", fontsize=tick_fontsize, ncol=1, ax=ax)
            else:
                apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
            name_clean = name.lower().replace(" ", "_")
            if _created_fig:
                if group_category is not None:
                    save_plot_images(
                        f"{name_clean}_{grp_label}_precision_recall",
                        save_plot,
                        image_path_png,
                        image_path_svg,
                        image_filename=image_filename,
                    )
                else:
                    save_plot_images(
                        f"{name_clean}_precision_recall",
                        save_plot,
                        image_path_png,
                        image_path_svg,
                        image_filename=image_filename,
                    )
                plt.show()

    if overlay:
        _overlay_ax.set_xlabel(xlabel, fontsize=label_fontsize)
        _overlay_ax.set_ylabel(ylabel, fontsize=label_fontsize)
        _overlay_ax.tick_params(axis="both", labelsize=tick_fontsize)
        apply_plot_title(
            title,
            default_title="PR Curves: Overlay",
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=_overlay_ax,
        )

        if group_category is not None:
            apply_legend("bottom", fontsize=tick_fontsize, ncol=1, ax=_overlay_ax)
        else:
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=_overlay_ax)
        apply_gridlines(_overlay_ax, gridlines)
        if _created_fig:
            save_plot_images(
                "pr_overlay_plot",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    elif subplots:
        for ax in axes[len(model) :]:
            ax.axis("off")
        plt.tight_layout()
        save_plot_images(
            "pr_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()


################################################################################
########################## Lift Charts and Gain Charts #########################
################################################################################


def show_lift_chart(
    model=None,
    X=None,
    y=None,
    y_prob=None,
    xlabel="Percentage of Sample",
    ylabel="Lift",
    model_title=None,
    overlay=False,
    title=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    text_wrap=None,
    curve_kwgs=None,
    linestyle_kwgs=None,
    subplots=False,
    n_cols=2,
    n_rows=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    gridlines=True,
    legend_loc="best",
    ax=None,
):
    """
    Generate and display Lift charts for one or multiple models.

    A Lift chart measures the effectiveness of a predictive model by comparing
    the lift of positive instances in sorted predictions versus random selection.
    Supports multiple models with overlay or subplots layouts and customizable
    styling.

    Parameters:
    - model (list or estimator): One or more trained models.
    - X (array-like): Feature matrix.
    - y (array-like): True labels.
    - y_prob (array-like or list of array-like, optional): Predicted probabilities.
      Can be provided instead of model and X.
    - xlabel (str, default="Percentage of Sample"): Label for the x-axis.
    - ylabel (str, default="Lift"): Label for the y-axis.
    - model_title (list, optional): Custom titles for models.
    - overlay (bool, default=False): Whether to overlay multiple models in one plot.
    - title (str, optional): Custom title; set to `""` to disable.
    - save_plot (bool, default=False): Whether to save the plot.
    - image_path_png (str, optional): Path to save PNG image.
    - image_path_svg (str, optional): Path to save SVG image.
    - image_filename (str, optional): Custom filename for saved image. When
      provided, saving is triggered regardless of `save_plot`.
    - text_wrap (int, optional): Maximum title width before wrapping.
    - curve_kwgs (dict or list, optional): Styling options for model curves.
    - linestyle_kwgs (dict, optional): Styling options for the baseline.
    - subplots (bool, default=False): Display multiple plots in a subplot layout.
    - n_cols (int, default=2): Number of columns in the subplot layout.
    - n_rows (int, optional): Number of rows in the subplot layout.
    - figsize (tuple, optional): Figure size.
    - label_fontsize (int, default=12): Font size for axis labels.
    - tick_fontsize (int, default=10): Font size for tick labels.
    - gridlines (bool, default=True): Whether to show grid lines.
    - legend_loc (str, optional): Location for the legend. Standard matplotlib
      locations like 'best', 'upper right', 'lower left', etc., or 'bottom' to
      place legend below the plot (default: 'best').

    Raises:
    - ValueError: If `subplots=True` and `overlay=True` are both set.

    Returns:
    - None
    """

    # Validate and normalize inputs
    model, y_probs, _ = validate_and_normalize_inputs(model, X, y_prob)

    # binary-only: reject multiclass input with a clear message
    for _p in y_probs or []:
        _reject_multiclass("show_lift_chart", y_prob=_p)
    if X is not None:
        _reject_multiclass("show_lift_chart", y=y)

    if overlay and subplots:
        raise ValueError("`subplots` cannot be set to True when `overlay` is True.")

    # Normalize model_title input
    model_title = normalize_model_titles(model_title, len(model))

    # Normalize curve styles
    curve_styles = normalize_curve_styles(curve_kwgs, model_title, len(model))

    linestyle_kwgs = linestyle_kwgs or {
        "color": "gray",
        "linestyle": "--",
        "linewidth": 2,
    }

    if overlay:
        if ax is not None:
            _overlay_ax = ax
            _created_fig = False
        else:
            fig, _overlay_ax = plt.subplots(figsize=figsize or (8, 6))
            _created_fig = True

    if subplots and not overlay:
        _, axes = setup_subplots(len(model), n_cols, n_rows, figsize)

    _ax_param = (
        ax  # preserve caller's ax so each default-mode model gets its own figure
    )
    for idx, (mod, name, curve_style) in enumerate(
        zip(model, model_title, curve_styles)
    ):

        if X is None:
            y_prob_curr = y_probs[idx]
        else:
            y_prob_curr = mod.predict_proba(X)[:, 1]

        sorted_indices = np.argsort(y_prob_curr)[::-1]
        y_true = _y_for_model(y, idx, len(model), len(y_prob_curr), name)
        y_true_sorted = np.asarray(y_true).ravel()[sorted_indices]

        cumulative_gains = np.cumsum(y_true_sorted) / np.sum(y_true_sorted)
        percentages = np.linspace(
            1 / len(y_true_sorted),
            1,
            len(y_true_sorted),
        )

        lift_values = cumulative_gains / percentages

        if overlay:
            _overlay_ax.plot(
                percentages,
                lift_values,
                label=f"{name}",
                **curve_style,
            )

        elif subplots:
            ax = axes[idx]
            ax.plot(
                percentages,
                lift_values,
                label=f"Lift Curve",
                **curve_style,
            )
            ax.plot([0, 1], [1, 1], label="Baseline", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"Lift Chart: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
        else:
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False
            ax.plot(
                percentages,
                lift_values,
                label=f"Lift Curve",
                **curve_style,
            )
            ax.plot([0, 1], [1, 1], label="Baseline", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"Lift Chart: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
            if _created_fig:
                save_plot_images(
                    f"{name}_lift",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()

    if overlay:
        _overlay_ax.plot([0, 1], [1, 1], label="Baseline", **linestyle_kwgs)
        _overlay_ax.set_xlabel(xlabel, fontsize=label_fontsize)
        _overlay_ax.set_ylabel(ylabel, fontsize=label_fontsize)
        _overlay_ax.tick_params(axis="both", labelsize=tick_fontsize)
        apply_plot_title(
            title,
            default_title="Lift Charts: Overlay",
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=_overlay_ax,
        )
        apply_legend(legend_loc, fontsize=tick_fontsize, ax=_overlay_ax)
        apply_gridlines(_overlay_ax, gridlines)
        if _created_fig:
            save_plot_images(
                "lift_overlay",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    elif subplots:
        for ax in axes[len(model) :]:
            ax.axis("off")
        plt.tight_layout()
        save_plot_images(
            "lift_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()


def show_gain_chart(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    xlabel="Percentage of Sample",
    ylabel="Cumulative Gain",
    model_title=None,
    overlay=False,
    title=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    text_wrap=None,
    curve_kwgs=None,
    linestyle_kwgs=None,
    subplots=False,
    n_cols=2,
    n_rows=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    gridlines=True,
    legend_loc="best",
    show_gini=False,
    decimal_places=3,
    ax=None,
):
    """
    Generate and display Gain charts for one or multiple models.

    A Gain chart evaluates model effectiveness by comparing the cumulative gain
    of positive instances in sorted predictions versus random selection.
    Supports multiple models with overlay or subplots layouts and customizable styling.

    Parameters:
    - model (list or estimator): One or more trained models.
    - X (array-like): Feature matrix.
    - y_prob (array-like or list of array-like, optional): Predicted probabilities.
      Can be provided instead of model and X.
    - y (array-like): True labels.
    - xlabel (str, default="Percentage of Sample"): Label for the x-axis.
    - ylabel (str, default="Cumulative Gain"): Label for the y-axis.
    - model_title (list, optional): Custom titles for models.
    - overlay (bool, default=False): Whether to overlay multiple models in one plot.
    - title (str, optional): Custom title; set to `""` to disable.
    - save_plot (bool, default=False): Whether to save the plot.
    - image_path_png (str, optional): Path to save PNG image.
    - image_path_svg (str, optional): Path to save SVG image.
    - image_filename (str, optional): Custom filename for saved image. When
      provided, saving is triggered regardless of `save_plot`.
    - text_wrap (int, optional): Maximum title width before wrapping.
    - curve_kwgs (dict or list, optional): Styling options for model curves.
    - linestyle_kwgs (dict, optional): Styling options for the baseline.
    - subplots (bool, default=False): Display multiple plots in a subplot layout.
    - n_cols (int, default=2): Number of columns in the subplot layout.
    - n_rows (int, optional): Number of rows in the subplot layout.
    - figsize (tuple, optional): Figure size.
    - label_fontsize (int, default=12): Font size for axis labels.
    - tick_fontsize (int, default=10): Font size for tick labels.
    - gridlines (bool, default=True): Whether to show grid lines.
    - legend_loc (str, optional): Location for the legend. Standard matplotlib
      locations like 'best', 'upper right', 'lower left', etc., or 'bottom' to
      place legend below the plot (default: 'best').
    - show_gini (bool, default=False): Whether to show Gini coefficient in the legend.
    - decimal_places (int, default=3): Number of decimal places for Gini coefficient.

    Raises:
    - ValueError: If `subplots=True` and `overlay=True` are both set.

    Returns:
    - None
    """

    # Validate and normalize inputs
    model, y_probs, _ = validate_and_normalize_inputs(model, X, y_prob)

    # binary-only: reject multiclass input with a clear message
    for _p in y_probs or []:
        _reject_multiclass("show_gain_chart", y_prob=_p)
    if X is not None:
        _reject_multiclass("show_gain_chart", y=y)

    if overlay and subplots:
        raise ValueError("`subplots` cannot be set to True when `overlay` is True.")

    # Normalize model titles
    model_title = normalize_model_titles(model_title, len(model))

    # Normalize curve styles
    curve_styles = normalize_curve_styles(curve_kwgs, model_title, len(model))

    linestyle_kwgs = linestyle_kwgs or {
        "color": "gray",
        "linestyle": "--",
        "linewidth": 2,
    }

    if overlay:
        if ax is not None:
            _overlay_ax = ax
            _created_fig = False
        else:
            fig, _overlay_ax = plt.subplots(figsize=figsize or (8, 6))
            _created_fig = True

    if subplots and not overlay:
        _, axes = setup_subplots(len(model), n_cols, n_rows, figsize)

    _ax_param = (
        ax  # preserve caller's ax so each default-mode model gets its own figure
    )
    for idx, (mod, name, curve_style) in enumerate(
        zip(model, model_title, curve_styles)
    ):
        if X is None:
            y_prob_curr = y_probs[idx]
        else:
            y_prob_curr = mod.predict_proba(X)[:, 1]

        sorted_indices = np.argsort(y_prob_curr)[::-1]
        y_true = _y_for_model(y, idx, len(model), len(y_prob_curr), name)
        y_true_sorted = np.asarray(y_true).ravel()[sorted_indices]

        cumulative_gains = np.cumsum(y_true_sorted) / np.sum(y_true_sorted)
        percentages = np.linspace(0, 1, len(y_true_sorted))

        # Calculate Gini coefficient
        augc = auc(percentages, cumulative_gains)
        gini = 2 * augc - 1

        if show_gini:
            print(f"Gini coefficient for {name}: {gini:.{decimal_places}f}")

        if show_gini:
            model_label = f"{name} (Gini = {gini:.{decimal_places}f})"
        else:
            model_label = f"{name}"

        if overlay:
            _overlay_ax.plot(
                percentages,
                cumulative_gains,
                label=model_label,
                **curve_style,
            )

        elif subplots:
            ax = axes[idx]

            if show_gini:
                subplot_label = f"Gini = {gini:.{decimal_places}f}"
            else:
                subplot_label = "Gain Curve"

            ax.plot(
                percentages,
                cumulative_gains,
                label=subplot_label,
                **curve_style,
            )
            ax.plot([0, 1], [0, 1], label="Baseline", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"Gain Chart: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
        else:
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False

            if show_gini:
                single_label = f"Gini = {gini:.{decimal_places}f}"
            else:
                single_label = "Gain Curve"

            ax.plot(
                percentages,
                cumulative_gains,
                label=single_label,
                **curve_style,
            )
            ax.plot([0, 1], [0, 1], label="Baseline", **linestyle_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_plot_title(
                title,
                default_title=f"Gain Chart: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            apply_gridlines(ax, gridlines)
            if _created_fig:
                save_plot_images(
                    f"{name}_gain",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()

    if overlay:
        _overlay_ax.plot([0, 1], [0, 1], label="Baseline", **linestyle_kwgs)
        _overlay_ax.set_xlabel(xlabel, fontsize=label_fontsize)
        _overlay_ax.set_ylabel(ylabel, fontsize=label_fontsize)
        _overlay_ax.tick_params(axis="both", labelsize=tick_fontsize)
        apply_plot_title(
            title,
            default_title="Gain Charts: Overlay",
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=_overlay_ax,
        )
        apply_legend(legend_loc, fontsize=tick_fontsize, ax=_overlay_ax)
        apply_gridlines(_overlay_ax, gridlines)
        if _created_fig:
            save_plot_images(
                "gain_overlay",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    elif subplots:
        for ax in axes[len(model) :]:
            ax.axis("off")
        plt.tight_layout()
        save_plot_images(
            "gain_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()


################################################################################
############################## Calibration Curve ###############################
################################################################################


def _draw_calibration_extras(
    ax,
    cal,
    color,
    show_ci=False,
    ci_method="wilson",
    ci_level=0.95,
    show_bin_counts=False,
    fontsize=10,
):
    """
    Draw per-bin confidence intervals and bin counts on a calibration curve.

    `cal` is the dict returned by `_calibration_bins`, so the error bars and
    labels always sit on the same points as the curve.
    """
    x, y = cal["mean_pred"], cal["frac_pos"]
    if show_ci:
        lo, hi = _calibration_ci(cal["events"], cal["n"], ci_method, ci_level)
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y - lo, hi - y]),
            fmt="none",
            ecolor=color,
            elinewidth=1,
            capsize=3,
        )
    if show_bin_counts:
        for xi, yi, ni in zip(x, y, cal["n"]):
            ax.annotate(
                f"n={ni:,}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=max(fontsize - 2, 6),
                color=color,
            )


def show_calibration_curve(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    xlabel="Mean Predicted Probability",
    ylabel="Fraction of Positives",
    model_title=None,
    overlay=False,
    title=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    text_wrap=None,
    curve_kwgs=None,
    subplots=False,
    n_cols=2,
    n_rows=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    bins=10,
    marker="o",
    show_brier_score=True,
    brier_decimals=3,
    gridlines=True,
    linestyle_kwgs=None,
    group_category=None,
    legend_loc="best",
    ax=None,
    class_labels=None,
    show_class_counts=True,
    strategy="uniform",
    show_ci=False,
    ci_method="wilson",
    ci_level=0.95,
    show_bin_counts=False,
    show_calibration_slope=False,
    **kwargs,
):
    """
    Plot calibration curves for one or more classification models.

    A calibration curve compares the predicted probabilities of a classifier
    to the actual observed outcomes. This function supports individual, overlay,
    and subplot grid-based visualization modes, and optionally plots separate
    curves per subgroup defined by a categorical variable (e.g., race, age group).

    Parameters:
    - model (estimator or list): One or more trained classification models.
    - X (array-like): Feature matrix used for prediction.
    - y_prob (array-like or list of array-like, optional): Predicted probabilities.
      Can be provided instead of model and X.
    - y (array-like): True binary target labels.
    - xlabel (str, default="Mean Predicted Probability"): Label for the x-axis.
    - ylabel (str, default="Fraction of Positives"): Label for the y-axis.
    - model_title (str or list, optional): Custom name(s) for model(s). Must
      match number of models.
    - overlay (bool, default=False): Whether to overlay models in a single plot.
    - title (str, optional): Custom plot title. If `None`, a default title is
      used; if `""`, the title is completely suppressed.
    - save_plot (bool, default=False): Whether to save the generated plot(s).
    - image_path_png (str, optional): Path to save the PNG image.
    - image_path_svg (str, optional): Path to save the SVG image.
    - image_filename (str, optional): Custom filename for saved image. When
      provided, saving is triggered regardless of `save_plot`.
    - text_wrap (int, optional): Maximum # of characters before wrapping title.
    - curve_kwgs (dict or list, optional): Styling options for model curves.
    - subplots (bool, default=False): Display models in a grid of subplots.
    - n_cols (int, default=2): Number of columns for the subplot layout.
    - n_rows (int, optional): Number of rows for the subplot layout.
    - figsize (tuple, optional): Custom figure size (width, height).
    - label_fontsize (int, default=12): Font size for axis labels and title.
    - tick_fontsize (int, default=10): Font size for tick marks and legend.
    - bins (int, default=10): # of bins to use for computing calibration curve.
    - marker (str, default="o"): Marker used for each calibration point.
    - show_brier_score (bool, default=True): Whether to show Brier score in legend.
    - brier_decimals (int, default=3): Number of decimal places to display for
      the Brier score values in the legend.
    - gridlines (bool, default=True): Whether to display gridlines on the plot.
    - linestyle_kwgs (dict, optional): Styling options for the diagonal
      "perfectly calibrated" line. Caller-supplied values take precedence over
      defaults; the dict is never mutated.
    - group_category (array-like, optional): A categorical series to plot
      subgroup calibration curves. Respects `ax`: when `ax` is supplied, the
      subgroup curves are drawn into it and the plot is not shown or saved.
    - legend_loc (str, optional): Location for the legend. Standard matplotlib
      locations like 'best', 'upper right', 'lower left', etc., or 'bottom' to
      place legend below the plot (default: 'best').
    - class_labels (list of str, optional): For multiclass models. Names for
      the model's classes in `classes_` order (position i names encoded
      class i). `y` may hold these names or the encoded labels. Legends use
      the names, and no label-mapping warning is raised.
    - show_class_counts (bool, default=True): For multiclass models, append
      each class's one-vs-rest support (count and prevalence in `y`) to its
      legend entry.
    - strategy (str, default="uniform"): How bin edges are set. "uniform"
      uses `bins` equal-width bins on [0, 1]. "quantile" uses bins holding
      roughly equal numbers of samples, which keeps the curve readable when
      predictions bunch at low risk (rare outcomes).
    - show_ci (bool, default=False): Draw a confidence interval for the
      observed fraction of positives in each bin as an error bar, in the
      same color as its curve.
    - ci_method (str, default="wilson"): Interval method used when
      `show_ci=True`. Currently "wilson" (Wilson score interval).
    - ci_level (float, default=0.95): Confidence level for the intervals,
      strictly between 0 and 1.
    - show_bin_counts (bool, default=False): Annotate each calibration
      point with the number of samples in its bin.
    - show_calibration_slope (bool, default=False): Append the calibration
      slope and calibration-in-the-large (CITL) to each legend entry, next
      to the Brier score. A slope of 1 and CITL of 0 are ideal. See
      `calibration_metrics` for the definitions and confidence intervals.

    Raises:
    - ValueError: If `strategy` is not "uniform" or "quantile".
    - ValueError: If `ci_method` is not a supported interval method, or
      `ci_level` is not between 0 and 1.
    - ValueError: If both `subplots=True` and `overlay=True` are set (incompatible).
    - ValueError: If `group_category` used w/ either `overlay=True` or `subplots=True`.
    - ValueError: If length of `curve_kwgs` does not match number of models.
    - ValueError: If `overlay` or `group_category` is used with a multiclass
      model.
    - TypeError: If `model_title` is not a string, list, pandas Series, or None.

    Multiclass:
    - Detected automatically: a 2D `y_prob` with more than two columns, or
      more than two classes in `y` when `model` and `X` are given.
    - Draws one one-vs-rest reliability curve per class, with that class's
      one-vs-rest Brier score (range 0 to 1) and, when
      `show_class_counts=True`, its count and prevalence in the legend. A
      model-level `color` in `curve_kwgs` is not applied so classes stay
      distinguishable.
    - Use `subplots=True` to compare models; `overlay` and `group_category`
      apply to binary models only.

    Returns:
    - None
    """

    # Validate and normalize inputs
    model, y_probs, _ = validate_and_normalize_inputs(model, X, y_prob)

    # Error checks for incompatible display modes
    if overlay and subplots:
        raise ValueError("`subplots` cannot be set to True when `overlay` is True.")

    # Validate binning and interval options up front
    if strategy not in _CALIBRATION_STRATEGIES:
        raise ValueError(
            f"`strategy` must be one of {_CALIBRATION_STRATEGIES}, got {strategy!r}."
        )
    if ci_method not in _CALIBRATION_CI_METHODS:
        raise ValueError(
            f"`ci_method` must be one of {tuple(_CALIBRATION_CI_METHODS)}, "
            f"got {ci_method!r}."
        )
    if not 0 < ci_level < 1:
        raise ValueError(f"`ci_level` must be between 0 and 1, got {ci_level!r}.")

    # Error bars and bin-count labels, shared by every plotting path
    def _draw_extras(target_ax, line, cal):
        _draw_calibration_extras(
            target_ax,
            cal,
            color=line.get_color(),
            show_ci=show_ci,
            ci_method=ci_method,
            ci_level=ci_level,
            show_bin_counts=show_bin_counts,
            fontsize=tick_fontsize,
        )

    # Legend statistics shared by every plotting path
    def _stat_parts(yt, yp):
        parts = []
        if show_brier_score:
            parts.append(f"Brier: {brier_score_loss(yt, yp):.{brier_decimals}f}")
        if show_calibration_slope:
            (slope, _), (citl, _) = _slope_citl(yt, yp)
            parts.append(f"Slope: {slope:.{brier_decimals}f}")
            parts.append(f"CITL: {citl:.{brier_decimals}f}")
        return parts

    if group_category is not None and (overlay or subplots):
        raise ValueError(
            "`group_category` requires `overlay=False` and `subplots=False`."
        )

    # Normalize model titles
    model_title = normalize_model_titles(model_title, len(model))

    # Handle style settings for each model
    curve_styles = normalize_curve_styles(curve_kwgs, model_title, len(model))

    # build a resolved copy of linestyle_kwgs once, before the loop,
    # so we never mutate the caller's dict and `{} or {}` semantics can't bite.
    _ls_kwgs = {**{"color": "gray", "linestyle": "--"}, **(linestyle_kwgs or {})}

    # Subplot layout setup if requested
    if subplots:
        _, axes = setup_subplots(len(model), n_cols, n_rows, figsize)

    # Initialize overlay figure
    if overlay:
        if ax is not None:
            _overlay_ax = ax
            _created_fig = False
        else:
            fig, _overlay_ax = plt.subplots(figsize=figsize or (8, 6))
            _created_fig = True

    # Loop over each model
    _ax_param = (
        ax  # preserve caller's ax so each default-mode model gets its own figure
    )
    for idx, (mod, name, curve_style) in enumerate(
        zip(model, model_title, curve_styles)
    ):
        # Multiclass: one-vs-rest reliability curve per class
        is_mc = (
            _is_multiclass_input(y_prob=y_probs[idx])
            if X is None
            else _is_multiclass_model(mod, y)
        )
        if is_mc:
            if overlay or group_category is not None:
                raise ValueError(
                    "`overlay` and `group_category` are not supported for "
                    "multiclass models; use `subplots=True` to compare models."
                )
            classes = None
            if X is None:
                y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
                y_prob_curr = np.asarray(y_probs[idx])
            else:
                y_true = y
                y_prob_curr, classes = get_multiclass_proba(mod, X)
            classes, y_true = _resolve_classes(
                classes, y_true, np.shape(y_prob_curr)[1], class_labels
            )
            y_true_arr = np.asarray(y_true).ravel()

            if subplots:
                ax = axes[idx]
                _created_fig = False
            elif _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False

            # one color per class, so a model-level color is not applied
            class_style = {
                k: v for k, v in curve_style.items() if k not in ("color", "label")
            }
            for j, c in enumerate(classes):
                yt = (y_true_arr == c).astype(int)
                cal = _calibration_bins(yt, y_prob_curr[:, j], bins, strategy)
                prob_true, prob_pred = cal["frac_pos"], cal["mean_pred"]
                parts = _stat_parts(yt, y_prob_curr[:, j])
                if show_class_counts:
                    parts.append(_class_support(y_true_arr, c))
                legend_label = f"{c} vs rest"
                if parts:
                    legend_label += f" ({'; '.join(parts)})"
                (line,) = ax.plot(
                    prob_pred,
                    prob_true,
                    marker=marker,
                    label=legend_label,
                    **class_style,
                    **kwargs,
                )
                _draw_extras(ax, line, cal)
            ax.plot([0, 1], [0, 1], label="Perfectly Calibrated", **_ls_kwgs)
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            apply_plot_title(
                title,
                default_title=f"Calibration Curve: {name} (one-vs-rest)",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_gridlines(ax, gridlines)
            if _created_fig:
                save_plot_images(
                    f"{name}_Calibration",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()
            continue

        # use y_prob_curr to avoid clobbering the function-level y_prob param.
        if X is None:
            y_true = _y_for_model(y, idx, len(model), len(y_probs[idx]), name)
            y_prob_curr = y_probs[idx]
        else:
            y_true, y_prob_curr, _, _ = get_predictions(
                mod,
                X,
                y,
                None,
                None,
                None,
            )
        # Handle single-column (y_true) DataFrame
        if isinstance(y_true, pd.DataFrame) and y_true.shape[1] == 1:
            y_true = y_true.iloc[:, 0]

        # GROUPED CALIBRATION BY CATEGORY
        if group_category is not None:
            group_series = pd.Series(group_category)
            unique_groups = group_series.dropna().unique()
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False

            for group_val in unique_groups:
                group_idx = group_series == group_val
                y_group = y_true[group_idx]
                prob_group = y_prob_curr[group_idx]

                # Skip group if not enough data or only one class
                if len(y_group) < bins or len(set(y_group)) < 2:
                    print(
                        f"Skipping group {group_val} (len={len(y_group)}, "
                        f"unique={set(y_group)})"
                    )
                    continue

                cal = _calibration_bins(y_group, prob_group, bins, strategy)
                prob_true, prob_pred = cal["frac_pos"], cal["mean_pred"]
                parts = _stat_parts(y_group, prob_group)
                legend_label = f"{group_val}"
                if parts:
                    legend_label += f" ({'; '.join(parts)})"

                (line,) = ax.plot(
                    prob_pred,
                    prob_true,
                    marker=marker,
                    label=legend_label,
                    **curve_style,
                    **kwargs,
                )
                _draw_extras(ax, line, cal)

            ax.plot(
                [0, 1],
                [0, 1],
                label="Perfectly Calibrated",
                **_ls_kwgs,
            )

            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            apply_plot_title(
                title,
                default_title=f"Calibration Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_gridlines(ax, gridlines)

            if _created_fig:
                name_clean = name.lower().replace(" ", "_")
                filename = f"{name_clean}_by_{group_category.name}_calibration"
                save_plot_images(
                    filename,
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()
            continue  # Skip standard rendering

        # STANDARD CALIBRATION
        cal = _calibration_bins(y_true, y_prob_curr, bins, strategy)
        prob_true, prob_pred = cal["frac_pos"], cal["mean_pred"]
        parts = _stat_parts(y_true, y_prob_curr)
        legend_label = f"{name}"
        if parts:
            legend_label += f" ({'; '.join(parts)})"

        # PLOT IN OVERLAY
        if overlay:
            (line,) = _overlay_ax.plot(
                prob_pred,
                prob_true,
                marker=marker,
                label=legend_label,
                **curve_style,
                **kwargs,
            )
            _draw_extras(_overlay_ax, line, cal)

        # PLOT IN SUBPLOTS
        elif subplots:
            ax = axes[idx]
            (line,) = ax.plot(
                prob_pred,
                prob_true,
                marker=marker,
                label=legend_label,
                **curve_style,
                **kwargs,
            )
            _draw_extras(ax, line, cal)
            ax.plot(
                [0, 1],
                [0, 1],
                label="Perfectly Calibrated",
                **_ls_kwgs,
            )
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            apply_plot_title(
                title,
                default_title=f"Calibration Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            if gridlines:
                ax.grid(True, which="both", axis="both")

        # STANDARD SINGLE PLOT
        else:
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False
            (line,) = ax.plot(
                prob_pred,
                prob_true,
                marker=marker,
                label=legend_label,
                **curve_style,
                **kwargs,
            )
            _draw_extras(ax, line, cal)
            ax.plot(
                [0, 1],
                [0, 1],
                label="Perfectly Calibrated",
                **_ls_kwgs,
            )
            ax.set_xlabel(xlabel, fontsize=label_fontsize)
            ax.set_ylabel(ylabel, fontsize=label_fontsize)
            apply_plot_title(
                title,
                default_title=f"Calibration Curve: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            apply_gridlines(ax, gridlines)
            if _created_fig:
                save_plot_images(
                    f"{name}_Calibration",
                    save_plot,
                    image_path_png,
                    image_path_svg,
                    image_filename=image_filename,
                )
                plt.show()

    # Final overlay post-processing
    if overlay:
        _overlay_ax.plot([0, 1], [0, 1], label="Perfectly Calibrated", **_ls_kwgs)
        _overlay_ax.set_xlabel(xlabel, fontsize=label_fontsize)
        _overlay_ax.set_ylabel(ylabel, fontsize=label_fontsize)
        apply_plot_title(
            title,
            default_title="Calibration Curves: Overlay",
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=_overlay_ax,
        )
        apply_legend(legend_loc, fontsize=tick_fontsize, ax=_overlay_ax)
        apply_gridlines(_overlay_ax, gridlines)
        if _created_fig:
            save_plot_images(
                "calibration_overlay",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    elif subplots:
        for ax in axes[len(model) :]:
            ax.axis("off")
        plt.tight_layout()
        save_plot_images(
            "calibration_subplots",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()


################################################################################
################## Classification Metrics Threshold Trade-Off ##################
################################################################################

def plot_threshold_metrics(
    model=None,
    X_test=None,
    y_test=None,
    y_prob=None,
    model_title=None,
    title=None,
    text_wrap=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    gridlines=True,
    baseline_thresh=True,
    curve_kwgs=None,
    model_colors=None,
    metric_colors=None,
    metric_linestyles=None,
    baseline_kwgs=None,
    threshold_kwgs=None,
    lookup_kwgs=None,
    legend_loc="bottom",
    legend_ncol=3,
    legend_bbox_to_anchor=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    lookup_metric=None,
    lookup_value=None,
    decimal_places=4,
    model_threshold=None,
    overlay=False,
    subplots=False,
    n_cols=2,
    n_rows=None,
    suptitle=None,
    suptitle_y=0.98,
    ax=None,
):
    """
    Plot Precision, Recall, F1 Score, and Specificity vs. decision thresholds
    for one or multiple models.

    Supports single-model, overlay, and subplot grid layouts. When multiple
    models are provided, each model's threshold curves are plotted together
    in a shared or individual axes depending on the display mode selected.

    Color encoding depends on the layout. With a single curve set (single
    plot, subplots, or a one-model overlay) each metric gets its own color,
    matching the familiar red/green/blue/purple scheme. In a multi-model
    overlay, color instead encodes the model and each metric is given a
    distinct linestyle, so two cohorts drawn on one axes stay separable.
    Both mappings are overridable via `model_colors`, `metric_colors`, and
    `metric_linestyles`.

    Parameters
    ----------
    model : estimator or list of estimators, optional
        A trained model or list of models that support `predict_proba`.
        Required if `y_prob` is not provided.
    X_test : array-like, optional
        Feature matrix for testing. Required if `model` is provided.
    y_test : array-like, or list of array-like
        True binary labels. Required. When a list matching the number of
        models is supplied alongside `y_prob`, each entry is treated as
        that model's own ground truth, allowing models evaluated on
        different cohorts (and different row counts) to be overlaid.
    y_prob : array-like or list of array-like, optional
        Predicted probabilities for the positive class. Can be provided
        instead of `model` and `X_test`. If multiple models are being
        evaluated, pass a list of arrays.
    model_title : str or list of str, optional
        Custom name(s) for the model(s). Defaults to the model class name
        when a model object is provided, or "Model 1", "Model 2", etc. when
        only `y_prob` arrays are passed.
    title : str or None, default=None
        Per-plot or per-subplot title. If None, a default title is shown.
        If `""`, no per-plot title is displayed.
    text_wrap : int, optional
        Maximum width of the title before wrapping onto multiple lines.
    figsize : tuple, optional
        Size of the matplotlib figure. Defaults to (8, 6) for single/overlay
        plots and (n_cols * 8, n_rows * 6) for subplots.
    label_fontsize : int, default=12
        Font size for axis labels and title.
    tick_fontsize : int, default=10
        Font size for tick labels.
    gridlines : bool, default=True
        Whether to display gridlines.
    baseline_thresh : bool, default=True
        If True, draws a vertical reference line at threshold = 0.5. In
        overlay mode the line is drawn once, not once per model.
    curve_kwgs : dict or list of dict, optional
        Styling applied to the metric curves. A flat dict (e.g.
        `{"linewidth": 2}`) is applied to every curve of every model. A dict
        keyed by model title, or a list aligned with the models, applies
        per-model styling. Values set here override the automatic color and
        linestyle assignment.
    model_colors : sequence of color specs, optional
        Colors used per model in a multi-model overlay. Cycled if shorter
        than the model count. Ignored when color encodes the metric.
    metric_colors : dict, optional
        Metric-to-color mapping used when color encodes the metric. Keys are
        "F1 Score", "Recall", "Precision", "Specificity". Unspecified keys
        keep their defaults.
    metric_linestyles : dict, optional
        Metric-to-linestyle mapping used when color encodes the model. Same
        keys as `metric_colors`. Unspecified keys keep their defaults.
    baseline_kwgs : dict, optional
        Keyword arguments for styling the baseline threshold line
        (default: black dotted line).
    threshold_kwgs : dict, optional
        Keyword arguments for styling the model threshold line when
        `model_threshold` is provided (default: black dotted line).
    lookup_kwgs : dict, optional
        Keyword arguments for styling the lookup threshold line when
        `lookup_metric` and `lookup_value` are provided
        (default: gray dashed line).
    legend_loc : str, default="bottom"
        Legend location. Standard matplotlib locations, or "bottom" to place
        the legend beneath the axes.
    legend_ncol : int, default=3
        Number of legend columns. A multi-model overlay produces four
        entries per model plus the reference lines, so raising this (or
        lowering it and giving the figure more height) keeps the legend from
        running past the axes width.
    legend_bbox_to_anchor : tuple, optional
        Explicit anchor for the legend when `legend_loc="bottom"`. Defaults
        to a value that scales with the number of legend rows, so multi-model
        overlays clear the x-axis label automatically.
    save_plot : bool, default=False
        If True, saves the plot to disk.
    image_path_png : str, optional
        Path to save the plot as a PNG image.
    image_path_svg : str, optional
        Path to save the plot as an SVG image.
    image_filename : str, optional
        Custom filename for the saved image. When provided, saving is
        triggered regardless of `save_plot`.
    lookup_metric : {"precision", "recall", "f1", "specificity"}, optional
        Metric for which to locate the threshold closest to `lookup_value`.
    lookup_value : float, optional
        Target value of the lookup metric. Must be provided together with
        `lookup_metric`.
    decimal_places : int, default=4
        Number of decimal places for reported thresholds.
    model_threshold : float, sequence of float, or dict, optional
        A model-specific threshold to highlight with a vertical line. A
        scalar is broadcast to all models. A sequence must be aligned with
        the models and match their count. A dict must be keyed by model
        title, with an entry for every model. In overlay mode, distinct
        thresholds are each drawn and labeled with their model name; a
        threshold shared by every model is drawn once.
    overlay : bool, default=False
        If True, plot all models on a single shared axes. Cannot be used
        with `subplots=True`.
    subplots : bool, default=False
        If True, plot each model in its own subplot. Cannot be used with
        `overlay=True`.
    n_cols : int, default=2
        Number of columns in the subplot grid. Only used when
        `subplots=True`.
    n_rows : int, optional
        Number of rows in the subplot grid. If not specified, calculated
        automatically from the number of models and `n_cols`.
    suptitle : str or None, default=None
        Overall figure title shown above all subplots when `subplots=True`.
        If None, defaults to "Threshold Metrics". If `""`, no suptitle is
        displayed. Has no effect when `subplots=False`.
    suptitle_y : float, default=0.98
        Vertical position of the suptitle (0-1 range). Increase slightly
        (e.g. 1.01) if the title overlaps the top row of subplots.

    Raises
    ------
    ValueError
        If `y_test` is not provided.
    ValueError
        If neither (`model` and `X_test`) nor `y_prob` is provided.
    ValueError
        If only one of `lookup_metric` or `lookup_value` is provided.
    ValueError
        If both `overlay=True` and `subplots=True` are set.
    KeyError
        If `model_threshold` is a dict lacking an entry for any model title.
    ValueError
        If `model_threshold` is a sequence whose length does not match the
        number of models.
    TypeError
        If `model_threshold` is not a number, sequence, or dict.
    """

    if overlay and subplots:
        raise ValueError("`subplots` cannot be set to True when `overlay` is True.")

    if y_test is None:
        raise ValueError("y_test is required.")

    if not (((model is not None) and (X_test is not None)) or (y_prob is not None)):
        raise ValueError(
            "Provide model and X_test with y_test, or provide y_prob with y_test."
        )

    if (lookup_metric is not None and lookup_value is None) or (
        lookup_value is not None and lookup_metric is None
    ):
        raise ValueError(
            "Both `lookup_metric` and `lookup_value` must be provided together."
        )

    # Normalize models and probabilities into lists
    model, y_probs, num_models = validate_and_normalize_inputs(model, X_test, y_prob)

    # binary-only: reject multiclass input with a clear message
    for _p in y_probs or []:
        _reject_multiclass("plot_threshold_metrics", y_prob=_p)
    if X_test is not None:
        _reject_multiclass("plot_threshold_metrics", y=y_test)

    # Normalize model titles; use class name when available, not generic index
    if model_title is None:
        model_title = [
            extract_model_name(m) if m is not None else f"Model {i + 1}"
            for i, m in enumerate(model)
        ]
    else:
        model_title = normalize_model_titles(model_title, num_models)

    # Normalize model_threshold into a list aligned with models
    if model_threshold is None:
        model_thresholds = [None] * num_models
    elif isinstance(model_threshold, dict):
        missing = [t for t in model_title if t not in model_threshold]
        if missing:
            raise KeyError(
                f"model_threshold has no entry for {missing}. "
                f"Keys provided: {list(model_threshold)}. "
                f"Model titles: {list(model_title)}."
            )
        model_thresholds = [model_threshold[t] for t in model_title]
    elif isinstance(model_threshold, (list, tuple, np.ndarray)):
        if len(model_threshold) != num_models:
            raise ValueError(
                f"model_threshold has {len(model_threshold)} entries but "
                f"{num_models} models were provided."
            )
        model_thresholds = list(model_threshold)
    elif isinstance(model_threshold, (int, float, np.floating)):
        model_thresholds = [float(model_threshold)] * num_models
    else:
        raise TypeError(
            f"model_threshold must be a number, sequence, or dict keyed by "
            f"model title, got {type(model_threshold).__name__}."
        )

    METRIC_ORDER = ["F1 Score", "Recall", "Precision", "Specificity"]

    _metric_colors = {
        "F1 Score": "red",
        "Recall": "green",
        "Precision": "blue",
        "Specificity": "purple",
    }
    _metric_colors.update(metric_colors or {})

    _metric_linestyles = {
        "F1 Score": "-",
        "Recall": "--",
        "Precision": "-.",
        "Specificity": (0, (1, 1)),
    }
    _metric_linestyles.update(metric_linestyles or {})

    _model_colors = list(
        model_colors
        or [
            "#1b1b1b",
            "#C1440E",
            "#2E6F9E",
            "#4C8C3B",
            "#8E5AA8",
            "#B58B00",
        ]
    )

    # Color encodes the model only when several models share one axes;
    # otherwise the familiar per-metric coloring is kept.
    color_by_model = bool(overlay) and num_models > 1

    # curve_kwgs accepts a flat dict (applied to every curve), a dict keyed by
    # model title, or a list aligned with the models. The flat form is detected
    # by its values not being dicts, so the legacy {"linewidth": 1} style keeps
    # working rather than silently resolving to empty per-model styles.
    if isinstance(curve_kwgs, list):
        curve_styles = list(curve_kwgs)
    elif isinstance(curve_kwgs, dict) and curve_kwgs:
        if all(isinstance(v, dict) for v in curve_kwgs.values()):
            curve_styles = [curve_kwgs.get(name, {}) for name in model_title]
        else:
            curve_styles = [dict(curve_kwgs) for _ in range(num_models)]
    else:
        curve_styles = [{} for _ in range(num_models)]

    if len(curve_styles) < num_models:
        curve_styles += [{}] * (num_models - len(curve_styles))

    baseline_kwgs = baseline_kwgs or {
        "linestyle": ":",
        "linewidth": 1.5,
        "color": "black",
        "alpha": 0.7,
    }
    threshold_kwgs = threshold_kwgs or {
        "linestyle": ":",
        "linewidth": 1.5,
        "color": "black",
        "alpha": 0.7,
    }
    lookup_kwgs = lookup_kwgs or {
        "linestyle": "--",
        "linewidth": 1.5,
        "color": "gray",
        "alpha": 0.7,
    }

    # A threshold shared by every model is a property of the figure, not of any
    # one curve, so it is drawn once instead of stacking identical verticals.
    _shared_threshold = (
        overlay
        and num_models > 1
        and len({t for t in model_thresholds if t is not None}) <= 1
    )

    # Set up subplot grid if needed
    if subplots:
        if n_rows is not None and n_cols == 2:
            # user specified n_rows; derive n_cols from it
            _n_cols = math.ceil(num_models / n_rows)
            _n_rows = n_rows
        elif n_rows is None:
            _n_rows = math.ceil(num_models / n_cols)
            _n_cols = n_cols
        else:
            # both explicitly provided
            _n_rows = n_rows
            _n_cols = n_cols

        _, axes = setup_subplots(
            num_models=num_models,
            n_cols=_n_cols,
            n_rows=_n_rows,
            figsize=figsize or (_n_cols * 8, _n_rows * 6),
        )

    elif overlay:
        if ax is not None:
            ax_overlay = ax
            _created_fig = False
        else:
            _, ax_overlay = plt.subplots(figsize=figsize or (8, 6))
            _created_fig = True

    def _apply_legend(target_ax, n_entries):
        """Place the legend, sizing the bottom anchor to the row count."""
        if legend_loc != "bottom":
            apply_legend(legend_loc, fontsize=tick_fontsize, ax=target_ax)
            return
        n_rows_legend = math.ceil(n_entries / max(legend_ncol, 1))
        anchor = legend_bbox_to_anchor or (0.5, -0.15 - 0.06 * (n_rows_legend - 1))
        apply_legend(
            legend_loc="bottom",
            fontsize=tick_fontsize,
            ax=target_ax,
            ncol=legend_ncol,
            frameon=False,
            bbox_to_anchor=anchor,
        )

    def _plot_single(ax, y_pred_probs, name, thresh, y_true, idx=0):
        """Plot one model's threshold curves onto the given axes.

        Returns the number of legend entries this call contributed, so the
        caller can size the legend once all models have been drawn.
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_probs)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
        fpr, _, roc_thresholds = roc_curve(y_true, y_pred_probs)
        specificity = 1 - fpr

        series = {
            "F1 Score": (thresholds, f1_scores[:-1]),
            "Recall": (thresholds, recall[:-1]),
            "Precision": (thresholds, precision[:-1]),
            "Specificity": (roc_thresholds, specificity),
        }

        n_entries = 0
        for metric in METRIC_ORDER:
            xs, ys = series[metric]
            style = dict(curve_styles[idx])
            style.setdefault("linewidth", 1)
            if color_by_model:
                style.setdefault("color", _model_colors[idx % len(_model_colors)])
                style.setdefault("linestyle", _metric_linestyles[metric])
                label = f"{name} - {metric}"
            else:
                style.setdefault("color", _metric_colors[metric])
                style.setdefault("linestyle", "-")
                label = metric
            ax.plot(xs, ys, label=label, **style)
            n_entries += 1

        # Reference lines belong to the axes, not the model. In an overlay they
        # are emitted on the first pass only, otherwise every model stacks an
        # identical vertical and a duplicate legend entry on top of the last.
        draw_refs = (not overlay) or idx == 0

        if baseline_thresh and draw_refs:
            ax.axvline(x=0.5, **baseline_kwgs, label="Threshold = 0.5")
            n_entries += 1

        if thresh is not None and (draw_refs or not _shared_threshold):
            thresh_label = f"Model Threshold: {round(thresh, decimal_places)}"
            if overlay and not _shared_threshold:
                thresh_label = f"{name} Threshold: {round(thresh, decimal_places)}"
            ax.axvline(x=thresh, **threshold_kwgs, label=thresh_label)
            n_entries += 1

        if lookup_metric and lookup_value is not None:
            metric_dict = {
                "precision": (precision[:-1], thresholds),
                "recall": (recall[:-1], thresholds),
                "f1": (f1_scores[:-1], thresholds),
                "specificity": (specificity, roc_thresholds),
            }
            if lookup_metric in metric_dict:
                metric_values, metric_thresholds = metric_dict[lookup_metric]
                closest_idx = (np.abs(metric_values - lookup_value)).argmin()
                best_threshold = metric_thresholds[closest_idx]
                print(
                    f"Best threshold for target {lookup_metric} of "
                    f"{round(lookup_value, decimal_places)} for {name} is "
                    f"{round(best_threshold, decimal_places)}"
                )
                best_label = f"Best Threshold: {round(best_threshold, decimal_places)}"
                if overlay and num_models > 1:
                    best_label = f"{name} Best: {round(best_threshold, decimal_places)}"
                ax.axvline(x=best_threshold, label=best_label, **lookup_kwgs)
                n_entries += 1
            else:
                print(
                    f"Invalid lookup metric: {lookup_metric}. Choose from "
                    f"'precision', 'recall', 'f1', 'specificity'."
                )

        ax.set_xlabel("Thresholds", fontsize=label_fontsize)
        ax.set_ylabel("Metrics", fontsize=label_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        apply_gridlines(ax, gridlines)
        return n_entries

    # Main loop over models
    _ax_param = (
        ax  # preserve caller's ax so each default-mode model gets its own figure
    )
    _overlay_entries = 0
    for idx, (mod, name, thresh) in enumerate(
        zip(model, model_title, model_thresholds)
    ):
        if X_test is None:
            y_pred_probs = y_probs[idx]
            y_true_i = _y_for_model(y_test, idx, num_models, len(y_pred_probs), name)
        else:
            _, y_pred_probs, _, _ = get_predictions(
                mod, X_test, y_test, None, None, None
            )
            y_true_i = y_test

        if overlay:
            # Labels are set at draw time, so no post-hoc renaming pass. The
            # legend is applied once after the loop, which is what previously
            # left the final model's entries unprefixed.
            _overlay_entries += _plot_single(
                ax_overlay, y_pred_probs, name, thresh, y_true_i, idx
            )

        elif subplots:
            ax = axes[idx]
            n_entries = _plot_single(ax, y_pred_probs, name, thresh, y_true_i, idx)
            _apply_legend(ax, n_entries)
            apply_plot_title(
                title,
                default_title=f"Threshold Metrics: {name}",
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )

        else:
            # Single plot per model
            if _ax_param is None:
                fig, ax = plt.subplots(figsize=figsize or (8, 6))
                _created_fig = True
            else:
                ax = _ax_param
                _created_fig = False
            n_entries = _plot_single(ax, y_pred_probs, name, thresh, y_true_i, idx)
            _apply_legend(ax, n_entries)
            apply_plot_title(
                title,
                default_title=(
                    "Precision, Recall, F1 Score, Specificity vs. Thresholds"
                    if num_models == 1
                    else f"Threshold Metrics: {name}"
                ),
                text_wrap=text_wrap,
                fontsize=label_fontsize,
                ax=ax,
            )
            if _created_fig:
                if lookup_metric:
                    save_plot_images(
                        filename=f"threshold_metrics_{name.lower().replace(' ', '_')}_{lookup_metric}",
                        save_plot=save_plot,
                        image_path_png=image_path_png,
                        image_path_svg=image_path_svg,
                        image_filename=image_filename,
                    )
                else:
                    save_plot_images(
                        filename=f"threshold_metrics_{name.lower().replace(' ', '_')}",
                        save_plot=save_plot,
                        image_path_png=image_path_png,
                        image_path_svg=image_path_svg,
                        image_filename=image_filename,
                    )
                plt.show()

    # Finalise overlay
    if overlay:
        _apply_legend(ax_overlay, _overlay_entries)
        apply_plot_title(
            title,
            default_title="Threshold Metrics: Overlay",
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=ax_overlay,
        )
        if _created_fig:
            save_plot_images(
                filename="threshold_metrics_overlay",
                save_plot=save_plot,
                image_path_png=image_path_png,
                image_path_svg=image_path_svg,
                image_filename=image_filename,
            )
            plt.tight_layout()
            plt.show()

    # Finalise subplots
    elif subplots:
        for ax in axes[num_models:]:
            ax.axis("off")
        # suptitle controls the overall figure heading;
        # title controls the per-subplot headings (handled in the loop above)
        apply_plot_title(
            suptitle,
            default_title="Threshold Metrics",
            text_wrap=text_wrap,
            fontsize=label_fontsize + 2,
            fig=plt.gcf(),
            suptitle_y=suptitle_y,
        )
        plt.tight_layout()
        save_plot_images(
            filename="threshold_metrics_subplots",
            save_plot=save_plot,
            image_path_png=image_path_png,
            image_path_svg=image_path_svg,
            image_filename=image_filename,
        )
        plt.show()

################################################################################
# Model Comparison Venn Diagrams for Confusion Matrix
################################################################################


def plot_overlap_venns(
    y_true,
    y_pred_a=None,
    y_pred_b=None,
    *,
    y_prob_a=None,
    y_prob_b=None,
    model_a=None,
    model_b=None,
    X_a=None,
    X_b=None,
    threshold_a=None,
    threshold_b=None,
    score_a=None,
    score_b=None,
    categories=("FN", "TN"),
    label_a="Model A",
    label_b="Model B",
    titles=None,
    title_pad=None,
    label_kwgs=None,
    inner_fontsize=12,
    outer_fontsize=12,
    title_fontsize=11,
    figsize=None,
    ncols=None,
    pad=1.08,
    h_pad=None,
    w_pad=None,
    colors=None,
    alpha=0.4,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    ax=None,
):
    """
    Plot equal-area Venn diagrams of overlap between two binary classifiers,
    for any subset of {"TP", "FP", "FN", "TN"}.

    For each side (a, b) supply EXACTLY ONE of:
        * y_pred_a / y_pred_b directly (binary predictions, used as-is)
        * y_prob_a / y_prob_b (positive-class probabilities, thresholded
          internally)
        * model_a / model_b plus X_a / X_b (model must implement
          .predict())
    If both models share features, you can pass X_a only and leave
    X_b=None.

    When the model_* path is used, predictions are routed through the
    library's standard `get_predictions` helper. By default, each model's
    stored `.threshold` attribute is looked up automatically (falling back
    to 0.5 if absent); pass `threshold_a` / `threshold_b` to
    override per side. When the y_prob_* path is used, the threshold
    defaults to 0.5 and custom_threshold_* overrides directly.

    Parameters
    ----------
    y_true : array-like
        True binary class labels (0 / 1). Coerced to int via
        np.asarray(...).ravel().astype(int).
    y_pred_a, y_pred_b : array-like, optional
        Binary predictions from each model. Mutually exclusive with
        y_prob_* and model_* on the same side. When supplied directly,
        the custom_threshold_* and score_* parameters are ignored on
        that side.
    y_prob_a, y_prob_b : array-like, optional
        Positive-class probabilities from each model. Mutually exclusive
        with y_pred_* and model_* on the same side. Thresholded
        internally via custom_threshold_* (defaults to 0.5 if no
        custom_threshold is set). The score_* parameter is ignored on
        this path.
    model_a : estimator, optional
        Trained model object exposing .predict() (and .predict_proba() if
        a threshold is applied). Mutually exclusive with y_pred_a and
        y_prob_a.
    model_b : estimator, optional
        Trained model object exposing .predict() (and .predict_proba() if
        a threshold is applied). Mutually exclusive with y_pred_b and
        y_prob_b.
    X_a : array-like, optional
        Feature matrix for model_a. Required when model_a is supplied.
    X_b : array-like, optional
        Feature matrix for model_b. If both models share the same
        features, leave X_b=None and X_b will default to X_a.
    threshold_a, threshold_b : float, optional
        Per-side explicit threshold override. When set, used directly as
        the decision threshold for the y_prob_* and model_* paths. When
        None (default), the y_prob_* path uses 0.5 and the model_* path
        falls back to the model's stored `.threshold` attribute (or 0.5
        if absent). Ignored when y_pred_a / y_pred_b is supplied
        directly.
    score_a, score_b : str, optional
        Score key used to look up the threshold from the model's
        `.threshold` dict on the model_* path. If None,
        `get_predictions` falls back to the first entry in the model's
        `.scoring` list. Ignored when custom_threshold_* is set on the
        same side, or when y_pred_a / y_prob_a / y_pred_b / y_prob_b is
        supplied directly.
    categories : str or sequence of str, default ("FN", "TN")
        Confusion-matrix categories to plot, any subset of
        {"TP", "FP", "FN", "TN"}. A bare string (e.g. categories="FN")
        is accepted as shorthand for a single-category call.
    label_a : str, default "Model A"
        Display name for Model A, rendered beneath the left circle and
        inside the A-only region.
    label_b : str, default "Model B"
        Display name for Model B, rendered beneath the right circle and
        inside the B-only region.
    titles : dict, optional
        Per-category title override, e.g.
        {"FN": "Missed ED admissions", "TP": "Caught ED admissions"}.
        Keys must be a subset of {"TP", "FP", "FN", "TN"}. Any category
        not in the dict uses the default heading from
        _VENN_CATEGORY_SPEC. The auto-generated subpopulation/outside-
        count line beneath the heading is always preserved.
    title_pad : float, optional
        Padding (in points) between the title and the top of the axes,
        forwarded to ax.set_title(pad=...). None uses matplotlib's
        default rcParams["axes.titlepad"] (normally 6.0).
    label_kwgs : dict, optional
        Fine-grained visibility toggles for the text decorations on each
        Venn panel. Recognized keys (all bool, all default True):
        show_title, show_subtitle, show_set_labels, show_set_totals,
        show_inner_count, show_inner_role. Pass only the keys you want
        to override; unspecified keys keep their defaults.
    inner_fontsize : int, default 12
        Font size for the count + role labels inside each Venn region.
    outer_fontsize : int, default 12
        Font size for the set labels rendered beneath each circle.
    title_fontsize : int, default 11
        Font size for the panel title above each Venn diagram.
    figsize : tuple of float, optional
        Figure size (width, height) in inches. When None and the
        function creates its own figure, defaults to the dynamic sizing
        from _venn_default_figsize (width floors at 5.5", height fixed
        at 5.0", width grows with title text length). Ignored when ax is
        supplied.
    ncols : int, optional
        Number of columns in the panel grid. When None, defaults to 1
        if there is a single category and 2 otherwise. nrows is derived
        from ncols and the category count.
    pad : float, default 1.08
        Outer figure padding passed to plt.tight_layout(pad=...). Only
        applied when the function creates its own figure.
    h_pad : float, optional
        Vertical spacing between subplot rows, forwarded to
        plt.tight_layout(h_pad=...). None defers to matplotlib's
        default.
    w_pad : float, optional
        Horizontal spacing between subplot columns, forwarded to
        plt.tight_layout(w_pad=...). None defers to matplotlib's
        default.
    colors : tuple of color specs, optional
        2-tuple (color_a, color_b) sets the A-only and B-only patch
        colors; the intersection is the RGB midpoint. 3-tuple lets you
        specify the intersection color explicitly. Any matplotlib color
        spec works (named, hex, RGB tuple). If None, matplotlib_venn
        defaults apply.
    alpha : float, default 0.4
        Patch transparency applied when colors is provided. Default
        matches matplotlib_venn's stock look.
    save_plot : bool, default False
        Whether to write the figure to disk via save_plot_images. Only
        applied when this function creates its own figure (ax is None).
    image_path_png : str, optional
        Directory to save the PNG output. Only applied when this
        function creates its own figure.
    image_path_svg : str, optional
        Directory to save the SVG output. Only applied when this
        function creates its own figure.
    image_filename : str, optional
        Custom filename override. When provided, saving is triggered
        regardless of save_plot. Only applied when this function creates
        its own figure.
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes to nest the Venn grid inside. When supplied,
        the host ax is removed and its grid slot is subdivided into an
        nrows x ncols sub-gridspec to hold all category panels. Used
        when routing through combine_plots; the outer caller owns
        tight_layout, save, and show in that case.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If any value in `categories` is not one of {"TP", "FP", "FN",
        "TN"}, if any key in `titles` is outside that set, if more than
        one of y_pred_*, y_prob_*, model_* is provided on the same side,
        if a model is provided without a corresponding feature matrix,
        or if `colors` is not a 2-tuple or 3-tuple.
    TypeError
        If model_a or model_b is supplied but does not implement a
        .predict() method.
    ImportError
        If the optional `matplotlib-venn` dependency is not installed.
        Install it with ``pip install model_metrics[venn]``.
    """
    _require_venn2()
    _reject_multiclass("plot_overlap_venns", y=y_true)
    y_true = np.asarray(y_true).ravel().astype(int)

    if X_b is None:
        X_b = X_a
    y_pred_a = _venn_resolve_side(
        "a",
        y_pred_a,
        model_a,
        X_a,
        y_true=y_true,
        y_prob=y_prob_a,
        threshold=threshold_a,
        score=score_a,
    )
    y_pred_b = _venn_resolve_side(
        "b",
        y_pred_b,
        model_b,
        X_b,
        y_true=y_true,
        y_prob=y_prob_b,
        threshold=threshold_b,
        score=score_b,
    )

    # accept a bare string for the single-category case
    if isinstance(categories, str):
        categories = (categories,)

    bad = [c for c in categories if c not in _VENN_CATEGORY_SPEC]
    if bad:
        raise ValueError(
            f"Unknown categories: {bad}. Valid: {sorted(_VENN_CATEGORY_SPEC)}"
        )

    if titles is not None:
        bad_titles = [k for k in titles if k not in _VENN_CATEGORY_SPEC]
        if bad_titles:
            raise ValueError(
                f"Unknown title keys: {bad_titles}. "
                f"Valid: {sorted(_VENN_CATEGORY_SPEC)}"
            )

    # pre-compute counts once so they feed both figsize estimation and rendering
    counts_per_cat = {
        cat: _venn_category_counts(y_true, y_pred_a, y_pred_b, cat)
        for cat in categories
    }

    n_cats = len(categories)
    if ncols is None:
        ncols = 1 if n_cats == 1 else 2
    nrows = -(-n_cats // ncols)

    if ax is None:
        if figsize is None:
            figsize = _venn_default_figsize(
                counts_per_cat,
                categories,
                titles,
                label_kwgs,
                title_fontsize,
                ncols,
                nrows,
            )
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        axes_flat = axes.flatten()
        _created_fig = True
    else:
        # nested inside an existing axes (e.g. a combine_plots panel):
        # release the host ax and carve a sub-gridspec from its slot.
        fig = ax.figure
        host_spec = ax.get_subplotspec()
        ax.remove()
        sub_gs = host_spec.subgridspec(nrows, ncols)
        axes_flat = np.array(
            [fig.add_subplot(sub_gs[r, c]) for r in range(nrows) for c in range(ncols)]
        )
        _created_fig = False

    for i, cat in enumerate(categories):
        counts = counts_per_cat[cat]
        title_override = (titles or {}).get(cat)
        _draw_one_venn(
            axes_flat[i],
            cat,
            counts,
            label_a,
            label_b,
            inner_fontsize,
            outer_fontsize,
            title_fontsize,
            colors,
            alpha,
            title_override=title_override,
            title_pad=title_pad,
            label_kwgs=label_kwgs,
        )

    for j in range(n_cats, len(axes_flat)):
        axes_flat[j].axis("off")

    if _created_fig:
        plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
        save_plot_images(
            "overlap_venns",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
            fig=fig,
        )
        plt.show()


def overlap_table(
    y_true,
    y_pred_a=None,
    y_pred_b=None,
    *,
    y_prob_a=None,
    y_prob_b=None,
    model_a=None,
    model_b=None,
    X_a=None,
    X_b=None,
    threshold_a=None,
    threshold_b=None,
    score_a=None,
    score_b=None,
    label_a="Model A",
    label_b="Model B",
    index=None,
):
    """
    Return a per-observation DataFrame classifying each row as TP/FP/FN/TN
    for both models, with an agreement flag.

    For each side (a, b) supply EXACTLY ONE of:
        * y_pred_a / y_pred_b directly (binary predictions, used as-is)
        * y_prob_a / y_prob_b (positive-class probabilities, thresholded
          internally)
        * model_a / model_b plus X_a / X_b (model must implement
          .predict())
    If both models share features, pass X_a only and leave X_b=None.

    When the model_* path is used, predictions are routed through the
    library's standard `get_predictions` helper. By default, each model's
    stored `.threshold` attribute is looked up automatically (falling back
    to 0.5 if absent); pass `threshold_a` / `threshold_b` to override per
    side. When the y_prob_* path is used, the threshold defaults to 0.5
    and threshold_* overrides directly.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred_a, y_pred_b : array-like, optional
        Binary predictions from each model. Mutually exclusive with
        y_prob_* and model_* on the same side. When supplied directly,
        the threshold_* and score_* parameters are ignored on that side.
    y_prob_a, y_prob_b : array-like, optional
        Positive-class probabilities from each model. Mutually exclusive
        with y_pred_* and model_* on the same side. Thresholded
        internally via threshold_* (defaults to 0.5 if no threshold is
        set). The score_* parameter is ignored on this path.
    model_a, model_b : estimator, optional
        Trained models exposing .predict(). Mutually exclusive with
        y_pred_* and y_prob_* on the same side.
    X_a, X_b : array-like, optional
        Feature matrices for model_a / model_b. X_b defaults to X_a when
        both models share features.
    threshold_a, threshold_b : float, optional
        Per-side explicit decision threshold. When set, used directly
        for the y_prob_* and model_* paths. When None (default), the
        y_prob_* path uses 0.5 and the model_* path falls back to the
        model's stored `.threshold` attribute (or 0.5 if absent).
        Ignored when y_pred_a / y_pred_b is supplied directly.
    score_a, score_b : str, optional
        Score key used to look up the threshold from the model's
        `.threshold` dict on the model_* path. If None,
        `get_predictions` falls back to the first entry in the model's
        `.scoring` list. Ignored when threshold_* is set on the same
        side, or when y_pred_a / y_prob_a / y_pred_b / y_prob_b is
        supplied directly.
    label_a, label_b : str, default "Model A" / "Model B"
        Used as column-name stems in the returned DataFrame.
    index : array-like or pd.Index, optional
        Custom index for the returned DataFrame (e.g. a patient ID
        Series). Defaults to RangeIndex.

    Returns
    -------
    pd.DataFrame
        Columns: y_true, {label_a}_pred, {label_b}_pred,
        {label_a}_category, {label_b}_category, agree. One row per
        observation.

    Raises
    ------
    ValueError
        If more than one of y_pred_*, y_prob_*, model_* is provided on
        the same side, or if a model is provided without a corresponding
        feature matrix.
    TypeError
        If model_a or model_b is supplied but does not implement a
        .predict() method.
    """
    _reject_multiclass("overlap_table", y=y_true)
    y_true = np.asarray(y_true).ravel().astype(int)
    if X_b is None:
        X_b = X_a
    y_pred_a = _venn_resolve_side(
        "a",
        y_pred_a,
        model_a,
        X_a,
        y_true=y_true,
        y_prob=y_prob_a,
        threshold=threshold_a,
        score=score_a,
    )
    y_pred_b = _venn_resolve_side(
        "b",
        y_pred_b,
        model_b,
        X_b,
        y_true=y_true,
        y_prob=y_prob_b,
        threshold=threshold_b,
        score=score_b,
    )

    cat_a = _overlap_table_categorize(y_true, y_pred_a)
    cat_b = _overlap_table_categorize(y_true, y_pred_b)

    df = pd.DataFrame(
        {
            "y_true": y_true,
            f"{label_a}_pred": y_pred_a,
            f"{label_b}_pred": y_pred_b,
            f"{label_a}_category": cat_a,
            f"{label_b}_category": cat_b,
            "agree": cat_a == cat_b,
        }
    )
    if index is not None:
        df.index = pd.Index(index)
    return df


def overlap_summary(
    y_true,
    y_pred_a=None,
    y_pred_b=None,
    *,
    y_prob_a=None,
    y_prob_b=None,
    model_a=None,
    model_b=None,
    X_a=None,
    X_b=None,
    threshold_a=None,
    threshold_b=None,
    score_a=None,
    score_b=None,
    label_a="Model A",
    label_b="Model B",
    verbose=False,
):
    """
    Return a per-category summary DataFrame of TP/FP/FN/TN overlap counts.

    For each side (a, b) supply EXACTLY ONE of:
        * y_pred_a / y_pred_b directly (binary predictions, used as-is)
        * y_prob_a / y_prob_b (positive-class probabilities, thresholded
          internally)
        * model_a / model_b plus X_a / X_b (model must implement
          .predict())

    When the model_* path is used, predictions are routed through the
    library's standard `get_predictions` helper. By default, each model's
    stored `.threshold` attribute is looked up automatically (falling back
    to 0.5 if absent); pass `threshold_a` / `threshold_b` to override per
    side. When the y_prob_* path is used, the threshold defaults to 0.5
    and threshold_* overrides directly.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred_a, y_pred_b : array-like, optional
        Binary predictions from each model. Mutually exclusive with
        y_prob_* and model_* on the same side. When supplied directly,
        the threshold_* and score_* parameters are ignored on that side.
    y_prob_a, y_prob_b : array-like, optional
        Positive-class probabilities from each model. Mutually exclusive
        with y_pred_* and model_* on the same side. Thresholded
        internally via threshold_* (defaults to 0.5 if no threshold is
        set). The score_* parameter is ignored on this path.
    model_a, model_b : estimator, optional
        Trained models exposing .predict(). Mutually exclusive with
        y_pred_* and y_prob_* on the same side.
    X_a, X_b : array-like, optional
        Feature matrices for model_a / model_b. X_b defaults to X_a when
        both models share features.
    threshold_a, threshold_b : float, optional
        Per-side explicit decision threshold. When set, used directly
        for the y_prob_* and model_* paths. When None (default), the
        y_prob_* path uses 0.5 and the model_* path falls back to the
        model's stored `.threshold` attribute (or 0.5 if absent).
        Ignored when y_pred_a / y_pred_b is supplied directly.
    score_a, score_b : str, optional
        Score key used to look up the threshold from the model's
        `.threshold` dict on the model_* path. If None,
        `get_predictions` falls back to the first entry in the model's
        `.scoring` list. Ignored when threshold_* is set on the same
        side, or when y_pred_a / y_prob_a / y_pred_b / y_prob_b is
        supplied directly.
    label_a, label_b : str, default "Model A" / "Model B"
        Used as column-name stems in the returned DataFrame.
    verbose : bool, default False
        If True, print the column-meaning legend.

    Returns
    -------
    pd.DataFrame
        Four-row DataFrame indexed by {TP, FP, FN, TN} with columns
        n_{label_a}, n_{label_b}, both, {label_a}_only, {label_b}_only,
        outside, subpop. The four partition columns (both, {label_a}_only,
        {label_b}_only, outside) sum to subpop on every row. The per-model
        totals decompose as n_{label_a} = both + {label_a}_only and
        n_{label_b} = both + {label_b}_only.

    Raises
    ------
    ValueError
        If more than one of y_pred_*, y_prob_*, model_* is provided on
        the same side, or if a model is provided without a corresponding
        feature matrix.
    TypeError
        If model_a or model_b is supplied but does not implement a
        .predict() method.
    """
    _reject_multiclass("overlap_summary", y=y_true)
    y_true = np.asarray(y_true).ravel().astype(int)
    if X_b is None:
        X_b = X_a
    y_pred_a = _venn_resolve_side(
        "a",
        y_pred_a,
        model_a,
        X_a,
        y_true=y_true,
        y_prob=y_prob_a,
        threshold=threshold_a,
        score=score_a,
    )
    y_pred_b = _venn_resolve_side(
        "b",
        y_pred_b,
        model_b,
        X_b,
        y_true=y_true,
        y_prob=y_prob_b,
        threshold=threshold_b,
        score=score_b,
    )

    rows = []
    for cat in ("TP", "FP", "FN", "TN"):
        a_only, b_only, both, outside, n_sub = _venn_category_counts(
            y_true, y_pred_a, y_pred_b, cat
        )
        rows.append(
            {
                f"n_{label_a}": a_only + both,
                f"n_{label_b}": b_only + both,
                "both": both,
                f"{label_a}_only": a_only,
                f"{label_b}_only": b_only,
                "outside": outside,
                "subpop": n_sub,
            }
        )
    if verbose:
        _print_overlap_summary_legend(label_a, label_b)
    return pd.DataFrame(rows, index=["TP", "FP", "FN", "TN"])


def overlap_crosstab(
    y_true,
    y_pred_a=None,
    y_pred_b=None,
    *,
    y_prob_a=None,
    y_prob_b=None,
    model_a=None,
    model_b=None,
    X_a=None,
    X_b=None,
    threshold_a=None,
    threshold_b=None,
    score_a=None,
    score_b=None,
    label_a="Model A",
    label_b="Model B",
    normalize=False,
    mask_impossible=False,
    decimal_places=None,
    verbose=False,
):
    """
    Return the 4x4 joint distribution of confusion-matrix categories for
    two classifiers.

    Each observation is categorized as TP/FP/FN/TN for both models; the
    returned DataFrame counts every (model_a category, model_b category)
    pair. The diagonal is agreement. The off-diagonal valid cells are
    "swaps": (TP, FN) / (FN, TP) is a TP swap, (FP, TN) / (TN, FP) is an
    FP swap.

    Eight of the sixteen cells are structurally impossible: a single
    observation cannot be a positive-subpop category (TP, FN) for one
    model and a negative-subpop category (FP, TN) for the other, because
    y_true is fixed. Those cells are always 0 (or NaN when
    mask_impossible=True).

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred_a, y_pred_b : array-like, optional
        Binary predictions. Mutually exclusive with y_prob_* and model_*
        on the same side.
    y_prob_a, y_prob_b : array-like, optional
        Positive-class probabilities, thresholded internally via
        threshold_* (defaults to 0.5). Mutually exclusive with y_pred_*
        and model_* on the same side.
    model_a, model_b : estimator, optional
        Trained models exposing .predict(). Mutually exclusive with
        y_pred_* and y_prob_* on the same side. Routed through
        get_predictions, so each model's stored .threshold attribute is
        picked up automatically.
    X_a, X_b : array-like, optional
        Feature matrices. X_b defaults to X_a when both models share
        features.
    threshold_a, threshold_b : float, optional
        Per-side explicit threshold override.
    score_a, score_b : str, optional
        Score key for the model_* path's .threshold lookup.
    label_a, label_b : str, default "Model A" / "Model B"
        Used as the index name (label_a) and columns name (label_b) of
        the returned DataFrame.
    normalize : bool, default False
        If True, divide every cell by the total observation count.
    mask_impossible : bool, default False
        If True, set the eight structurally impossible cells to NaN
        instead of leaving them at 0.
    decimal_places : int, optional
        If set, round every numeric cell to this many decimal places
        before returning. NaN cells from mask_impossible=True are left
        untouched. Most useful with normalize=True to control proportion
        display. Default None (no rounding).
    verbose : bool, default False
        If True, print the cell-meaning legend and the derived swap
        summary before returning.

    Returns
    -------
    pd.DataFrame
        4x4 DataFrame indexed by {TP, FP, FN, TN} with the same four
        columns.

    Raises
    ------
    ValueError
        If more than one of y_pred_*, y_prob_*, model_* is provided on
        the same side, or if a model is provided without a feature
        matrix.
    TypeError
        If model_a or model_b is supplied but does not implement
        .predict().
    """
    _reject_multiclass("overlap_crosstab", y=y_true)
    y_true = np.asarray(y_true).ravel().astype(int)
    if X_b is None:
        X_b = X_a
    y_pred_a = _venn_resolve_side(
        "a",
        y_pred_a,
        model_a,
        X_a,
        y_true=y_true,
        y_prob=y_prob_a,
        threshold=threshold_a,
        score=score_a,
    )
    y_pred_b = _venn_resolve_side(
        "b",
        y_pred_b,
        model_b,
        X_b,
        y_true=y_true,
        y_prob=y_prob_b,
        threshold=threshold_b,
        score=score_b,
    )

    cat_a = _overlap_table_categorize(y_true, y_pred_a)
    cat_b = _overlap_table_categorize(y_true, y_pred_b)

    order = ["TP", "FP", "FN", "TN"]
    idx = {c: i for i, c in enumerate(order)}
    ai = np.array([idx[c] for c in cat_a])
    bi = np.array([idx[c] for c in cat_b])
    counts = np.zeros((4, 4), dtype=int)
    np.add.at(counts, (ai, bi), 1)

    ct = pd.DataFrame(counts, index=list(order), columns=list(order))
    ct.index.name = label_a
    ct.columns.name = label_b

    if verbose:
        _print_overlap_crosstab_legend(ct, label_a, label_b)

    if normalize:
        total = ct.values.sum()
        if total > 0:
            ct = ct / total

    if mask_impossible:
        pos = {"TP", "FN"}
        ct = ct.astype(float)
        for ra in order:
            for cb in order:
                if (ra in pos) != (cb in pos):
                    ct.loc[ra, cb] = np.nan

    if decimal_places is not None:
        ct = ct.round(decimal_places)

    return ct


def plot_overlap_crosstab(
    y_true,
    y_pred_a=None,
    y_pred_b=None,
    *,
    y_prob_a=None,
    y_prob_b=None,
    model_a=None,
    model_b=None,
    X_a=None,
    X_b=None,
    threshold_a=None,
    threshold_b=None,
    score_a=None,
    score_b=None,
    label_a="Model A",
    label_b="Model B",
    title=None,
    table_only=False,
    show_summary=True,
    show_legend=True,
    colors=None,
    cell_fontsize=14,
    label_fontsize=12,
    title_fontsize=14,
    summary_fontsize=11,
    summary_body_fontsize=None,
    font=None,
    figsize=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    ax=None,
):
    """
    Render a styled 4x4 crosstab figure comparing two classifiers'
    confusion-matrix categories.

    Calls `overlap_crosstab` internally to compute the joint distribution,
    then renders it as a matplotlib figure with three cell colorings:
    diagonal cells (agreement) in green, off-diagonal valid cells (TP and
    FP swaps) in red, structurally impossible cells in blue-gray. An
    optional side panel surfaces the derived swap summary (shared
    TP/FN/TN/FP counts, TP-swap and FP-swap breakdowns). An optional
    legend strip beneath the matrix labels the color scheme.

    Parameter semantics match `overlap_crosstab` exactly for the
    prediction-input block (y_pred_*, y_prob_*, model_*, X_*,
    threshold_*, score_*, label_*).

    Parameters
    ----------
    title : str, optional
        Figure title. If None, defaults to "{label_a} vs {label_b}:
        Prediction Overlap". Pass "" to suppress.
    table_only : bool, default False
        Shortcut for a bare matrix: suppress the title, the side summary
        panel, and the bottom legend strip. Equivalent to passing
        title="", show_summary=False, show_legend=False.
    show_summary : bool, default True
        Render the right-hand swap-summary text block.
    show_legend : bool, default True
        Render the color-legend strip beneath the matrix.
    colors : dict, optional
        Override the default cell colors. Keys: "agree", "disagree",
        "impossible". Unspecified keys keep their defaults.
    cell_fontsize, label_fontsize, title_fontsize, summary_fontsize : int
        Font sizes for the cell counts, row/column labels, figure title,
        and summary text block.
    font : str or list of str, optional
        Font family applied to every text element in the figure. Accepts
        any matplotlib font family string (e.g. "Arial", "Helvetica",
        "DejaVu Sans", "Times New Roman") or a list of fallbacks. Applied
        via mpl.rc_context, so it scopes to this call only and does not
        modify the global rcParams.
    figsize : tuple of float, optional
        Figure size in inches. Defaults to (5, 5) when table_only is True,
        (11, 6.5) when show_summary is True, and (7, 6.5) otherwise.
    save_plot, image_path_png, image_path_svg, image_filename
        Standard model_metrics save controls. Applied only when the
        function creates its own figure.
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes to nest the figure inside (for `combine_plots`
        integration). When supplied, the host ax is released and the slot
        is carved into a sub-gridspec.

    Returns
    -------
    None
    """
    from contextlib import nullcontext
    import matplotlib as mpl

    ct = overlap_crosstab(
        y_true,
        y_pred_a=y_pred_a,
        y_pred_b=y_pred_b,
        y_prob_a=y_prob_a,
        y_prob_b=y_prob_b,
        model_a=model_a,
        model_b=model_b,
        X_a=X_a,
        X_b=X_b,
        threshold_a=threshold_a,
        threshold_b=threshold_b,
        score_a=score_a,
        score_b=score_b,
        label_a=label_a,
        label_b=label_b,
    )

    # table_only overrides the individual display flags
    if table_only:
        show_summary = False
        show_legend = False
        title = ""

    # default colors
    default_colors = {
        "agree": "#d4edda",
        "disagree": "#f8d7da",
        "impossible": "#e2e6ed",
    }
    if colors is not None:
        default_colors.update(colors)
    colors = default_colors

    # derived stats
    total = int(ct.values.sum())
    agree = int(np.trace(ct.values))
    agree_pct = (agree / total * 100) if total else 0.0

    stats = dict(
        both_tp=int(ct.loc["TP", "TP"]),
        both_fp=int(ct.loc["FP", "FP"]),
        both_fn=int(ct.loc["FN", "FN"]),
        both_tn=int(ct.loc["TN", "TN"]),
        b_extra_tp=int(ct.loc["FN", "TP"]),
        b_lost_tp=int(ct.loc["TP", "FN"]),
        b_extra_fp=int(ct.loc["TN", "FP"]),
        b_avoided_fp=int(ct.loc["FP", "TN"]),
    )
    stats["net_tp"] = stats["b_extra_tp"] - stats["b_lost_tp"]
    stats["net_fp"] = stats["b_extra_fp"] - stats["b_avoided_fp"]

    # font override scoped to this call
    resolved_font = _resolve_font_family(font)
    font_ctx = (
        mpl.rc_context({"font.family": resolved_font})
        if resolved_font
        else nullcontext()
    )

    with font_ctx:
        # figure setup
        if ax is None:
            if figsize is None:
                if table_only:
                    figsize = (5, 5)
                elif show_summary:
                    figsize = (11, 6.5)
                else:
                    figsize = (7, 6.5)
            fig = plt.figure(figsize=figsize)
            _created_fig = True
            host_spec = fig.add_gridspec(1, 1)[0, 0]
        else:
            fig = ax.figure
            host_spec = ax.get_subplotspec()
            ax.remove()
            _created_fig = False

        # carve sub-gridspec for matrix / summary / legend
        if show_summary and show_legend:
            sub_gs = host_spec.subgridspec(
                2,
                2,
                width_ratios=[1.4, 1],
                height_ratios=[12, 1],
                hspace=0.05,
                wspace=0.15,
            )
            ax_mat = fig.add_subplot(sub_gs[0, 0])
            ax_sum = fig.add_subplot(sub_gs[0, 1])
            ax_leg = fig.add_subplot(sub_gs[1, :])
        elif show_summary:
            sub_gs = host_spec.subgridspec(1, 2, width_ratios=[1.4, 1], wspace=0.15)
            ax_mat = fig.add_subplot(sub_gs[0, 0])
            ax_sum = fig.add_subplot(sub_gs[0, 1])
            ax_leg = None
        elif show_legend:
            sub_gs = host_spec.subgridspec(2, 1, height_ratios=[12, 1], hspace=0.05)
            ax_mat = fig.add_subplot(sub_gs[0, 0])
            ax_sum = None
            ax_leg = fig.add_subplot(sub_gs[1, 0])
        else:
            ax_mat = fig.add_subplot(host_spec)
            ax_sum = None
            ax_leg = None

        _draw_crosstab_matrix(
            ax_mat,
            ct,
            label_a,
            label_b,
            colors,
            cell_fontsize,
            label_fontsize,
        )
        if table_only:
            ax_mat.set_anchor("N")
        if ax_sum is not None:
            _draw_crosstab_summary(
                ax_sum,
                label_b,
                stats,
                summary_fontsize,
                label_fontsize=label_fontsize,
                body_fontsize=summary_body_fontsize,
            )
        if ax_leg is not None:
            _draw_crosstab_legend(ax_leg, colors, label_fontsize)

        # title and agreement subtitle
        if title is None:
            title = f"{label_a} vs {label_b}: Prediction Overlap"
        if title:
            fig.text(
                0.05,
                0.96,
                title,
                fontsize=title_fontsize + 2,
                weight="bold",
                ha="left",
                va="top",
            )
            fig.text(
                0.05,
                0.91,
                f"Both models agree on {agree:,} / {total:,} test cases  "
                f"({agree_pct:.1f}%)",
                fontsize=title_fontsize,
                style="italic",
                ha="left",
                va="top",
            )

        if _created_fig:
            if table_only:
                fig.subplots_adjust(top=0.97, bottom=0.05, left=0.08, right=0.95)
            else:
                rect_top = 0.88 if title else 1.0
                plt.tight_layout(rect=[0, 0, 1, rect_top])
            save_plot_images(
                "overlap_crosstab",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
                fig=fig,
            )
            plt.show()


################################################################################
# Regression Residuals Plotting
################################################################################


def show_residual_diagnostics(
    model=None,
    X=None,
    y=None,
    y_pred=None,
    model_title=None,
    plot_type="all",
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    gridlines=True,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    show_outliers=False,
    n_outliers=3,
    suptitle=None,
    suptitle_y=0.995,
    text_wrap=None,
    xlim=None,
    ylim=None,
    point_kwgs=None,
    group_kwgs=None,
    line_kwgs=None,
    show_lowess=False,
    lowess_kwgs=None,
    group_category=None,
    show_centroids=False,
    centroid_type="clusters",
    n_clusters=None,
    centroid_kwgs=None,
    legend_loc="best",
    legend_kwgs=None,
    n_cols=None,
    n_rows=None,
    heteroskedasticity_test=None,
    decimal_places=4,
    show_plots=True,
    show_diagnostics_table=False,
    return_diagnostics=False,
    histogram_type="frequency",
    kmeans_rstate=42,
):
    """
    Plot diagnostic residual plots for regression models.

    Creates comprehensive residual diagnostic plots to validate regression model
    assumptions including linearity, normality, homoscedasticity, and to identify
    influential observations.

    Parameters
    ----------
    model : estimator or list of estimators, optional
        Trained regression model(s). If None, y_pred must be provided.
    X : array-like, optional
        Feature matrix. Required if model is provided.
    y_pred : array-like or list, optional
        Predicted values. Can be provided instead of model and X.
    y : array-like
        True target values.
    model_title : str or list of str, optional
        Custom name(s) for model(s). Defaults to "Model 1", "Model 2", etc.
    plot_type : str or list, default="all"
        Which diagnostic plot(s) to display. Options:
        - "all": All diagnostic plots in a 2x3 grid
        - "fitted": Residuals vs Fitted Values
        - "qq": Q-Q plot for normality
        - "scale_location": Scale-Location plot (sqrt standardized residuals)
        - "leverage": Residuals vs Leverage (Cook's distance)
        - "histogram": Histogram of residuals
        - "predictors": Residuals vs each predictor (creates multiple plots)
        Can pass a list like ["fitted", "qq"] for specific plots.
    figsize : tuple, optional
        Figure size (width, height). Default varies by plot_type:
        - "all": (15, 10)
        - single plot: (8, 6)
    label_fontsize : int, default=12
        Font size for axis labels and titles.
    tick_fontsize : int, default=10
        Font size for tick labels.
    gridlines : bool, default=True
        Whether to display grid lines.
    save_plot : bool, default=False
        Whether to save the plot(s) to disk.
    image_path_png : str, optional
        Path to save PNG image.
    image_path_svg : str, optional
        Path to save SVG image.
    image_filename : str, optional
        Custom filename for the saved image. When provided, saving is
        triggered regardless of `save_plot`.
    show_outliers : bool, default=False
        Whether to label outlier points on plots.
    n_outliers : int, default=3
        Number of most extreme outliers to label.
    suptitle : str, optional
        Custom title for the overall figure. If None, uses default
        "Residual Diagnostics: {model_name}"; if "", no suptitle is displayed.
    suptitle_y : float, default=0.995
        Vertical position of the figure suptitle (0-1 range). Adjust when using
        custom figsize to prevent title overlap with subplots.
    text_wrap : int, optional
        Maximum width for wrapping titles.
    xlim : tuple, optional
        X-axis limits as (min, max). Applied to all plots for consistent scaling
        across multiple models.
    ylim : tuple, optional
        Y-axis limits as (min, max). Applied to all plots for consistent scaling
        across multiple models.
    point_kwgs : dict, optional
        Styling for scatter points (e.g., {'alpha': 0.6, 'color': 'blue'}).
    group_kwgs : dict, optional
        Styling for group scatter points when group_category is provided.
        Can specify colors as a list for each group (e.g., {'color': ['blue', 'red']})
        or other scatter properties. If colors not specified, uses default colormap.
    line_kwgs : dict, optional
        Styling for reference lines (e.g., {'color': 'red', 'linestyle': '--'}).
    show_lowess : bool, default=False
        Whether to show the lowess smoothing trend line on residual plots.
    lowess_kwgs : dict, optional
        Styling for lowess smoothing line
        (e.g., {'color': 'blue', 'linewidth': 2, 'label': 'Trend'}).
    group_category : str or array-like, optional
        Categorical variable for grouping observations. Can be a column name
        in X or an array matching y in length.
    show_centroids : bool, default=False
        Whether to plot centroids for each group defined by group_category.
        Only applies when group_category is provided.
    centroid_type : str, default="clusters"
        Type of centroids to display when show_centroids=True. Options:
        - "clusters": Use k-means clustering to find data-driven groupings
        - "groups": Show centroids for each category in group_category
        When "groups" is specified, group_category must be provided.
    n_clusters : int, optional
        Number of clusters for k-means clustering when centroid_type="clusters".
        If None and show_centroids=True with centroid_type="clusters", defaults
        to 3 clusters.
    centroid_kwgs : dict, optional
        Styling for centroid markers (e.g., {'marker': 'X', 's': 50, 'color': 'red'}).
    legend_loc : str, default="best"
        Location for the legend. Standard matplotlib locations like 'best',
        'upper right', 'lower left', etc. (default: 'best').
    legend_kwgs : dict, optional
        Control legend display for groups, centroids, clusters, and het_tests.
        Use keys 'groups', 'centroids', 'clusters', 'het_tests' with boolean
        values to show/hide specific legend entries (e.g.,
        {'groups': True, 'het_tests': False}).
    n_cols : int, optional
        Number of columns for subplot layout. If None, uses automatic layout.
    n_rows : int, optional
        Number of rows for subplot layout. If None, automatically calculated
        based on n_cols.
    heteroskedasticity_test : str, optional
        Test for heteroskedasticity. Options: "breusch_pagan", "white",
        "goldfeld_quandt", "spearman", "all", or None (default: None, no test).
        If specified, test results will be displayed on relevant plots.
    decimal_places : int, default=4
        Number of decimal places for all numeric values in diagnostics table.
    show_plots : bool, default=True
        Whether to display diagnostic plots.
    show_diagnostics_table : bool, default=False
        Whether to print a formatted table of diagnostic statistics.
    return_diagnostics : bool, default=False
        If True, return a dictionary containing diagnostic statistics for
        programmatic access.
    histogram_type : str, default="frequency"
        Type of histogram to display. Options:
        - "frequency": Raw counts without overlay (simple, intuitive)
        - "density": Probability density scale with normal distribution overlay
          (better for assessing normality)
    kmeans_rstate : int, default=42
        Random state for reproducibility in clustering (when n_clusters is used).

    Returns
    -------
    None or dict
        If return_diagnostics=True, returns dictionary of diagnostic statistics.
        Otherwise, displays the diagnostic plots.

    Raises
    ------
    ValueError
        If neither (model and X) nor y_pred is provided.
        If plot_type is not recognized.
        If both group_category and custom n_clusters are specified.
        If heteroskedasticity_test is not a valid test type.
        If histogram_type is not 'frequency' or 'density'.
        If show_centroids=True and centroid_type='clusters' but X contains
        non-numeric columns (k-means clustering requires all numeric features).
    """

    # Validate and normalize inputs
    model, y_pred, num_models = validate_and_normalize_inputs(model, X, y_pred)

    # Validate centroid parameters
    if group_category is not None and n_clusters is not None:
        raise ValueError(
            "Cannot specify both `group_category` and `n_clusters`. "
            "Use `group_category` for user-defined groups OR `n_clusters` for "
            "automatic clustering."
        )

    # Validate heteroskedasticity_test parameter
    if heteroskedasticity_test is not None:
        valid_het_tests = [
            "breusch_pagan",
            "white",
            "goldfeld_quandt",
            "spearman",
            "all",
        ]
        if heteroskedasticity_test not in valid_het_tests:
            raise ValueError(
                f"heteroskedasticity_test must be one of {valid_het_tests} or None, "
                f"got '{heteroskedasticity_test}'"
            )

    if histogram_type not in ["frequency", "density"]:
        raise ValueError(
            f"histogram_type must be either 'frequency' or 'density', "
            f"got '{histogram_type}'"
        )

    # Normalize model titles
    model_title = normalize_model_titles(model_title, num_models)

    # Validate plot_type
    valid_plot_types = [
        "all",
        "fitted",
        "qq",
        "scale_location",
        "leverage",
        "influence",
        "histogram",
        "predictors",
    ]
    if isinstance(plot_type, str):
        if plot_type not in valid_plot_types:
            raise ValueError(
                f"plot_type must be one of {valid_plot_types}, got '{plot_type}'"
            )
        plot_types = [plot_type]
    else:
        plot_types = plot_type
        for pt in plot_types:
            if pt not in valid_plot_types:
                raise ValueError(
                    f"Invalid plot_type '{pt}'. Must be one of {valid_plot_types}"
                )

    # Validate centroid_type parameter
    if centroid_type not in ["clusters", "groups"]:
        raise ValueError(
            f"centroid_type must be either 'clusters' or 'groups', got '{centroid_type}'"
        )

    if centroid_type == "groups" and group_category is None:
        raise ValueError(
            "centroid_type='groups' requires group_category to be specified"
        )

    # Validate clustering requirements
    if show_centroids and centroid_type == "clusters":
        if X is not None and isinstance(X, pd.DataFrame):
            non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

            if non_numeric_cols:
                raise ValueError(
                    f"When show_centroids=True and centroid_type='clusters', all columns in X "
                    f"must be numeric for k-means clustering. "
                    f"Found non-numeric column(s): {non_numeric_cols}.\n\n"
                    f"Options:\n"
                    f"  1. Remove non-numeric columns from X before calling this function\n"
                    f"  2. Use centroid_type='groups' with group_category parameter instead\n"
                    f"  3. Encode categorical variables as numeric before passing X"
                )

    # Set default styling
    point_kwgs = point_kwgs or {"alpha": 0.6, "s": 50}
    group_kwgs = group_kwgs or {}
    line_kwgs = line_kwgs or {"color": "red", "linestyle": "--", "linewidth": 2}
    lowess_kwgs = lowess_kwgs or {"color": "blue", "linewidth": 2}
    centroid_kwgs = centroid_kwgs or {
        "marker": "X",
        "s": 50,
        "edgecolors": "black",
        "linewidths": 2,
        "zorder": 10,
    }

    # Determine which plots to make (excluding "predictors" which is handled separately)
    if "all" in plot_types:
        plots_to_make = [
            "fitted",
            "qq",
            "scale_location",
            "leverage",
            "influence",
            "histogram",
        ]
    elif "predictors" in plot_types:
        plots_to_make = []
    else:
        plots_to_make = [pt for pt in plot_types if pt != "predictors"]

    # Calculate total subplots for all models
    total_subplots = num_models * len(plots_to_make) if plots_to_make else 0

    # Create figure ONCE for all models (if we're making plots)
    fig = None
    axes = None
    global_plot_idx = 0

    if total_subplots > 0 and show_plots:
        # Determine layout
        if n_rows is None and n_cols is None:
            if "all" in plot_types:
                if num_models == 1:
                    cols, rows = 3, 2
                else:
                    cols = len(plots_to_make)
                    rows = num_models
            else:
                cols = min(len(plots_to_make), 3)
                rows = math.ceil(total_subplots / cols)
        elif n_rows is None:
            cols = n_cols
            rows = math.ceil(total_subplots / cols)
        elif n_cols is None:
            rows = n_rows
            cols = math.ceil(total_subplots / rows)
        else:
            rows, cols = n_rows, n_cols

        if figsize is None:
            default_figsize = (cols * 5, rows * 5)
        else:
            default_figsize = figsize

        fig, axes = setup_subplots(
            num_models=total_subplots,
            n_cols=cols,
            n_rows=rows,
            figsize=default_figsize,
        )

    # Store all diagnostics for potential return
    all_diagnostics = {}

    # Process each model
    for idx, (mod, name) in enumerate(zip(model, model_title)):
        # Get predictions
        if y_pred is None:
            y_pred_m = mod.predict(X)
        else:
            y_pred_m = y_pred[idx]

        # Calculate residuals
        y_true = np.asarray(
            _y_for_model(y, idx, len(model), len(y_pred_m), name)
        ).ravel()
        y_pred_arr = np.asarray(y_pred_m).ravel()
        residuals = y_true - y_pred_arr

        # Standardized residuals (using sqrt of MSE for proper scaling)
        mse = np.mean(residuals**2)
        rmse = np.sqrt(mse)
        standardized_residuals = residuals / rmse

        # Calculate leverage and Cook's distance
        leverage, cooks_d, n, p = None, None, None, None
        if X is not None:
            leverage, cooks_d, n, p = compute_leverage_and_cooks_distance(
                X, standardized_residuals
            )

        # Run heteroskedasticity tests if requested
        het_results = None
        if heteroskedasticity_test:
            het_results = check_heteroskedasticity(
                residuals,
                X=X,
                y_pred=y_pred_arr,
                test_type=heteroskedasticity_test,
                decimals=decimal_places,
            )

        # Calculate number of features
        n_features = None
        if X is not None:
            if hasattr(X, "shape"):
                n_features = X.shape[1]
            elif isinstance(X, pd.DataFrame):
                n_features = len(X.columns)
            elif isinstance(X, list):
                n_features = len(X[0]) if len(X) > 0 else None

        # Compute comprehensive diagnostics
        diagnostics = compute_residual_diagnostics(
            residuals=residuals,
            y_true=y_true,
            y_pred=y_pred_arr,
            leverage=leverage,
            cooks_d=cooks_d,
            n_features=n_features,
            model_name=name,
            decimal_places=decimal_places,
        )

        # Add heteroskedasticity test results
        if het_results:
            diagnostics["heteroskedasticity_tests"] = het_results

        # Store diagnostics
        all_diagnostics[name] = diagnostics

        # Show table if requested
        if show_diagnostics_table:
            print_resid_diagnostics_table(diagnostics, decimals=decimal_places)

        # Skip plotting if show_plots is False
        if not show_plots:
            continue

        # Add model name prefix for subplot titles when multiple models
        plot_title_prefix = f"{name}: " if num_models > 1 else ""

        # Plot each requested plot type for this model
        for plot_name in plots_to_make:
            ax = axes[global_plot_idx]

            # 1. Residuals vs Fitted
            if plot_name == "fitted":
                ax.scatter(y_pred_arr, residuals, **point_kwgs)
                ax.axhline(y=0, **line_kwgs)

                if show_lowess:
                    try:
                        smoothed = lowess(residuals, y_pred_arr, frac=0.3)
                        ax.plot(smoothed[:, 0], smoothed[:, 1], **lowess_kwgs)
                    except:
                        pass

                if show_centroids:
                    if centroid_type == "groups":
                        if isinstance(group_category, str) and isinstance(
                            X, pd.DataFrame
                        ):
                            groups = X[group_category]
                        else:
                            groups = pd.Series(group_category)

                        unique_groups = groups.unique()
                        colors_group = cm.tab10(np.linspace(0, 1, len(unique_groups)))

                        for gidx, group_val in enumerate(unique_groups):
                            mask = groups == group_val
                            centroid_x = y_pred_arr[mask].mean()
                            centroid_y = residuals[mask].mean()
                            plot_kwgs = centroid_kwgs.copy()

                            if _should_show_in_resid_legend(legend_kwgs, "centroids"):
                                plot_kwgs["label"] = f"{group_val} centroid"

                            if "c" in plot_kwgs:
                                if isinstance(plot_kwgs["c"], list):
                                    plot_kwgs["color"] = (
                                        plot_kwgs["c"][gidx]
                                        if gidx < len(plot_kwgs["c"])
                                        else colors_group[gidx]
                                    )
                                else:
                                    plot_kwgs["color"] = plot_kwgs["c"]
                                plot_kwgs.pop("c")
                            elif "color" not in plot_kwgs:
                                plot_kwgs["color"] = colors_group[gidx]

                            ax.scatter(centroid_x, centroid_y, **plot_kwgs)

                    else:  # centroid_type == "clusters"
                        clusters = n_clusters if n_clusters is not None else 3
                        data = np.column_stack([y_pred_arr, residuals])
                        kmeans = KMeans(
                            n_clusters=clusters,
                            n_init="auto",
                            random_state=kmeans_rstate,
                        )
                        cluster_labels = kmeans.fit_predict(data)
                        colors_cluster = cm.tab10(np.linspace(0, 1, clusters))

                        for cluster_id in range(clusters):
                            mask = cluster_labels == cluster_id
                            centroid_x = y_pred_arr[mask].mean()
                            centroid_y = residuals[mask].mean()
                            plot_kwgs = centroid_kwgs.copy()

                            if _should_show_in_resid_legend(legend_kwgs, "clusters"):
                                plot_kwgs["label"] = (
                                    f"Cluster {cluster_id + 1} (n={mask.sum()})"
                                )

                            if "c" in plot_kwgs:
                                if isinstance(plot_kwgs["c"], list):
                                    plot_kwgs["color"] = (
                                        plot_kwgs["c"][cluster_id]
                                        if cluster_id < len(plot_kwgs["c"])
                                        else colors_cluster[cluster_id]
                                    )
                                else:
                                    plot_kwgs["color"] = plot_kwgs["c"]
                                plot_kwgs.pop("c")
                            elif "color" not in plot_kwgs:
                                plot_kwgs["color"] = colors_cluster[cluster_id]

                            ax.scatter(centroid_x, centroid_y, **plot_kwgs)

                    handles, labels = ax.get_legend_handles_labels()
                    if labels:
                        apply_legend(legend_loc, fontsize=tick_fontsize - 2, ax=ax)

                if show_outliers:
                    outlier_indices = np.argsort(np.abs(residuals))[-n_outliers:]
                    for i in outlier_indices:
                        ax.annotate(
                            str(i),
                            (y_pred_arr[i], residuals[i]),
                            fontsize=tick_fontsize - 2,
                            alpha=0.7,
                        )

                ax.set_xlabel("Fitted Values", fontsize=label_fontsize)
                ax.set_ylabel("Residuals", fontsize=label_fontsize)
                apply_plot_title(
                    None,
                    f"{plot_title_prefix}Residuals vs Fitted",
                    text_wrap=text_wrap,
                    fontsize=label_fontsize,
                    ax=ax,
                )
                apply_gridlines(ax, gridlines, alpha=0.3)
                ax.tick_params(labelsize=tick_fontsize)
                apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            # 2. Q-Q Plot
            elif plot_name == "qq":
                stats.probplot(residuals, dist="norm", plot=ax)
                ax.get_lines()[0].set_markerfacecolor(point_kwgs.get("color", "blue"))
                ax.get_lines()[0].set_alpha(point_kwgs.get("alpha", 0.6))
                ax.get_lines()[0].set_markersize(6)
                ax.get_lines()[1].set_color("red")
                ax.get_lines()[1].set_linewidth(2)
                apply_plot_title(
                    None,
                    f"{plot_title_prefix}Normal Q-Q Plot",
                    text_wrap=text_wrap,
                    fontsize=label_fontsize,
                    ax=ax,
                )
                ax.set_xlabel("Theoretical Quantiles", fontsize=label_fontsize)
                ax.set_ylabel("Sample Quantiles", fontsize=label_fontsize)
                apply_gridlines(ax, gridlines, alpha=0.3)
                ax.tick_params(labelsize=tick_fontsize)
                apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            # 3. Scale-Location Plot
            elif plot_name == "scale_location":
                sqrt_abs_resid = np.sqrt(np.abs(standardized_residuals))
                ax.scatter(y_pred_arr, sqrt_abs_resid, **point_kwgs)

                if show_lowess:
                    try:
                        smoothed = lowess(sqrt_abs_resid, y_pred_arr, frac=0.3)
                        ax.plot(smoothed[:, 0], smoothed[:, 1], **lowess_kwgs)
                    except:
                        pass

                if heteroskedasticity_test and het_results:
                    if _should_show_in_resid_legend(legend_kwgs, "het_tests"):
                        for test_name, result in het_results.items():
                            if "error" not in result:
                                label = result["interpretation"]
                                ax.plot(
                                    [],
                                    [],
                                    linestyle="None",
                                    marker="None",
                                    label=label,
                                )

                    legend_fmt_kwgs = _get_resid_legend_formatting_kwgs(
                        legend_kwgs, tick_fontsize
                    )

                    apply_legend(legend_loc=legend_loc, ax=ax, **legend_fmt_kwgs)

                if show_outliers:
                    outlier_indices = np.argsort(sqrt_abs_resid)[-n_outliers:]
                    for i in outlier_indices:
                        ax.annotate(
                            str(i),
                            (y_pred_arr[i], sqrt_abs_resid[i]),
                            fontsize=tick_fontsize - 2,
                            alpha=0.7,
                        )

                ax.set_xlabel("Fitted Values", fontsize=label_fontsize)
                ax.set_ylabel(
                    r"$\sqrt{|\mathrm{Std.\ Residuals}|}$",
                    fontsize=label_fontsize,
                )
                apply_plot_title(
                    None,
                    f"{plot_title_prefix}Scale-Location Plot",
                    fontsize=label_fontsize,
                    text_wrap=text_wrap,
                    ax=ax,
                )
                apply_gridlines(ax, gridlines, alpha=0.3)
                ax.tick_params(labelsize=tick_fontsize)
                apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            # 4. Residuals vs Leverage
            elif plot_name == "leverage":
                if leverage is not None and cooks_d is not None:
                    ax.scatter(leverage, standardized_residuals, **point_kwgs)
                    ax.axhline(y=0, **line_kwgs)

                    x_range = np.linspace(0.001, max(leverage) * 1.1, 100)
                    cook_levels = [0.5, 1.0]
                    colors_cook = ["orange", "red"]

                    for d, color in zip(cook_levels, colors_cook):
                        y_pos = np.sqrt(d * p * (1 - x_range) / x_range)
                        y_neg = -y_pos
                        ax.plot(
                            x_range,
                            y_pos,
                            "--",
                            color=color,
                            alpha=0.5,
                            linewidth=1.5,
                            label=f"Cook's d = {d}",
                        )
                        ax.plot(
                            x_range, y_neg, "--", color=color, alpha=0.5, linewidth=1.5
                        )

                    if show_outliers:
                        outlier_indices = np.argsort(cooks_d)[-n_outliers:]
                        for i in outlier_indices:
                            ax.annotate(
                                str(i),
                                (leverage[i], standardized_residuals[i]),
                                fontsize=tick_fontsize - 2,
                                alpha=0.7,
                            )

                    apply_legend(legend_loc, fontsize=tick_fontsize - 2, ax=ax)

                else:
                    ax.text(
                        0.5,
                        0.5,
                        "Leverage calculation requires\nfeature matrix X",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=label_fontsize,
                    )

                ax.set_xlabel("Leverage", fontsize=label_fontsize)
                ax.set_ylabel("Standardized Residuals", fontsize=label_fontsize)
                apply_plot_title(
                    None,
                    f"{plot_title_prefix}Residuals vs Leverage",
                    text_wrap=text_wrap,
                    fontsize=label_fontsize,
                    ax=ax,
                )
                apply_gridlines(ax, gridlines, alpha=0.3)
                ax.tick_params(labelsize=tick_fontsize)
                apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            # 5. Influence Plot
            elif plot_name == "influence":
                if leverage is not None and cooks_d is not None:
                    studentized_resid = standardized_residuals * np.sqrt(
                        (n - p - 1) / (n - p - standardized_residuals**2)
                    )

                    bubble_size = cooks_d * 5000

                    ax.scatter(
                        leverage,
                        studentized_resid,
                        s=bubble_size,
                        alpha=0.5,
                        edgecolors="black",
                        linewidths=0.5,
                    )

                    ax.axhline(y=0, **line_kwgs)

                    for threshold in [2, -2]:
                        ax.axhline(
                            y=threshold, color="orange", linestyle=":", alpha=0.5
                        )
                    for threshold in [3, -3]:
                        ax.axhline(y=threshold, color="red", linestyle=":", alpha=0.5)

                    if show_outliers:
                        outlier_indices = np.argsort(cooks_d)[-n_outliers:]
                        for i in outlier_indices:
                            ax.annotate(
                                str(i),
                                (leverage[i], studentized_resid[i]),
                                fontsize=tick_fontsize - 2,
                                alpha=0.7,
                            )

                    ax.set_xlabel("Leverage (H Leverage)", fontsize=label_fontsize)
                    ax.set_ylabel("Studentized Residuals", fontsize=label_fontsize)
                    apply_plot_title(
                        None,
                        f"{plot_title_prefix}Influence Plot",
                        text_wrap=text_wrap,
                        fontsize=label_fontsize,
                        ax=ax,
                    )

                else:
                    ax.text(
                        0.5,
                        0.5,
                        "Influence plot requires\nfeature matrix X",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=label_fontsize,
                    )

                apply_gridlines(ax, gridlines, alpha=0.3)
                ax.tick_params(labelsize=tick_fontsize)
                apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            # 6. Histogram
            elif plot_name == "histogram":
                if histogram_type == "density":
                    ax.hist(
                        residuals, bins=30, edgecolor="black", alpha=0.7, density=True
                    )
                    ax.axvline(x=0, **line_kwgs)

                    mu, sigma = residuals.mean(), residuals.std()
                    x = np.linspace(residuals.min(), residuals.max(), 100)
                    ax.plot(
                        x,
                        stats.norm.pdf(x, mu, sigma),
                        color="red",
                        linewidth=2,
                        label="Normal Distribution",
                    )

                    ax.set_xlabel("Residuals", fontsize=label_fontsize)
                    ax.set_ylabel("Density", fontsize=label_fontsize)
                    apply_legend(legend_loc, fontsize=tick_fontsize, ax=ax)

                else:  # histogram_type == "frequency"
                    ax.hist(residuals, bins=30, edgecolor="black", alpha=0.7)
                    ax.axvline(x=0, **line_kwgs)

                    ax.set_xlabel("Residuals", fontsize=label_fontsize)
                    ax.set_ylabel("Frequency", fontsize=label_fontsize)

                apply_plot_title(
                    None,
                    f"{plot_title_prefix}Histogram of Residuals",
                    text_wrap=text_wrap,
                    fontsize=label_fontsize,
                    ax=ax,
                )
                apply_gridlines(ax, gridlines, alpha=0.3)
                ax.tick_params(labelsize=tick_fontsize)
                apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            global_plot_idx += 1

    # Finalize main figure (if created)
    if fig is not None and show_plots:
        for i in range(global_plot_idx, len(axes)):
            axes[i].axis("off")

        if num_models > 1:
            default_title = "Residual Diagnostics: Multiple Models"
        else:
            default_title = f"Residual Diagnostics: {model_title[0]}"

        apply_plot_title(
            suptitle,
            default_title=default_title,
            fontsize=label_fontsize + 2,
            fig=fig,
            suptitle_y=suptitle_y,
        )
        plt.tight_layout()

        plot_type_str = (
            "_".join(plots_to_make)
            if len(plots_to_make) > 1
            else (plots_to_make[0] if plots_to_make else "all")
        )
        save_plot_images(
            f"residuals_{plot_type_str}",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )

        plt.show()

    # Handle "predictors" plot type separately (creates separate figure per model)
    if (
        "predictors" in plot_types
        and X is not None
        and isinstance(X, pd.DataFrame)
        and show_plots
    ):
        for idx, (mod, name) in enumerate(zip(model, model_title)):
            if y_pred is None:
                y_pred_m = mod.predict(X)
            else:
                y_pred_m = y_pred[idx]

            y_true = np.asarray(
                _y_for_model(y, idx, len(model), len(y_pred_m), name)
            ).ravel()
            y_pred_arr = np.asarray(y_pred_m).ravel()
            residuals = y_true - y_pred_arr

            if isinstance(group_category, str) and group_category in X.columns:
                predictor_cols = [col for col in X.columns if col != group_category]
            else:
                predictor_cols = X.columns

            n_predictors = len(predictor_cols)

            if n_cols is not None:
                cols = n_cols
            elif n_predictors <= 3:
                cols = n_predictors
            else:
                cols = 3

            rows = n_rows if n_rows is not None else math.ceil(n_predictors / cols)

            fig, axes = setup_subplots(
                num_models=n_predictors,
                n_cols=cols,
                n_rows=rows,
                figsize=figsize or (5 * cols, 5 * rows),
            )

            for i, col in enumerate(predictor_cols):
                if i < len(axes):
                    ax = axes[i]

                    if group_category is not None:
                        if isinstance(group_category, str) and isinstance(
                            X, pd.DataFrame
                        ):
                            groups = X[group_category]
                        else:
                            groups = pd.Series(group_category)

                        unique_groups = groups.unique()
                        colors = cm.tab10(np.linspace(0, 1, len(unique_groups)))

                        for gidx, group_val in enumerate(unique_groups):
                            mask = groups == group_val
                            plot_kwgs_group = point_kwgs.copy()
                            plot_kwgs_group.update(group_kwgs)

                            if _should_show_in_resid_legend(legend_kwgs, "groups"):
                                plot_kwgs_group["label"] = (
                                    f"{group_val} (n={mask.sum()})"
                                )

                            if "color" in group_kwgs or "c" in group_kwgs:
                                if "c" in group_kwgs and isinstance(
                                    group_kwgs["c"], list
                                ):
                                    plot_kwgs_group["color"] = (
                                        group_kwgs["c"][gidx]
                                        if gidx < len(group_kwgs["c"])
                                        else colors[gidx]
                                    )
                                    plot_kwgs_group.pop("c", None)
                                elif "color" in group_kwgs and isinstance(
                                    group_kwgs["color"], list
                                ):
                                    plot_kwgs_group["color"] = (
                                        group_kwgs["color"][gidx]
                                        if gidx < len(group_kwgs["color"])
                                        else colors[gidx]
                                    )
                            elif "color" not in plot_kwgs_group:
                                plot_kwgs_group["color"] = colors[gidx]

                            ax.scatter(
                                X.loc[mask, col], residuals[mask], **plot_kwgs_group
                            )

                        if not show_centroids:
                            handles, labels_legend = ax.get_legend_handles_labels()
                            if labels_legend:
                                apply_legend(
                                    legend_loc, fontsize=tick_fontsize - 2, ax=ax
                                )
                    else:
                        ax.scatter(X[col], residuals, **point_kwgs)

                    ax.axhline(y=0, **line_kwgs)

                    if show_lowess:
                        try:
                            smoothed = lowess(residuals, X[col], frac=0.3)
                            ax.plot(smoothed[:, 0], smoothed[:, 1], **lowess_kwgs)
                        except:
                            pass

                    if show_centroids:
                        if centroid_type == "groups":
                            if isinstance(group_category, str) and isinstance(
                                X, pd.DataFrame
                            ):
                                groups = X[group_category]
                            else:
                                groups = pd.Series(group_category)

                            unique_groups = groups.unique()
                            colors_group = cm.tab10(
                                np.linspace(0, 1, len(unique_groups))
                            )

                            for gidx, group_val in enumerate(unique_groups):
                                mask = groups == group_val

                                if isinstance(X, pd.DataFrame):
                                    centroid_x = X.loc[mask, col].mean()
                                else:
                                    centroid_x = X[col][mask].mean()

                                centroid_y = residuals[mask].mean()
                                plot_kwgs = centroid_kwgs.copy()

                                if _should_show_in_resid_legend(
                                    legend_kwgs, "centroids"
                                ):
                                    plot_kwgs["label"] = f"{group_val} centroid"

                                if "c" in plot_kwgs:
                                    if isinstance(plot_kwgs["c"], list):
                                        plot_kwgs["color"] = (
                                            plot_kwgs["c"][gidx]
                                            if gidx < len(plot_kwgs["c"])
                                            else colors_group[gidx]
                                        )
                                    else:
                                        plot_kwgs["color"] = plot_kwgs["c"]
                                    plot_kwgs.pop("c")
                                elif "color" not in plot_kwgs:
                                    plot_kwgs["color"] = colors_group[gidx]

                                ax.scatter(centroid_x, centroid_y, **plot_kwgs)

                        else:  # centroid_type == "clusters"
                            clusters = n_clusters if n_clusters is not None else 3
                            data = np.column_stack([X[col], residuals])
                            kmeans = KMeans(
                                n_clusters=clusters,
                                n_init="auto",
                                random_state=kmeans_rstate,
                            )
                            cluster_labels = kmeans.fit_predict(data)
                            colors_cluster = cm.tab10(np.linspace(0, 1, clusters))

                            for cluster_id in range(clusters):
                                mask = cluster_labels == cluster_id

                                if isinstance(X, pd.DataFrame):
                                    centroid_x = X.loc[mask, col].mean()
                                else:
                                    centroid_x = X[col][mask].mean()

                                centroid_y = residuals[mask].mean()
                                plot_kwgs = centroid_kwgs.copy()

                                if _should_show_in_resid_legend(
                                    legend_kwgs, "clusters"
                                ):
                                    plot_kwgs["label"] = (
                                        f"Cluster {cluster_id + 1} (n={mask.sum()})"
                                    )

                                if "c" in plot_kwgs:
                                    if isinstance(plot_kwgs["c"], list):
                                        plot_kwgs["color"] = (
                                            plot_kwgs["c"][cluster_id]
                                            if cluster_id < len(plot_kwgs["c"])
                                            else colors_cluster[cluster_id]
                                        )
                                    else:
                                        plot_kwgs["color"] = plot_kwgs["c"]
                                    plot_kwgs.pop("c")
                                elif "color" not in plot_kwgs:
                                    plot_kwgs["color"] = colors_cluster[cluster_id]

                                ax.scatter(centroid_x, centroid_y, **plot_kwgs)

                        handles, labels_legend = ax.get_legend_handles_labels()
                        if labels_legend:
                            apply_legend(legend_loc, fontsize=tick_fontsize - 2, ax=ax)

                    if heteroskedasticity_test:
                        X_single = (
                            X[[col]].values
                            if isinstance(X, pd.DataFrame)
                            else X[:, i : i + 1]
                        )

                        het_results = check_heteroskedasticity(
                            residuals,
                            X=X_single,
                            y_pred=y_pred_arr,
                            test_type=heteroskedasticity_test,
                            decimals=decimal_places,
                        )

                        if _should_show_in_resid_legend(legend_kwgs, "het_tests"):
                            for _, result in het_results.items():
                                if "error" not in result:
                                    label = result["interpretation"]
                                    ax.plot(
                                        [],
                                        [],
                                        linestyle="None",
                                        marker="None",
                                        label=label,
                                    )

                    handles, labels_legend = ax.get_legend_handles_labels()
                    if labels_legend:
                        apply_legend(legend_loc, fontsize=tick_fontsize - 2, ax=ax)

                    ax.set_xlabel(col, fontsize=label_fontsize)
                    ax.set_ylabel("Residuals", fontsize=label_fontsize)

                    apply_plot_title(
                        None,
                        default_title=f"Residuals vs {col}",
                        text_wrap=text_wrap,
                        fontsize=label_fontsize,
                        ax=ax,
                    )

                    apply_gridlines(ax, gridlines, alpha=0.3)
                    ax.tick_params(labelsize=tick_fontsize)
                    apply_axis_limits(ax, xlim=xlim, ylim=ylim)

            for i in range(n_predictors, len(axes)):
                axes[i].axis("off")

            apply_plot_title(
                suptitle,
                default_title=f"Residual Diagnostics: {name}",
                fontsize=label_fontsize + 2,
                fig=fig,
                suptitle_y=suptitle_y,
            )

            plt.tight_layout()

            name_clean = name.lower().replace(" ", "_")
            save_plot_images(
                f"{name_clean}_residuals_by_predictor",
                save_plot,
                image_path_png,
                image_path_svg,
                image_filename=image_filename,
            )
            plt.show()

    # Return diagnostics if requested
    if return_diagnostics:
        if num_models == 1:
            return all_diagnostics[model_title[0]]
        else:
            return all_diagnostics


################################################################################
################################ combine_plots ##################################
################################################################################


def combine_plots(
    plot_calls,
    n_cols=2,
    n_rows=None,
    figsize=None,
    suptitle=None,
    suptitle_y=0.98,
    label_fontsize=12,
    tick_fontsize=10,
    tight_layout=True,
    hspace=None,
    wspace=None,
    height_ratios=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
):
    """
    Combine multiple model_metrics plotting functions into a single subplot
    figure.

    Each entry in `plot_calls` maps to one panel. The function creates a
    shared figure, pre-allocates one axes per panel, and passes each axes
    to the corresponding plotting function via the `ax` keyword argument.
    Individual plt.show() and save calls inside each function are suppressed
    when an external axes is supplied.

    `label_fontsize` and `tick_fontsize` are injected into each panel
    function automatically if the function accepts those parameters and the
    caller has not already set them explicitly in the panel's kwargs dict.
    Per-panel overrides always take precedence.

    Parameters
    ----------
    plot_calls : list of tuple
        Each tuple is (func, kwargs) where func is any model_metrics
        single-plot function and kwargs is its full argument dictionary.
        Example: [(show_roc_curve, {"y_prob": y_prob, "y": y_test})]
    n_cols : int, default=2
        Number of columns in the subplot grid.
    n_rows : int, optional
        Number of rows. Auto-derived from n_cols if not provided.
    figsize : tuple, optional
        Figure size (width, height). Defaults to (n_cols * 6, n_rows * 5).
    suptitle : str, optional
        Overall figure title. If None, no suptitle is shown.
    suptitle_y : float, default=0.98
        Vertical position of the suptitle (0-1 range).
    label_fontsize : int, default=12
        Font size for axis labels and titles inside each panel, and for the
        suptitle (rendered at label_fontsize + 2). Injected into each panel
        function automatically unless overridden per-panel in plot_calls.
    tick_fontsize : int, default=10
        Font size for tick labels and legend text inside each panel. Injected
        into each panel function automatically unless overridden per-panel in
        plot_calls.
    tight_layout : bool, default=True
        Whether to call plt.tight_layout() before displaying. Ignored when
        hspace or wspace are provided, since constrained_layout is used
        instead and handles per-row legend overflow automatically.
    hspace : float, optional
        Vertical spacing between subplot rows. When provided, switches the
        figure to constrained_layout and applies hspace via
        fig.get_layout_engine().set(). Useful when legend_loc="bottom"
        causes uneven row gaps.
    wspace : float, optional
        Horizontal spacing between subplot columns. Same behavior as hspace.
    height_ratios : list of float, optional
        Relative heights of each row in the subplot grid. Length must equal
        the number of rows. Use to shrink rows with smaller plots (e.g.,
        confusion matrices) and reduce the gap between rows.
        Example: [1, 0.7, 1, 1] shrinks the second row to 70% height.
    save_plot : bool, default=False
        Whether to save the combined figure to disk.
    image_path_png : str, optional
        Path to save PNG output.
    image_path_svg : str, optional
        Path to save SVG output.
    image_filename : str, optional
        Custom filename for the saved image. When provided, saving is
        triggered regardless of save_plot.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If plot_calls is empty.
    TypeError
        If any entry in plot_calls is not a (callable, dict) tuple.
    """
    import inspect

    if not plot_calls:
        raise ValueError("plot_calls must contain at least one (func, kwargs) tuple.")

    for i, entry in enumerate(plot_calls):
        if (
            not isinstance(entry, (tuple, list))
            or len(entry) != 2
            or not callable(entry[0])
            or not isinstance(entry[1], dict)
        ):
            raise TypeError(
                f"plot_calls[{i}] must be a (callable, dict) tuple, "
                f"got {type(entry)}."
            )

    num_plots = len(plot_calls)
    _n_cols = n_cols
    _n_rows = n_rows if n_rows is not None else math.ceil(num_plots / _n_cols)

    use_constrained = hspace is not None or wspace is not None

    gridspec_kw = {}
    if height_ratios is not None:
        gridspec_kw["height_ratios"] = height_ratios

    fig, axes = plt.subplots(
        _n_rows,
        _n_cols,
        figsize=figsize or (_n_cols * 6, _n_rows * 5),
        constrained_layout=use_constrained,
        gridspec_kw=gridspec_kw or None,
    )

    # Always work with a flat list of axes. plt.subplots(1, N) returns an
    # ndarray even when num_plots==1, so never use num_plots to decide —
    # always inspect the axes object itself.
    if hasattr(axes, "flatten"):
        axes_flat = axes.flatten()
    elif hasattr(axes, "__iter__"):
        axes_flat = list(axes)
    else:
        axes_flat = [axes]

    for i, (func, kwargs) in enumerate(plot_calls):
        ax = axes_flat[i]
        try:
            sig = inspect.signature(func)
            merged = dict(kwargs)
            if "label_fontsize" in sig.parameters and "label_fontsize" not in merged:
                merged["label_fontsize"] = label_fontsize
            if "tick_fontsize" in sig.parameters and "tick_fontsize" not in merged:
                merged["tick_fontsize"] = tick_fontsize
            func(**merged, ax=ax)
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                f"Error rendering plot:\n{e}",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color="red",
            )

    # Hide unused axes
    for ax in axes_flat[num_plots:]:
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=label_fontsize + 2, y=suptitle_y)

    if use_constrained:
        # constrained_layout handles per-row legend overflow automatically.
        # hspace/wspace are passed through the layout engine.
        layout_kwgs = {}
        if hspace is not None:
            layout_kwgs["hspace"] = hspace
        if wspace is not None:
            layout_kwgs["wspace"] = wspace
        if layout_kwgs:
            fig.get_layout_engine().set(**layout_kwgs)
    elif tight_layout:
        plt.tight_layout()

    save_plot_images(
        "combined_plots",
        save_plot,
        image_path_png,
        image_path_svg,
        image_filename=image_filename,
        fig=fig,
    )

    plt.show()


def show_cumulative_feature_importance(
    model=None,
    threshold=0.80,
    xlabel="Individual Importance %",
    title=None,
    text_wrap=None,
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    bar_color="steelblue",
    bar_kwgs=None,
    annotation_color="darkred",
    show_annotation=True,
    feature_names=None,
    clean_names=None,
    feature_groups=None,
    column_transformer=None,
    feature_selection_step="feature_selection_RFE",
    preprocessor_step="preprocess_column_transformer_ColumnTransformer",
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
    return_features=False,
    ax=None,
):
    """
    Plot the top features that cumulatively account for a target share of
    total feature importance, annotating each bar with its running cumulative
    percentage.

    Importances are resolved from the final estimator via
    ``get_feature_importance()`` (CatBoost / model_tuner wrapper),
    ``feature_importances_`` (sklearn trees/ensembles), or ``coef_``
    magnitude (linear models), in that order.

    Parameters
    ----------
    model : estimator
        A fitted model wrapper exposing ``get_feature_names()`` (or a nested
        ``estimator.estimator`` pipeline) whose final step exposes one of
        ``get_feature_importance()``, ``feature_importances_``, or ``coef_``.
        Required.
    threshold : float, default=0.80
        Cumulative-importance cutoff. Features are included up to and
        including the one that crosses this share.
    xlabel : str, default="Individual Importance %"
        Label for the x-axis.
    title : str or None, default=None
        Custom title. If None, a default title is used; if "", the title is
        disabled (matches the rest of the ``show_*`` family).
    text_wrap : int, optional
        Maximum width before wrapping the title.
    figsize : tuple, optional
        Figure size. Defaults to a height that scales with the number of
        selected features. Ignored when ``ax`` is provided.
    label_fontsize : int, default=12
        Font size for the title and axis label.
    tick_fontsize : int, default=10
        Font size for tick labels and bar annotations.
    bar_color : str, default="steelblue"
        Bar fill color.
    annotation_color : str, default="darkred"
        Color for the cumulative-percentage annotations.
    show_annotation : bool, default=True
        Whether to annotate each bar with its running cumulative percentage.
        When False, the annotations are omitted and the x-axis is tightened,
        since the extra headroom exists only to fit the annotation text.
    feature_selection_step : str, default="feature_selection_RFE"
        Named-step key used to pull the feature-selection mask, when present.
    preprocessor_step : str, default="preprocess_column_transformer_ColumnTransformer"
        Named-step key used as the fallback source of feature names.
    bar_kwgs : dict, optional
        Extra keyword arguments merged into the bar call (e.g.
        ``{"edgecolor": "black", "linewidth": 2}``); overrides defaults.
    feature_groups : dict, callable, or "auto", optional
        Roll expanded columns (e.g. one-hot levels) up into a parent variable so
        the split importance is summed back together. A dict
        ``{column: parent}``, a callable ``name -> parent``, or ``"auto"`` to
        infer from ``column_transformer``. Unmapped columns keep their own name.
    column_transformer : ColumnTransformer, optional
        Fitted transformer used by ``feature_groups="auto"`` to map output
        columns back to their source columns.
    clean_names : dict or callable, optional
        Display relabeling for the bars and printed summary. A dict
        ``{original_name: label}`` (unmapped names stay as-is) or a callable
        ``name -> label``. Affects display only; ranking and the returned
        DataFrame keep the original feature names.
    save_plot : bool, default=False
        Whether to save the figure. Ignored when ``ax`` is provided.
    image_path_png : str, optional
        Directory for the PNG output.
    image_path_svg : str, optional
        Directory for the SVG output.
    image_filename : str, optional
        Custom filename. When provided, saving is triggered regardless of
        ``save_plot``.
    return_df : bool, default=False
        If True, return the full sorted importance DataFrame.
    ax : matplotlib.axes.Axes, optional
        Existing axis to draw on (e.g. from ``combine_plots``). When provided,
        the function neither saves nor shows the figure.

    Returns
    -------
    pandas.DataFrame or None
        The sorted importance DataFrame if ``return_df=True``, else None.

    Raises
    ------
    ValueError
        If ``model`` is None.
    AttributeError
        If the final estimator exposes no supported importance interface.
    """
    if model is None:
        raise ValueError("`model` must be provided.")

    # --- Rank features (handles wrappers, plain estimators, and pipelines) ---
    importance_df = _rank_features_by_importance(
        model,
        feature_names=feature_names,
        feature_selection_step=feature_selection_step,
        preprocessor_step=preprocessor_step,
    )

    # Optional roll-up of one-hot / expanded columns into their parent variable,
    # summing the split importance back together.
    _group_map = _resolve_feature_groups(
        feature_groups, importance_df["feature"].tolist(), column_transformer
    )
    if _group_map is not None:
        importance_df = _group_importance_df(importance_df, _group_map)

    importance_df["importance_pct"] = (
        importance_df["importance"] / importance_df["importance"].sum()
    )
    importance_df["cumulative_pct"] = importance_df["importance_pct"].cumsum()

    # --- 5. Find the cutoff (include the row that crosses the threshold) ---
    cutoff = importance_df[importance_df["cumulative_pct"] <= threshold]
    n_features = len(cutoff) + 1
    top_features = importance_df.iloc[:n_features].copy()

    # Console summary. Rendered as plain text so it displays correctly outside
    # notebooks too (the original print(...style.format(...)) only shows a
    # Styler repr under print()).
    summary = top_features[["feature", "importance_pct", "cumulative_pct"]].copy()
    summary["feature"] = _clean_feature_labels(summary["feature"], clean_names)
    summary["importance_pct"] = summary["importance_pct"].map("{:.2%}".format)
    summary["cumulative_pct"] = summary["cumulative_pct"].map("{:.2%}".format)
    print(
        f"\n{n_features} features account for {threshold:.0%} "
        f"of total importance:\n"
    )
    print(summary.to_string(index=False))

    # --- Figure lifecycle (matches the show_* family) ---
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (10, max(4, n_features * 0.6)))
        _created_fig = True
    else:
        fig = ax.get_figure()
        _created_fig = False

    features_rev = _clean_feature_labels(
        top_features["feature"][::-1].values, clean_names
    )
    importance_rev = top_features["importance_pct"][::-1].values
    cumulative_rev = top_features["cumulative_pct"][::-1].values

    y_pos = np.arange(len(features_rev))

    _bar_style = {"color": bar_color}
    _bar_style.update(bar_kwgs or {})
    ax.barh(y_pos, importance_rev, align="center", **_bar_style)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features_rev, fontsize=tick_fontsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    apply_plot_title(
        title,
        default_title=(
            f"Top {n_features} features ({threshold:.0%} cumulative importance)"
        ),
        text_wrap=text_wrap,
        fontsize=label_fontsize,
        ax=ax,
    )

    # Annotate each bar with its cumulative %
    if show_annotation:
        for i, (imp, cum) in enumerate(zip(importance_rev, cumulative_rev)):
            ax.text(
                imp + 0.003,
                i,
                f"cumulative: {cum:.1%}",
                va="center",
                ha="left",
                fontsize=tick_fontsize - 1,
                color=annotation_color,
                fontweight="bold",
            )
        ax.set_xlim(0, importance_rev.max() * 1.5)  # room for annotations
    else:
        ax.set_xlim(0, importance_rev.max() * 1.05)  # snug when no annotations

    if _created_fig:
        plt.tight_layout()
        save_plot_images(
            "cumulative_feature_importance",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
            fig=fig,
        )
        plt.show()

    # `top_features` are the selected features within the threshold; return
    # their original names (not cleaned) so they stay usable for indexing X.
    selected = top_features["feature"].tolist()
    if return_features and return_df:
        return {"features": selected, "df": importance_df}
    if return_features:
        return selected
    if return_df:
        return importance_df


def show_feature_pareto(
    model=None,
    threshold=0.80,
    display="bars",
    top_n=None,
    feature_names=None,
    clean_names=None,
    feature_groups=None,
    column_transformer=None,
    feature_selection_step="feature_selection_RFE",
    preprocessor_step="preprocess_column_transformer_ColumnTransformer",
    title=None,
    text_wrap=None,
    xlabel="Feature",
    bar_ylabel="Individual importance %",
    line_ylabel="Cumulative %",
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    bar_color="steelblue",
    line_color="darkred",
    bar_kwgs=None,
    curve_kwgs=None,
    threshold_kwgs=None,
    smooth=True,
    xtick_rotation=45,
    mark_threshold=True,
    legend_loc="center right",
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
    return_features=False,
    ax=None,
):
    """
    Pareto chart of feature importance: descending individual-importance bars on
    the left axis with a smooth cumulative-importance curve on the right axis,
    plus a threshold reference line and its crossover marker.

    Shares the ranking and label helpers with ``show_cumulative_feature_importance``,
    so it works with model_tuner wrappers, plain sklearn estimators, and
    pipelines, and honors ``feature_names`` / ``clean_names`` the same way.

    Parameters
    ----------
    model : estimator
        Fitted model or wrapper. Required.
    threshold : float, default=0.80
        Cumulative reference level (drawn as a horizontal line; crossover marked).
    display : {"bars", "curve"}, default="bars"
        "bars" is the classic Pareto: descending importance bars with a
        cumulative curve on a right axis. "curve" is the concentration-curve
        form: cumulative % of features on x versus cumulative % of importance on
        y, one smooth curve from the origin, no bars, with a diagonal marking
        uniform importance.
    top_n : int, optional
        Show only the top-N features (recommended for wide models). Cumulative
        percentages remain relative to all features.
    feature_names : sequence, optional
        Explicit names when the model does not carry them.
    feature_groups : dict, callable, or "auto", optional
        Roll expanded columns (e.g. one-hot levels) up into a parent variable so
        the split importance is summed back together. A dict
        ``{column: parent}``, a callable ``name -> parent``, or ``"auto"`` to
        infer from ``column_transformer``. Unmapped columns keep their own name.
    column_transformer : ColumnTransformer, optional
        Fitted transformer used by ``feature_groups="auto"`` to map output
        columns back to their source columns.
    clean_names : dict or callable, optional
        Display relabeling for the x-axis tick labels (dict ``{orig: label}`` or
        callable). Display only.
    bar_kwgs : dict, optional
        Extra keyword arguments merged into the bar call (bars mode).
    curve_kwgs : dict, optional
        Extra keyword arguments merged into the cumulative curve, e.g.
        ``{"linewidth": 3}`` to thicken it; overrides the defaults.
    threshold_kwgs : dict, optional
        Extra keyword arguments merged into the threshold and crossover
        guide lines, e.g. ``{"linewidth": 2}``; overrides the defaults.
    smooth : bool, default=True
        Smooth the cumulative curve with a monotone PCHIP interpolation. Falls
        back to a straight polyline when there are too few points or SciPy is
        unavailable.
    mark_threshold : bool, default=True
        Draw the threshold reference line and the crossover guide line, and print
        a one-line console summary of how many features reach ``threshold``. The
        count is printed rather than annotated on the plot to avoid crowding the
        crossover.
    return_df : bool, default=False
        Return the sorted importance DataFrame (feature, importance,
        importance_pct, cumulative_pct).
    ax : matplotlib.axes.Axes, optional
        Existing axis (e.g. from ``combine_plots``); a twin axis is created on
        it and the function neither saves nor shows.

    Returns
    -------
    pandas.DataFrame or None
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if model is None:
        raise ValueError("`model` must be provided.")

    importance_df = _rank_features_by_importance(
        model,
        feature_names=feature_names,
        feature_selection_step=feature_selection_step,
        preprocessor_step=preprocessor_step,
    )

    # Optional roll-up of one-hot / expanded columns into their parent variable.
    _group_map = _resolve_feature_groups(
        feature_groups, importance_df["feature"].tolist(), column_transformer
    )
    if _group_map is not None:
        importance_df = _group_importance_df(importance_df, _group_map)

    total = importance_df["importance"].sum()
    importance_df["importance_pct"] = importance_df["importance"] / total
    importance_df["cumulative_pct"] = importance_df["importance_pct"].cumsum()

    if display not in ("bars", "curve"):
        raise ValueError(f"display must be 'bars' or 'curve', got {display!r}.")

    plot_df = importance_df if top_n is None else importance_df.iloc[:top_n].copy()
    n_total = len(importance_df)
    n = len(plot_df)
    x = np.arange(n)
    labels = _clean_feature_labels(plot_df["feature"].values, clean_names)
    ind = plot_df["importance_pct"].values
    cum = plot_df["cumulative_pct"].values

    # Console summary (kept off the plot to avoid crowding the crossover).
    if mark_threshold:
        _reached = np.where(importance_df["cumulative_pct"].values >= threshold)[0]
        _n_reach = int(_reached[0]) + 1 if len(_reached) else len(importance_df)
        print(
            f"\n{_n_reach} features reach {threshold:.0%} of cumulative importance.\n"
        )

    # --- Figure lifecycle (matches the show_* family) ---
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (max(7, n * 0.7), 5))
        _created_fig = True
    else:
        fig = ax.get_figure()
        _created_fig = False

    if display == "bars":
        # Left axis: individual-importance bars
        _bar_style = {"color": bar_color, "width": 0.8}
        _bar_style.update(bar_kwgs or {})
        ax.bar(x, ind, **_bar_style)
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.set_ylabel(bar_ylabel, fontsize=label_fontsize, color=bar_color)
        ax.set_xticks(x)
        ax.set_xticklabels(
            labels, rotation=xtick_rotation, ha="right", fontsize=tick_fontsize
        )
        ax.tick_params(axis="y", labelsize=tick_fontsize, labelcolor=bar_color)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", alpha=0.3)

        # Right axis: cumulative-importance curve
        ax2 = ax.twinx()
        xs, ys = x, cum
        if smooth and n >= 3:
            try:
                from scipy.interpolate import PchipInterpolator

                xs = np.linspace(x.min(), x.max(), 200)
                ys = PchipInterpolator(x, cum)(xs)
            except Exception:
                xs, ys = x, cum
        _curve_style = {"color": line_color, "linewidth": 2}
        _curve_style.update(curve_kwgs or {})
        ax2.plot(xs, ys, **_curve_style)
        ax2.plot(x, cum, "o", color=_curve_style.get("color", line_color), markersize=5)
        ax2.set_ylabel(line_ylabel, fontsize=label_fontsize, color=line_color)
        ax2.set_ylim(0, 1.02)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax2.tick_params(axis="y", labelsize=tick_fontsize, labelcolor=line_color)

        if mark_threshold:
            _thr_style = {"color": "black", "linewidth": 1, "linestyle": "--"}
            _thr_style.update(threshold_kwgs or {})
            ax2.axhline(threshold, **_thr_style)
            crossed = np.where(cum >= threshold)[0]
            if len(crossed):
                k = int(crossed[0])
                ax.axvline(k, **_thr_style)

        legend_ax = ax2
        handles = [
            Patch(color=bar_color, label=bar_ylabel),
            Line2D([0], [0], color=line_color, marker="o", label=line_ylabel),
        ]

    else:  # display == "curve": percent-percent concentration curve, no bars
        # x = cumulative fraction of features, y = cumulative fraction of
        # importance, both starting at the origin.
        fx = np.concatenate([[0.0], (np.arange(n) + 1) / n_total])
        fy = np.concatenate([[0.0], cum])
        cxs, cys = fx, fy
        if smooth and len(fx) >= 3:
            try:
                from scipy.interpolate import PchipInterpolator

                cxs = np.linspace(0.0, fx.max(), 200)
                cys = PchipInterpolator(fx, fy)(cxs)
            except Exception:
                cxs, cys = fx, fy
        ax.plot(
            [0, 1],
            [0, 1],
            color="gray",
            linestyle=":",
            linewidth=1,
            label="Uniform importance",
        )
        _curve_style = {"color": line_color, "linewidth": 2}
        _curve_style.update(curve_kwgs or {})
        ax.plot(cxs, cys, label="Cumulative importance", **_curve_style)
        ax.plot(fx, fy, "o", color=_curve_style.get("color", line_color), markersize=4)
        ax.set_xlabel("Cumulative % of features", fontsize=label_fontsize)
        ax.set_ylabel("Cumulative % of importance", fontsize=label_fontsize)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.tick_params(labelsize=tick_fontsize)
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.3)

        if mark_threshold:
            crossed = np.where(cum >= threshold)[0]
            if len(crossed):
                k = int(crossed[0])
                fx_cross = (k + 1) / n_total
                _thr_style = {"color": "black", "linewidth": 1, "linestyle": "--"}
                _thr_style.update(threshold_kwgs or {})
                ax.axhline(threshold, **_thr_style)
                ax.axvline(fx_cross, **_thr_style)

        legend_ax = ax
        handles = None

    apply_plot_title(
        title,
        default_title=f"Feature Importance Pareto ({threshold:.0%} reference)",
        text_wrap=text_wrap,
        fontsize=label_fontsize,
        ax=ax,
    )

    if handles is not None:
        apply_legend(
            legend_loc=legend_loc,
            fontsize=tick_fontsize,
            ax=legend_ax,
            handles=handles,
            labels=[h.get_label() for h in handles],
        )
    else:
        apply_legend(legend_loc=legend_loc, fontsize=tick_fontsize, ax=legend_ax)

    if _created_fig:
        plt.tight_layout()
        save_plot_images(
            "feature_pareto",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
            fig=fig,
        )
        plt.show()

    # Selected features = those up to and including the threshold crossover.
    _crossed = np.where(importance_df["cumulative_pct"].values >= threshold)[0]
    _k = int(_crossed[0]) + 1 if len(_crossed) else len(importance_df)
    selected = importance_df["feature"].iloc[:_k].tolist()
    if return_features and return_df:
        return {"features": selected, "df": importance_df}
    if return_features:
        return selected
    if return_df:
        return importance_df


def show_cumulative_feature_performance(
    model=None,
    X=None,
    y=None,
    y_probs=None,
    scores_df=None,
    metrics=None,
    task="auto",
    display="absolute",
    x_as_percent=False,
    smooth=False,
    threshold=0.5,
    proba_func=None,
    step=1,
    progress=True,
    order=None,
    feature_groups=None,
    column_transformer=None,
    feature_selection_step="feature_selection_RFE",
    preprocessor_step="preprocess_column_transformer_ColumnTransformer",
    missing_value=np.nan,
    title=None,
    text_wrap=None,
    xlabel="Number of top features retained",
    ylabel="Score",
    figsize=None,
    xlim=None,
    ylim=None,
    label_fontsize=12,
    tick_fontsize=10,
    legend_loc="best",
    curve_kwgs=None,
    marker_kwgs=None,
    retain_kwgs=None,
    retain_marker=True,
    retain=None,
    retain_threshold=None,
    retain_metric=None,
    retention_levels=(0.90, 0.95, 0.99),
    return_retention=False,
    include_retained_pct=False,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
    return_features=False,
    ax=None,
):
    """
    Trace a fitted model's performance as it is restricted to its top-k most
    important features, WITHOUT retraining. Excluded features are set to
    ``missing_value`` (NaN) and the fixed model is re-scored, so the model must
    handle missing values natively (CatBoost, XGBoost, HistGradientBoosting).

    Works for classification and regression, supports score-, threshold-, and
    regression-based metrics, and can return both the raw per-k scores and a
    retention summary (how many features retain what fraction of full-model
    performance).

    Parameters
    ----------
    model : estimator, optional
        Fitted model / wrapper. Uses ``predict_proba`` for classification and
        ``predict`` for regression. Provide exactly one of ``model`` (+ ``X``),
        ``y_probs``, or ``scores_df``.
    X : pandas.DataFrame, optional
        Evaluation features for the ablation mode. Columns must match the
        ranked feature names.
    y : array-like
        True labels/targets. Required with ``model`` or ``y_probs``; not used
        with ``scores_df``.
    y_probs : dict, optional
        Precomputed-predictions mode: maps feature-count to a prediction vector
        (positive-class probabilities for classification, predicted values for
        regression), e.g. ``{1: pred_top1, 2: pred_top2, ...}``. Every vector
        must be the same length as ``y``. When given, the model/X are unused and
        no ablation runs.
    scores_df : pandas.DataFrame, optional
        Precomputed-scores mode: a per-k scores table previously returned by
        this function with ``return_df=True`` (an ``n_features`` column plus one
        column per metric label). The sweep is skipped and the curve is redrawn
        from the table, so plot options, retention levels, or retain markers can
        be changed without rerunning the ablation. ``model``, ``X``, ``y``, and
        ``y_probs`` are not used. A ``features`` column, if present, is carried
        through (stringified lists, as read back from CSV, are parsed) and
        enables ``return_features``. Existing ``"(% of full)"`` columns are
        dropped and recomputed when ``include_retained_pct=True``.
    metrics : sequence of str or callable, optional
        Metrics to trace. Strings resolve against the built-in registry
        (classification: roc_auc, average_precision, brier, precision, recall,
        f1, accuracy; regression: r2, mae, rmse, mse). Callables take
        ``(y_true, y_score)``. Defaults to the task's standard set. With
        ``scores_df``, metrics may be registry keys or column labels (e.g.
        "ROC AUC"), callables are not accepted, and the default is every
        registry metric present in the table.
    task : {"auto", "classification", "regression"}, default="auto"
        Auto-detected from the requested metrics, then from the model
        (``predict_proba`` implies classification).
    display : {"absolute", "cumulative_gains"}, default="absolute"
        "absolute" plots raw metric values against feature count.
        "cumulative_gains" plots each metric as a fraction of its full-model
        value (retained performance), rising toward a 100% ceiling, which is
        the cumulative-gains flavor of the same sweep. In "absolute" mode, when
        R2 is plotted alongside error metrics (MAE, RMSE), R2 is placed on a
        separate right-hand axis so its ~[0, 1] range stays legible next to the
        target-unit error metrics.
    x_as_percent : bool, default=False
        Plot the x-axis as the cumulative fraction of all features (0-100%)
        instead of a raw feature count. Combines with either ``display`` mode.
    curve_kwgs : dict, optional
        Line styling. Either a flat dict applied to every curve (e.g.
        ``{"linewidth": 3}``) or a per-metric mapping keyed by input metric name
        (e.g. ``{"roc_auc": {"color": "navy", "linewidth": 3},
        "average_precision": {"color": "orange"}}``). Per-metric is detected when
        all values are dicts. An explicit per-metric ``color`` overrides the
        automatic color assignment used by the R2 split.
    marker_kwgs : dict, optional
        Marker styling for the points, in the same flat-or-per-metric form as
        ``curve_kwgs`` (e.g. ``{"marker": "^", "markersize": 9}`` for all curves,
        or ``{"roc_auc": {"marker": "^"}, "average_precision": {"marker": "s"}}``
        per metric). Defaults to a size-5 circle that inherits each line's color.
    retain_kwgs : dict, optional
        Extra keyword arguments merged into the retain-threshold marker
        lines, e.g. ``{"linewidth": 2}``; overrides the defaults.
    retain_marker : {True, False, "line", "label"}, default=True
        What to draw at the retain threshold. True draws the dashed marker
        line(s) and the text label (e.g. "162 feats retain 98% of ROC AUC"),
        "line" draws only the line(s), "label" only the text, and False
        neither. The threshold is still applied to ``return_features`` and the
        returned outputs either way.
    smooth : bool, default=False
        Smooth each metric curve with a monotone PCHIP interpolation (markers
        stay on the real points). Falls back to straight segments with too few
        points or without SciPy. Pairs naturally with ``x_as_percent=True``.
    threshold : float, default=0.5
        Probability cutoff used to binarize scores for label-based metrics
        (precision, recall, f1, accuracy).
    proba_func : callable, optional
        Custom function returning scores/predictions for a given X. Overrides
        the model's own ``predict_proba`` / ``predict``. The ablation mode still
        requires ``model`` to be passed, since it selects that mode and supplies
        the feature ranking; the model's own predict methods simply go unused.
    step : int, default=1
        Evaluate every ``step`` features; the full count is always included.
    progress : bool, default=True
        Show a tqdm progress bar over the ablation sweep. Each step is one full
        re-score of the evaluation set, so on a wide model the sweep can run for
        a long time with no other output. Requires tqdm; without it a
        UserWarning is issued and the sweep runs unbarred. No effect in the
        ``y_probs`` path, which performs no sweep.
    order : sequence of str, optional
        Explicit feature ordering (highest importance first). May be a subset of
        X's columns: any feature not listed is treated as below the cut and is
        blanked at every k, so ``n_features`` always means "exactly these k
        features are retained, everything else is held out".
    feature_groups : dict, callable, or "auto", optional
        Roll expanded columns (e.g. one-hot levels) up into a parent variable.
        Each sweep step then adds a whole variable instead of a single category
        level, and blanking a group blanks all of its member columns together,
        so ``n_features`` counts variables you would actually have to collect.
        A dict ``{column: parent}``, a callable, or ``"auto"`` (requires
        ``column_transformer``).
    column_transformer : ColumnTransformer, optional
        Fitted transformer used by ``feature_groups="auto"`` to map output
        columns back to their source columns.
    feature_selection_step : str, default="feature_selection_RFE"
        Name of the feature-selection step to look for inside a pipeline when
        deriving the importance ranking. Only used when ``order`` is None.
    preprocessor_step : str, default="preprocess_column_transformer_ColumnTransformer"
        Name of the preprocessing step to look for inside a pipeline when
        mapping ranked features back to their names. Only used when ``order``
        is None.
    missing_value : scalar, default=numpy.nan
        Value written into excluded columns. When every column of X is numeric
        and this value is castable to float, the sweep uses a faster buffer-based
        blanking path; otherwise it falls back to a per-step copy of X.
    title : str or None, default=None
        Custom plot title. None uses the default; "" disables the title.
    text_wrap : int, optional
        Character width at which the title is wrapped.
    xlabel : str, default="Number of top features retained"
        X-axis label. Left at the default with ``x_as_percent=True``, it becomes
        "Cumulative % of features".
    ylabel : str, default="Score"
        Y-axis label. Left at the default with ``display="cumulative_gains"``,
        it becomes "% of full-model performance".
    figsize : tuple, optional
        Figure size, default (8, 5). Ignored when ``ax`` is supplied.
    xlim : tuple, optional
        X-axis limits as ``(min, max)``. In feature-count units, or in
        fractions (0-1) when ``x_as_percent=True``.
    ylim : tuple, optional
        Y-axis limits as ``(min, max)``, in the plotted units: raw metric
        values for ``display="absolute"``, fractions (0-1) of full-model
        performance for ``"cumulative_gains"``. With the R2 split, applies to
        the left-hand axis only.
    label_fontsize : int, default=12
        Font size for the title and axis labels.
    tick_fontsize : int, default=10
        Font size for tick labels, the legend, and the retain annotation.
    legend_loc : str, default="best"
        Legend location passed to ``apply_legend``.
    save_plot : bool, default=False
        Save the figure via ``save_plot_images``. Ignored when ``ax`` is
        supplied, since the caller owns the figure.
    image_path_png : str, optional
        Directory for the PNG output.
    image_path_svg : str, optional
        Directory for the SVG output.
    image_filename : str, optional
        Base filename for the saved figure; defaults to
        "cumulative_feature_performance".
    retain : dict, optional
        Convenience that couples the metric and its threshold into one mapping,
        e.g. ``{"average_precision": 0.98}`` for "98% of full-model average
        precision". Currently one entry (a single marker); the value is a
        fraction of full-model performance. Passing ``retain_metric`` or
        ``retain_threshold`` alongside it raises ValueError.
    retain_threshold : float, optional
        If set, annotates the smallest k retaining this fraction of the full
        score on ``retain_metric``. Raises ValueError if ``retain`` is also
        given.
    retain_metric : str, optional
        Metric for the retain-threshold marker. Defaults to the first
        higher-is-better metric. Raises ValueError if ``retain`` is also given.
    retention_levels : sequence of float, default=(0.90, 0.95, 0.99)
        Levels used to build the retention summary table.
    return_retention : bool, default=False
        If True, compute and return the retention summary (min features to
        retain each level, per metric).
    include_retained_pct : bool, default=False
        If True, add a ``"<metric> (% of full)"`` column per metric to the scores
        table, giving each score as a percentage of its full-model value. Makes
        "how many features retain what share of performance" readable directly
        from the table (e.g. ``df[df["ROC AUC (% of full)"] >= 95]``).
        Lower-is-better metrics are inverted so 100% always means "matches the
        full-feature model". Note the floor differs by metric: an ROC AUC of 0.5
        is chance, not zero, so a percentage near 50% there indicates no skill
        rather than half the performance.
    return_df : bool, default=False
        If True, return the raw per-k scores table. In model mode the table also
        includes a ``features`` column giving the ordered top-k feature names for
        each row, so the exact set behind any score can be read off directly
        (e.g. ``df.loc[df["ROC AUC"] >= 0.84, "features"].iloc[0]``). The
        ``features`` column is absent in the ``y_probs`` path, which has no names.
    return_features : bool, default=False
        If True, return the selected feature list: the top-k features that reach
        ``retain_threshold`` on the primary metric, or the full importance-ranked
        list when ``retain_threshold`` is None. Model mode, or ``scores_df`` with
        a ``features`` column (the y_probs path has no feature names).
    ax : matplotlib.axes.Axes, optional
        Existing axis (e.g. from ``combine_plots``); suppresses save/show.

    Returns
    -------
    pandas.DataFrame, list, dict, or None
        With a single flag set, returns that object directly (scores DataFrame,
        retention DataFrame, or feature list). With several set, returns a dict
        keyed by ``"scores"``, ``"retention"``, and/or ``"features"``. With none
        set, returns None.
    """
    if sum(v is not None for v in (model, y_probs, scores_df)) != 1:
        raise ValueError(
            "Provide exactly one of `model` (+ `X`, for the internal "
            "NaN-ablation sweep), `y_probs` (precomputed per-k predictions), "
            "or `scores_df` (a precomputed per-k scores table)."
        )
    if scores_df is None and y is None:
        raise ValueError("`y` (true labels/targets) is required.")

    if scores_df is not None:
        # Mode C resolves metrics against the table's columns: a registry key
        # ("roc_auc") or the column label it produces ("ROC AUC").
        if not isinstance(scores_df, pd.DataFrame) or "n_features" not in scores_df:
            raise ValueError(
                "`scores_df` must be a DataFrame with an 'n_features' column."
            )
        _label_to_entry = {v[0]: v for v in _ALL_METRICS.values()}
        if metrics is None:
            metrics = [lbl for lbl in _label_to_entry if lbl in scores_df.columns]
            if not metrics:
                raise ValueError("scores_df has no recognized metric columns.")
        resolved = []  # (label, func, higher_is_better, kind)
        for m in metrics:
            entry = (
                None
                if callable(m)
                else (_ALL_METRICS.get(m) or _label_to_entry.get(m))
            )
            if entry is None or entry[0] not in scores_df.columns:
                available = [
                    lbl for lbl in _label_to_entry if lbl in scores_df.columns
                ]
                raise ValueError(
                    f"Metric {m!r} not found in scores_df. Available: {available}."
                )
            resolved.append(entry)
    else:
        task = _resolve_task(task, model, metrics)
        if metrics is None:
            metrics = _DEFAULT_METRICS[task]
        _validate_metrics_for_task(metrics, task)

        # binary-only for classification: the sweep scores the positive class
        if task == "classification":
            _reject_multiclass("show_cumulative_feature_performance", y=y)

        # --- Resolve metrics (shared by modes A and B) ---
        resolved = []  # (label, func, higher_is_better, kind)
        for m in metrics:
            if callable(m):
                kind = "value" if task == "regression" else "score"
                resolved.append((getattr(m, "__name__", "metric"), m, True, kind))
            elif m in _ALL_METRICS:
                resolved.append(_ALL_METRICS[m])
            else:
                raise ValueError(f"Unknown metric '{m}'. Known: {list(_ALL_METRICS)}")

    def _score_row(k, scores):
        scores = np.asarray(scores)
        row = {"n_features": k}
        for label, func, _, kind in resolved:
            if kind == "label":
                preds = (scores >= threshold).astype(int)
                row[label] = func(y, preds)
            else:
                row[label] = func(y, scores)
        return row

    # Feature ranking is available in model mode (Mode B), or in Mode C when the
    # table carries a `features` column; stays None in the y_probs path, which
    # has no feature names.
    ordered_features = None

    # ================================================================== #
    # Mode C: precomputed scores table                                   #
    # ================================================================== #
    if scores_df is not None:
        _keep_cols = ["n_features"] + [label for label, *_ in resolved]
        if "features" in scores_df.columns:
            _keep_cols.append("features")
        results_df = (
            scores_df[_keep_cols].sort_values("n_features").reset_index(drop=True)
        )
        if "features" in results_df.columns:
            # A table read back from CSV holds the lists as strings.
            results_df["features"] = [
                ast.literal_eval(f) if isinstance(f, str) else list(f)
                for f in results_df["features"]
            ]
            ordered_features = list(results_df["features"].iloc[-1])

    # ================================================================== #
    # Mode A: precomputed predictions                                    #
    # ================================================================== #
    elif y_probs is not None:
        if not isinstance(y_probs, dict):
            raise TypeError(
                "y_probs must be a dict mapping n_features (int) to a "
                "prediction array, e.g. {1: pred_1, 2: pred_2, ...}."
            )
        # Catch a length mismatch here, where the offending key can be named,
        # rather than letting it surface as an opaque error inside a metric.
        _n_y = len(np.asarray(y))
        for _k, _pred in y_probs.items():
            _n_pred = len(np.asarray(_pred))
            if _n_pred != _n_y:
                raise ValueError(
                    f"y_probs[{_k!r}] has length {_n_pred}, which does not match "
                    f"len(y) = {_n_y}."
                )
        results_df = pd.DataFrame([_score_row(k, y_probs[k]) for k in sorted(y_probs)])

    # ================================================================== #
    # Mode B: model + X, NaN-ablation sweep                              #
    # ================================================================== #
    else:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "X must be a pandas DataFrame so features can be blanked by name."
            )
        _rank_df = None
        if order is not None:
            ordered_features = list(order)
        else:
            _rank_df = _rank_features_by_importance(
                model,
                feature_selection_step=feature_selection_step,
                preprocessor_step=preprocessor_step,
            )
            ordered_features = _rank_df["feature"].tolist()

        # Optional grouping: roll one-hot / expanded columns up to their parent
        # variable so each step of the sweep adds a whole variable rather than a
        # single category level. `ordered_features` then holds group names, and
        # blanking a group blanks all of its member columns together.
        _group_map = _resolve_feature_groups(
            feature_groups, list(X.columns), column_transformer
        )
        if _group_map is not None:
            if _rank_df is None:
                # explicit `order` given: collapse it to groups, first occurrence wins
                _seen, _groups = set(), []
                for f in ordered_features:
                    g = _group_map.get(f, f)
                    if g not in _seen:
                        _seen.add(g)
                        _groups.append(g)
                ordered_features = _groups
            else:
                ordered_features = _group_importance_df(_rank_df, _group_map)[
                    "feature"
                ].tolist()

        # Validate against X: grouped names are validated via their members.
        _check = (
            _expand_groups(ordered_features, _group_map)
            if _group_map is not None
            else ordered_features
        )
        missing = [f for f in _check if f not in X.columns]
        if missing:
            raise ValueError(
                "These ranked features are not columns of X, so they cannot be "
                f"blanked: {missing[:5]}{' ...' if len(missing) > 5 else ''}. "
                "NaN-ablation requires the model's features to be the columns of X."
            )

        def _predict(X_in):
            if proba_func is not None:
                return np.asarray(proba_func(X_in))
            if task == "regression":
                return np.asarray(model.predict(X_in))
            p = np.asarray(model.predict_proba(X_in))
            return p[:, 1] if p.ndim == 2 else p

        n_total = len(ordered_features)
        ks = list(range(step, n_total, step))
        if n_total not in ks:
            ks.append(n_total)

        # Features of X that never appear in the ranking (possible when an
        # explicit, partial `order` is given) are never retained: they are
        # blanked at every k. Otherwise they would silently stay in play and the
        # sweep would score far more than the k features it reports.
        _ranked_cols = set(
            _expand_groups(ordered_features, _group_map)
            if _group_map is not None
            else ordered_features
        )
        _unlisted = [c for c in X.columns if c not in _ranked_cols]
        if _unlisted:
            print(
                f"\nNote: {len(_unlisted)} feature(s) of X are not in the "
                "ranking and are held out (blanked) at every step.\n"
            )

        # The retained set only grows with k, so an all-blank buffer plus a
        # write-back of the newly retained columns is equivalent to copying X
        # and blanking the complement, at a fraction of the cost: the work per
        # step scales with the columns added rather than the full width of X.
        # The buffer is float, so this path needs every column of X to be
        # numeric and `missing_value` to be castable to float; anything else
        # (a categorical or object column, a sentinel string, None) falls back
        # to the copy-based path, which blanks column by column and preserves
        # each non-numeric column's dtype.
        try:
            _fill = float(missing_value)
        except (TypeError, ValueError):
            _fill = None
        _fast = _fill is not None and all(
            pd.api.types.is_numeric_dtype(dt) for dt in X.dtypes
        )
        if _fast:
            _cols = list(X.columns)
            _col_pos = {c: i for i, c in enumerate(_cols)}
            _base = X.to_numpy(dtype=float, copy=False)
            _buf = np.full(_base.shape, _fill, dtype=float)

        _iter = ks
        if progress:
            try:
                from tqdm.auto import tqdm

                _iter = tqdm(ks, desc="feature sweep", unit="step", total=len(ks))
            except ImportError:
                warnings.warn(
                    "progress=True requires tqdm, which is not installed; "
                    "running the sweep without a progress bar.",
                    UserWarning,
                    stacklevel=2,
                )

        rows = []
        _prev = 0
        for k in _iter:
            if _fast:
                # restore only the features newly promoted into the top-k
                _new = (
                    _expand_groups(ordered_features[_prev:k], _group_map)
                    if _group_map is not None
                    else ordered_features[_prev:k]
                )
                _pos = [_col_pos[c] for c in _new]
                if _pos:
                    _buf[:, _pos] = _base[:, _pos]
                X_k = pd.DataFrame(_buf, columns=_cols, index=X.index, copy=False)
            else:
                X_k = X.copy()
                # Retain exactly the top-k (expanded through groups); blank the rest.
                _keep = set(
                    _expand_groups(ordered_features[:k], _group_map)
                    if _group_map is not None
                    else ordered_features[:k]
                )
                for col in X.columns:
                    if col in _keep:
                        continue
                    _dt = X[col].dtype
                    if pd.api.types.is_numeric_dtype(_dt):
                        X_k[col] = missing_value
                    else:
                        # A plain scalar assignment replaces the whole column and
                        # drops its dtype (a Categorical becomes float64 NaN),
                        # which breaks models that were fitted with declared
                        # categorical features. Cast the blank column back.
                        X_k[col] = pd.Series(
                            missing_value, index=X.index, dtype=object
                        ).astype(_dt)

            row = _score_row(k, _predict(X_k))
            row["features"] = list(ordered_features[:k])  # the top-k retained, in order
            rows.append(row)
            _prev = k

        results_df = pd.DataFrame(rows)

    if retain_marker not in (True, False, "line", "label"):
        raise ValueError(
            "retain_marker must be True, False, 'line', or 'label', got "
            f"{retain_marker!r}."
        )

    if display not in ("absolute", "cumulative_gains"):
        raise ValueError(
            f"display must be 'absolute' or 'cumulative_gains', got {display!r}."
        )

    # `retain` is a convenience that couples the metric and its threshold into one
    # dict, e.g. retain={"average_precision": 0.98}. Single-key semantics for now
    # (one marker); the threshold is a fraction of full-model performance,
    # matching `retain_threshold`. Passing it alongside the separate
    # `retain_metric` / `retain_threshold` arguments is an error.
    if retain is not None:
        if retain_threshold is not None or retain_metric is not None:
            raise ValueError(
                "Pass either `retain` (the dict form) or the separate "
                "`retain_threshold` / `retain_metric` arguments, not both."
            )
        if not isinstance(retain, dict) or not retain:
            raise ValueError(
                "`retain` must be a non-empty dict mapping a metric to a "
                "threshold, e.g. {'average_precision': 0.98}."
            )
        if len(retain) > 1:
            raise ValueError(
                "`retain` currently supports a single metric, got "
                f"{list(retain)}. Pass one entry, e.g. {{'roc_auc': 0.98}}."
            )
        retain_metric, retain_threshold = next(iter(retain.items()))

    # Validate the retain metric (from either `retain` or `retain_metric`) is
    # actually being evaluated, so a typo fails loudly instead of silently
    # skipping the marker or raising an opaque KeyError later.
    if retain_metric is not None:
        _valid_labels = [lbl for lbl, *_ in resolved]
        _rm_label = _ALL_METRICS.get(retain_metric, (retain_metric,))[0]
        if _rm_label not in _valid_labels:
            _valid_keys = [m for m in metrics if isinstance(m, str)]
            raise ValueError(
                f"retain metric {retain_metric!r} is not among the evaluated "
                f"metrics {_valid_keys}. Add it to `metrics=` or pick one of "
                "those."
            )

    # Fractions of full-model performance, needed for the gains view, the
    # retention summary, and the retain-threshold marker.
    need_frac = (
        display == "cumulative_gains"
        or return_retention
        or retain_threshold is not None
        or include_retained_pct
    )
    frac_df = _retained_fractions(results_df, resolved) if need_frac else None

    # Optional: report each metric as a percentage of its full-model value, so
    # "how many features retain what share of performance" reads straight off
    # the scores table alongside the raw values.
    if include_retained_pct and frac_df is not None:
        for label, _, _, _ in resolved:
            results_df[f"{label} (% of full)"] = frac_df[label] * 100

    # Keep `features` as the final column, whichever optional columns were added.
    if "features" in results_df.columns:
        results_df = results_df[
            [c for c in results_df.columns if c != "features"] + ["features"]
        ]

    # --- Retention summary (how many features retain what fraction) ---
    retention_df = None
    if return_retention:
        summary = {}
        for L in retention_levels:
            summary[f"{L:.0%}"] = {
                label: (
                    int(results_df["n_features"][frac_df[label] >= L].iloc[0])
                    if (frac_df[label] >= L).any()
                    else np.nan
                )
                for label, _, _, _ in resolved
            }
        retention_df = pd.DataFrame(summary).T
        retention_df.index.name = "retain_level"
        print("\nFeatures needed to retain each performance level:\n")
        print(retention_df.to_string())

    # --- Figure lifecycle (matches the show_* family) ---
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (8, 5))
        _created_fig = True
    else:
        fig = ax.get_figure()
        _created_fig = False

    # X-axis values: feature count, or cumulative fraction of all features.
    total_feats = int(results_df["n_features"].max())
    x_vals = (
        results_df["n_features"] / total_feats
        if x_as_percent
        else results_df["n_features"]
    )
    if x_as_percent:
        _xlabel = (
            "Cumulative % of features"
            if xlabel == "Number of top features retained"
            else xlabel
        )
    else:
        _xlabel = xlabel

    # curve_kwgs / marker_kwgs each accept a flat dict (applied to every curve)
    # or a per-metric mapping {metric_key: {...}}. Per-metric is detected when all
    # values are themselves dicts. Keys are the input metric keys (e.g. "roc_auc").
    _valid_keys = [mm for mm in metrics if isinstance(mm, str)]
    _label_to_key = {
        r[0]: mm for mm, r in zip(metrics, resolved) if isinstance(mm, str)
    }

    def _is_per_metric(kw):
        return (
            isinstance(kw, dict)
            and len(kw) > 0
            and all(isinstance(v, dict) for v in kw.values())
        )

    for _nm, _kw in (("curve_kwgs", curve_kwgs), ("marker_kwgs", marker_kwgs)):
        if _is_per_metric(_kw):
            _bad = [k for k in _kw if k not in _valid_keys]
            if _bad:
                raise ValueError(
                    f"`{_nm}` has unknown metric keys {_bad}; valid keys: "
                    f"{_valid_keys}."
                )

    def _style_for(kw, label):
        if not kw:
            return {}
        if _is_per_metric(kw):
            return dict(kw.get(_label_to_key.get(label, label), {}))
        return dict(kw)  # flat: same style for every curve

    _split_r2 = False
    _legend_pairs = None  # (handles, labels) when a merged legend is needed
    if display == "cumulative_gains":
        for label, _, _, _ in resolved:
            _plot_perf_series(
                ax,
                x_vals,
                frac_df[label],
                label,
                smooth,
                curve_kwgs=_style_for(curve_kwgs, label),
                marker_kwgs=_style_for(marker_kwgs, label),
            )
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)  # full-model ceiling
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        _default_ylabel = "% of full-model performance"
    else:
        # R2 sits on ~[0, 1] while error metrics (MAE, RMSE) are in target units.
        # When both are present in absolute mode, one shared axis flattens R2 to
        # a line near zero, so give R2 its own right-hand axis. Colors are forced
        # by metric order so the split matches the single-axis coloring; an
        # explicit per-metric curve color overrides that.
        _R2 = "R\u00b2"
        _has_r2 = any(lbl == _R2 for lbl, _, _, _ in resolved)
        _others = [r for r in resolved if r[0] != _R2]
        _split_r2 = _has_r2 and len(_others) >= 1

        if _split_r2:
            _cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
            _color_of = {
                lbl: (_cycle[i % len(_cycle)] if _cycle else None)
                for i, (lbl, _, _, _) in enumerate(resolved)
            }
            ax_r2 = ax.twinx()
            _handles = {}
            for label, _, _, _ in _others:
                _ck = _style_for(curve_kwgs, label)
                _ck.setdefault("color", _color_of[label])  # explicit color wins
                _handles[label] = _plot_perf_series(
                    ax,
                    x_vals,
                    results_df[label],
                    label,
                    smooth,
                    curve_kwgs=_ck,
                    marker_kwgs=_style_for(marker_kwgs, label),
                )
            _ck_r2 = _style_for(curve_kwgs, _R2)
            _ck_r2.setdefault("color", _color_of[_R2])
            _handles[_R2] = _plot_perf_series(
                ax_r2,
                x_vals,
                results_df[_R2],
                _R2,
                smooth,
                curve_kwgs=_ck_r2,
                marker_kwgs=_style_for(marker_kwgs, _R2),
            )
            _r2_color = _handles[_R2].get_color()
            ax_r2.set_ylabel(_R2, fontsize=label_fontsize, color=_r2_color)
            ax_r2.tick_params(axis="y", labelsize=tick_fontsize, labelcolor=_r2_color)
            # merged legend in metric order (handles live on two axes)
            _legend_pairs = (
                [_handles[lbl] for lbl, _, _, _ in resolved],
                [lbl for lbl, _, _, _ in resolved],
            )
        else:
            for label, _, _, _ in resolved:
                _plot_perf_series(
                    ax,
                    x_vals,
                    results_df[label],
                    label,
                    smooth,
                    curve_kwgs=_style_for(curve_kwgs, label),
                    marker_kwgs=_style_for(marker_kwgs, label),
                )
        _default_ylabel = ylabel

    if x_as_percent:
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(_xlabel, fontsize=label_fontsize)
    ax.set_ylabel(
        _default_ylabel if ylabel == "Score" else ylabel, fontsize=label_fontsize
    )
    ax.tick_params(labelsize=tick_fontsize)
    ax.grid(True, alpha=0.3)
    # Before the retain marker, so its label sits at the limited y floor.
    apply_axis_limits(ax, xlim=xlim, ylim=ylim)

    if retain_threshold is not None:
        rm = retain_metric
        if rm is None:
            rm = next((lbl for lbl, _, hib, _ in resolved if hib), resolved[0][0])
        else:
            rm = _ALL_METRICS.get(rm, (rm,))[0]
        if rm in frac_df.columns:
            hit = results_df["n_features"][frac_df[rm] >= retain_threshold]
            if not hit.empty:
                k_star = int(hit.iloc[0])
                x_star = k_star / total_feats if x_as_percent else k_star
                _retain_style = {"color": "black", "linewidth": 1, "linestyle": "--"}
                _retain_style.update(retain_kwgs or {})
                if retain_marker in (True, "line"):
                    ax.axvline(x_star, **_retain_style)
                    if display == "cumulative_gains":
                        ax.axhline(retain_threshold, **_retain_style)
                if retain_marker in (True, "label"):
                    ax.text(
                        x_star,
                        ax.get_ylim()[0],
                        f" {k_star} feats retain {retain_threshold:.0%} of {rm}",
                        va="bottom",
                        ha="left",
                        fontsize=tick_fontsize - 1,
                        color="black",
                    )

    apply_plot_title(
        title,
        default_title="Cumulative Feature Performance (top-k)",
        text_wrap=text_wrap,
        fontsize=label_fontsize,
        ax=ax,
    )
    if _legend_pairs is not None:
        apply_legend(
            legend_loc=legend_loc,
            fontsize=tick_fontsize,
            ax=ax,
            handles=_legend_pairs[0],
            labels=_legend_pairs[1],
        )
    else:
        apply_legend(legend_loc=legend_loc, fontsize=tick_fontsize, ax=ax)

    if _created_fig:
        plt.tight_layout()
        save_plot_images(
            "cumulative_feature_performance",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
            fig=fig,
        )
        plt.show()

    outputs = {}
    if return_df:
        outputs["scores"] = results_df
    if return_retention:
        outputs["retention"] = retention_df
    if return_features:
        if ordered_features is None:
            raise ValueError(
                "return_features requires a feature ranking: model mode, or a "
                "scores_df with a 'features' column. It is unavailable in the "
                "y_probs path, which carries no feature names."
            )
        if retain_threshold is not None and frac_df is not None:
            rm = retain_metric
            if rm is None:
                rm = next((lbl for lbl, _, hib, _ in resolved if hib), resolved[0][0])
            else:
                rm = _ALL_METRICS.get(rm, (rm,))[0]
            hit = results_df["n_features"][frac_df[rm] >= retain_threshold]
            k_star = int(hit.iloc[0]) if not hit.empty else len(ordered_features)
            outputs["features"] = ordered_features[:k_star]
        else:
            outputs["features"] = list(ordered_features)
    if not outputs:
        return None
    if len(outputs) == 1:
        return next(iter(outputs.values()))
    return outputs

def show_retention_zoom(
    scores_df,
    metrics=None,
    retain_metric=None,
    retention_levels=(0.80, 0.90, 0.95, 0.99),
    window=50,
    crossing="first",
    merge_shared=False,
    overshoot_tol=0.01,
    title_style="target",
    n_cols=2,
    title=None,
    text_wrap=None,
    suptitle_wrap=None,
    suptitle_y=0.98,
    xlabel="Number of top features retained",
    ylabel="Score",
    figsize=None,
    label_fontsize=12,
    tick_fontsize=10,
    legend_loc="bottom",
    curve_kwgs=None,
    marker_kwgs=None,
    retain_kwgs=None,
    level_kwgs=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
):
    """
    Zoom into the cumulative feature performance curve around each retention
    level, one panel per level, using a scores table already produced by
    ``show_cumulative_feature_performance(return_df=True)``. No model or
    re-scoring is needed, so the (often slow) sweep never has to be rerun.

    For each level L, the cutoff is the smallest feature count retaining L of
    the full-model value on ``retain_metric``. Each panel shows every metric in
    ``metrics`` over ``[cutoff - window, cutoff + window]``, a dashed vertical
    line at the cutoff, and a dotted horizontal line at the L-of-full value.

    A cutoff can overshoot its target when the curve jumps (e.g. adding one
    feature moves the metric from 60% to 96% of full), so several levels may
    resolve to the same feature count. Panel titles therefore report the
    retention actually achieved at the cutoff alongside the target.

    Parameters
    ----------
    scores_df : pandas.DataFrame
        Per-k scores table with an ``n_features`` column and one column per
        metric label (e.g. "ROC AUC", "Average Precision"), as returned by
        ``show_cumulative_feature_performance``. A ``features`` column or
        ``"(% of full)"`` columns are ignored. The row with the largest
        ``n_features`` is treated as the full model.
    metrics : sequence of str, optional
        Metrics to plot, as registry keys (e.g. "roc_auc") or column labels
        (e.g. "ROC AUC"). Defaults to every registry metric present in
        ``scores_df``.
    retain_metric : str, optional
        Metric that defines the cutoffs, as a registry key or column label.
        Defaults to the first higher-is-better metric in ``metrics``.
    retention_levels : float or sequence of float, default=(0.80, 0.90, 0.95, 0.99)
        Fractions of full-model performance, each in (0, 1]. One panel per
        level (or per distinct cutoff when ``merge_shared=True``). A single
        float gives a single panel.
    window : int, default=50
        Features shown on each side of the cutoff.
    crossing : {"first", "sustained"}, default="first"
        "first" takes the first k reaching the level, matching the
        ``return_retention`` table. "sustained" takes the first k after which
        the metric never falls back below the level, which is more defensible
        when the curve is non-monotonic.
    merge_shared : bool, default=False
        If False, every level gets its own panel. If True, levels that resolve
        to the same cutoff share one panel, titled with the range of targets
        (e.g. "80%-95% target"), with a level line drawn for each target.
    overshoot_tol : float, default=0.01
        How far (as a fraction of full) the cutoff may land above the highest
        target in its panel before the title also shows the preceding step.
        Within the tolerance the title reads "80% target: minimum 40 features
        (80.3% of full AP)"; beyond it, "80% target: minimum 26 features
        (96.4% of full AP; 59.5% at 25)", so the skipped range is visible.
    title_style : {"target", "classic"}, default="target"
        Panel title format. "target" gives two lines, e.g.
        "80% target: minimum 26 features (96.4% of full AP; 59.5% at 25)"
        over "At 26: ROC AUC 0.728, Average Precision 0.305". "classic" gives
        the original one-line form, e.g.
        "90% of full ROC AUC: 102 features (AUC 0.893, AP 0.249)", which
        does not report achieved retention or jumps (``overshoot_tol`` is
        unused).
    n_cols : int, default=2
        Panels per row, capped at the number of panels.
    title : str or None, default=None
        Figure title. None uses the default; "" disables it.
    text_wrap : int, optional
        Character width at which each panel title is wrapped.
    suptitle_wrap : int, optional
        Character width at which the figure title is wrapped.
    suptitle_y : float, default=0.98
        Vertical position of the figure title (0-1 range). Increase it
        (e.g. 1.02) to add space between the title and the top row of panels.
    xlabel : str, default="Number of top features retained"
        X-axis label for every panel.
    ylabel : str, default="Score"
        Y-axis label for every panel.
    figsize : tuple, optional
        Figure size, default ``(10 * n_cols, 4.5 * n_rows)``.
    label_fontsize : int, default=12
        Font size for panel titles and axis labels; the figure title uses
        ``label_fontsize + 2``.
    tick_fontsize : int, default=10
        Font size for tick labels and the legend.
    legend_loc : str, default="bottom"
        "bottom" draws one shared legend centered below the grid, in a single
        row. Any other matplotlib location (e.g. "best", "upper left") draws
        the legend inside the first panel at that location instead.
    curve_kwgs : dict, optional
        Line styling, either flat (applied to every curve) or per-metric keyed
        by the names passed in ``metrics``, as in
        ``show_cumulative_feature_performance``.
    marker_kwgs : dict, optional
        Marker styling in the same flat-or-per-metric form. Defaults to
        size-3 circles, since each panel holds about ``2 * window`` points.
    retain_kwgs : dict, optional
        Overrides for the vertical cutoff line (default black, dashed, width 1).
    level_kwgs : dict, optional
        Overrides for the horizontal level line (default gray, dotted, width 1).
    save_plot : bool, default=False
        Save the figure via ``save_plot_images``.
    image_path_png : str, optional
        Directory for the PNG output.
    image_path_svg : str, optional
        Directory for the SVG output.
    image_filename : str, optional
        Filename for the saved figure; defaults to "retention_zoom".
    return_df : bool, default=False
        If True, return the cutoff table: one row per level with the cutoff
        ``n_features``, the retention ``achieved`` there on ``retain_metric``
        (a fraction of full), the preceding step (``prev_n_features``,
        ``prev_achieved``), and each metric's value at the cutoff.

    Returns
    -------
    pandas.DataFrame or None
        The cutoff table when ``return_df=True``, otherwise None.
    """
    if not isinstance(scores_df, pd.DataFrame) or "n_features" not in scores_df:
        raise ValueError("`scores_df` must be a DataFrame with an 'n_features' column.")
    df = scores_df.sort_values("n_features").reset_index(drop=True)

    # Resolve each metric to (label, func, higher_is_better, kind), accepting a
    # registry key ("roc_auc") or the column label it produces ("ROC AUC").
    _label_to_entry = {v[0]: v for v in _ALL_METRICS.values()}

    def _resolve(name):
        entry = _ALL_METRICS.get(name) or _label_to_entry.get(name)
        if entry is None or entry[0] not in df.columns:
            available = [lbl for lbl in _label_to_entry if lbl in df.columns]
            raise ValueError(
                f"Metric {name!r} not found in scores_df. Available: {available}."
            )
        return entry

    if metrics is None:
        metrics = [lbl for lbl in _label_to_entry if lbl in df.columns]
        if not metrics:
            raise ValueError("scores_df has no recognized metric columns.")
    resolved = [_resolve(m) for m in metrics]

    if retain_metric is None:
        rm_entry = next((r for r in resolved if r[2]), resolved[0])
    else:
        rm_entry = _resolve(retain_metric)
        if rm_entry[0] not in [r[0] for r in resolved]:
            resolved.append(rm_entry)
            metrics = list(metrics) + [retain_metric]
    rm_label, _, rm_hib, _ = rm_entry

    if isinstance(retention_levels, (int, float, np.number)):
        retention_levels = (retention_levels,)
    bad = [L for L in retention_levels if not 0 < L <= 1]
    if bad:
        raise ValueError(f"retention_levels must be in (0, 1], got {bad}.")
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError(f"window must be a positive int, got {window!r}.")
    if title_style not in ("target", "classic"):
        raise ValueError(
            f"title_style must be 'target' or 'classic', got {title_style!r}."
        )

    frac_df = _retained_fractions(df, resolved)
    full_val = df[rm_label].iloc[-1]

    # Cutoff table, one row per level. `achieved` is the retention actually
    # reached at the cutoff, which can overshoot the target L on a jump.
    rows = []
    for L in retention_levels:
        k = _retention_cutoff(df["n_features"], frac_df[rm_label], L, crossing)
        row = {"retain_level": f"{L:.0%}", "n_features": k}
        # also keep the step just before the cutoff, so a jump that skips
        # over L can be reported as "prev -> cutoff"
        row["achieved"] = row["prev_n_features"] = row["prev_achieved"] = np.nan
        if k is not None:
            _i = int(np.flatnonzero(df["n_features"].to_numpy() == k)[0])
            row["achieved"] = frac_df[rm_label].iloc[_i]
            if _i > 0:
                row["prev_n_features"] = df["n_features"].iloc[_i - 1]
                row["prev_achieved"] = frac_df[rm_label].iloc[_i - 1]
        for label, _, _, _ in resolved:
            row[label] = (
                df.loc[df["n_features"] == k, label].iloc[0] if k is not None else np.nan
            )
        rows.append(row)
    cutoff_df = pd.DataFrame(rows).set_index("retain_level")
    cutoff_df["n_features"] = cutoff_df["n_features"].astype("Int64")
    cutoff_df["prev_n_features"] = cutoff_df["prev_n_features"].astype("Int64")

    print(f"\nFeatures needed to retain each level of {rm_label} ({crossing} crossing):\n")
    print(cutoff_df.to_string())

    # curve_kwgs / marker_kwgs: flat dict or per-metric {metric_name: {...}},
    # keyed by the names passed in `metrics` (same rule as the sweep function).
    _label_to_key = {r[0]: m for m, r in zip(metrics, resolved)}

    def _is_per_metric(kw):
        return (
            isinstance(kw, dict)
            and len(kw) > 0
            and all(isinstance(v, dict) for v in kw.values())
        )

    for _nm, _kw in (("curve_kwgs", curve_kwgs), ("marker_kwgs", marker_kwgs)):
        if _is_per_metric(_kw):
            _bad = [k for k in _kw if k not in metrics]
            if _bad:
                raise ValueError(
                    f"`{_nm}` has unknown metric keys {_bad}; valid keys: "
                    f"{list(metrics)}."
                )

    def _style_for(kw, label, default=None):
        out = dict(default or {})
        if kw:
            out.update(
                kw.get(_label_to_key.get(label, label), {})
                if _is_per_metric(kw)
                else kw
            )
        return out

    _retain_style = {"color": "black", "linewidth": 1, "linestyle": "--"}
    _retain_style.update(retain_kwgs or {})
    _level_style = {"color": "gray", "linewidth": 1, "linestyle": ":"}
    _level_style.update(level_kwgs or {})

    def _short(label):
        return label.replace(" (lower is better)", "")

    reached = [
        (L, int(cutoff_df["n_features"].iloc[i]))
        for i, L in enumerate(retention_levels)
        if not pd.isna(cutoff_df["n_features"].iloc[i])
    ]
    if not reached:
        raise ValueError(f"No retention level was reached on {rm_label}.")

    # Group levels by cutoff: one panel per distinct cutoff when merging,
    # otherwise one panel per level. Each panel carries its list of levels.
    if merge_shared:
        _merged = {}
        for L, k in reached:
            _merged.setdefault(k, []).append(L)
        panels = [(Ls, k) for k, Ls in _merged.items()]
    else:
        panels = [([L], k) for L, k in reached]

    n_cols = min(n_cols, len(panels))
    n_rows = int(np.ceil(len(panels) / n_cols))
    fig, axes = setup_subplots(
        len(panels),
        n_cols=n_cols,
        n_rows=n_rows,
        figsize=figsize or (10 * n_cols, 4.5 * n_rows),
    )

    n_min, n_max = df["n_features"].min(), df["n_features"].max()
    labels = [r[0] for r in resolved]
    for ax, (Ls, k) in zip(axes, panels):
        lo, hi = max(n_min, k - window), min(n_max, k + window)
        sub = df[(df["n_features"] >= lo) & (df["n_features"] <= hi)]

        for label, _, _, _ in resolved:
            _plot_perf_series(
                ax,
                sub["n_features"],
                sub[label],
                label,
                smooth=False,
                curve_kwgs=_style_for(curve_kwgs, label),
                marker_kwgs=_style_for(marker_kwgs, label, {"markersize": 3}),
            )
        ax.axvline(k, **_retain_style)
        # one level line per target sharing this cutoff
        for L in Ls:
            ax.axhline(full_val * L if rm_hib else full_val / L, **_level_style)

        ymin, ymax = sub[labels].min().min(), sub[labels].max().max()
        pad = (ymax - ymin) * 0.1 or 0.01
        apply_axis_limits(ax, xlim=(lo, hi), ylim=(ymin - pad, ymax + pad))

        # every level in Ls shares the same cutoff, so any row gives the values
        _key = f"{Ls[0]:.0%}"
        achieved = cutoff_df.loc[_key, "achieved"]
        prev_k = cutoff_df.loc[_key, "prev_n_features"]
        prev_ach = cutoff_df.loc[_key, "prev_achieved"]
        vals = ", ".join(
            f"{_short(lbl)} {cutoff_df.loc[_key, lbl]:.3f}" for lbl in labels
        )
        lvl = (
            f"{Ls[0]:.0%}" if len(Ls) == 1 else f"{Ls[0]:.0%}-{Ls[-1]:.0%}"
        )
        # A jump: the curve passes the target(s) in one step and lands well
        # above the highest one, so no feature count sits at the target itself.
        jumped = (achieved - max(Ls) > overshoot_tol) and not pd.isna(prev_k)
        if title_style == "classic":
            # original one-line label, metric names abbreviated
            _abbr = {"ROC AUC": "AUC", "Average Precision": "AP"}
            vals_short = ", ".join(
                f"{_abbr.get(_short(lbl), _short(lbl))} "
                f"{cutoff_df.loc[_key, lbl]:.3f}"
                for lbl in labels
            )
            panel_title = (
                f"{lvl} of full {_short(rm_label)}: {k} features ({vals_short})"
            )
        else:
            head = (
                f"{lvl} target: minimum {k} features "
                f"({achieved:.1%} of full {_short(rm_label)}"
            )
            head += f"; {prev_ach:.1%} at {prev_k})" if jumped else ")"
            panel_title = f"{head}\nAt {k}: {vals}"
        apply_plot_title(
            None,
            default_title=panel_title,
            text_wrap=text_wrap,
            fontsize=label_fontsize,
            ax=ax,
        )
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
        ax.tick_params(labelsize=tick_fontsize)
        ax.grid(True, alpha=0.3)

    for ax in axes[len(panels):]:
        ax.set_visible(False)

    apply_plot_title(
        title,
        default_title="Cumulative Feature Performance: zoom around retention levels",
        text_wrap=suptitle_wrap,
        fontsize=label_fontsize + 2,
        fig=fig,
        suptitle_y=suptitle_y,
    )
    plt.tight_layout()

    # Every panel shows the same metrics, so one legend serves the figure.
    # "bottom" hangs it below the grid; bbox_inches="tight" (save and inline
    # display) keeps it in frame. Otherwise it goes inside the first panel.
    if legend_loc == "bottom":
        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            leg_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=len(leg_labels),
            fontsize=tick_fontsize,
            frameon=False,
        )
    else:
        apply_legend(legend_loc=legend_loc, fontsize=tick_fontsize, ax=axes[0])

    save_plot_images(
        "retention_zoom",
        save_plot,
        image_path_png,
        image_path_svg,
        image_filename=image_filename,
        fig=fig,
    )
    plt.show()

    if return_df:
        return cutoff_df
    return None