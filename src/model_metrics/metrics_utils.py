import warnings

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, jarque_bera, norm
from statsmodels import stats
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from tqdm import tqdm
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score,
    average_precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    explained_variance_score,
    r2_score,
    accuracy_score,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    het_white,
    het_goldfeldquandt,
)

# Registry entries: name -> (display label, scorer, higher_is_better, kind)
#   kind "score" : scorer takes probabilities / continuous scores
#   kind "label" : scorer takes thresholded 0/1 predictions
#   kind "value" : scorer takes continuous predictions (regression)
_CLASSIFICATION_METRICS = {
    "roc_auc": ("ROC AUC", roc_auc_score, True, "score"),
    "average_precision": ("Average Precision", average_precision_score, True, "score"),
    "brier": ("Brier Score (lower is better)", brier_score_loss, False, "score"),
    "precision": (
        "Precision",
        lambda yt, yp: precision_score(yt, yp, zero_division=0),
        True,
        "label",
    ),
    "recall": (
        "Recall",
        lambda yt, yp: recall_score(yt, yp, zero_division=0),
        True,
        "label",
    ),
    "f1": ("F1", lambda yt, yp: f1_score(yt, yp, zero_division=0), True, "label"),
    "accuracy": ("Accuracy", accuracy_score, True, "label"),
}
_REGRESSION_METRICS = {
    "r2": ("R\u00b2", r2_score, True, "value"),
    "mae": ("MAE (lower is better)", mean_absolute_error, False, "value"),
    "rmse": (
        "RMSE (lower is better)",
        lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
        False,
        "value",
    ),
    "mse": ("MSE (lower is better)", mean_squared_error, False, "value"),
}
_ALL_METRICS = {**_CLASSIFICATION_METRICS, **_REGRESSION_METRICS}
_DEFAULT_METRICS = {
    "classification": ("roc_auc", "average_precision", "brier"),
    "regression": ("r2", "mae", "rmse"),
}


def _resolve_task(task, model, metrics):
    """Decide classification vs regression for the feature-performance curve.

    A supplied model is authoritative: predict_proba means classification,
    otherwise regression. Metrics never override the model. Only in the
    predictions-only path (no model) is the task inferred from the metric
    family, and mixing families there is an error.
    """
    if task != "auto":
        return task
    if model is not None:
        if hasattr(model, "predict_proba"):
            return "classification"
        if hasattr(model, "predict"):
            return "regression"
    if metrics is not None:
        names = [m for m in metrics if isinstance(m, str)]
        has_reg = any(n in _REGRESSION_METRICS for n in names)
        has_clf = any(n in _CLASSIFICATION_METRICS for n in names)
        if has_reg and not has_clf:
            return "regression"
        if has_clf and not has_reg:
            return "classification"
        if has_reg and has_clf:
            reg_in = [n for n in names if n in _REGRESSION_METRICS]
            clf_in = [n for n in names if n in _CLASSIFICATION_METRICS]
            raise ValueError(
                "Metrics mix classification and regression families, so the "
                "task cannot be inferred without a model.\n"
                f"  Regression metric(s) in your list : {reg_in}\n"
                f"  Classification metric(s) in your list : {clf_in}\n"
                "  Fix: pass a single family, or set task= explicitly.\n"
                f"  Regression options     : {list(_REGRESSION_METRICS)}\n"
                f"  Classification options : {list(_CLASSIFICATION_METRICS)}"
            )
    return "classification"


def _validate_metrics_for_task(metrics, task):
    """Reject metrics that belong to the wrong task family.

    Callables are exempt (their family is unknown). Unknown metric strings are
    left for the caller's registry lookup to report.
    """
    reg = [m for m in metrics if isinstance(m, str) and m in _REGRESSION_METRICS]
    clf = [m for m in metrics if isinstance(m, str) and m in _CLASSIFICATION_METRICS]
    if task == "classification" and reg:
        raise ValueError(
            f"Regression metric(s) {reg} are not valid for a classification task.\n"
            f"  Regression-only metrics : {list(_REGRESSION_METRICS)}\n"
            f"  Valid classification    : {list(_CLASSIFICATION_METRICS)}"
        )
    if task == "regression" and clf:
        raise ValueError(
            f"Classification metric(s) {clf} are not valid for a regression task.\n"
            f"  Classification-only metrics : {list(_CLASSIFICATION_METRICS)}\n"
            f"  Valid regression            : {list(_REGRESSION_METRICS)}"
        )


################################################################################
############################## Helper Functions ################################
################################################################################


def normalize_model_titles(model_title, num_models, format_template="Model {i}"):
    """
    Convert model_title to a list of appropriate length.

    Parameters
    ----------
    model_title : str, list, pd.Series, or None
        Custom model names.
    num_models : int
        Number of models.
    format_template : str, default="Model {i}"
        Template for default model names. Use {i} as placeholder for index.

    Returns
    -------
    list
        List of model titles.

    Raises
    ------
    TypeError
        If model_title is not a string, list, pd.Series, or None.
    """
    if model_title is None:
        return [format_template.format(i=i + 1) for i in range(num_models)]
    elif isinstance(model_title, str):
        return [model_title]
    elif isinstance(model_title, pd.Series):
        return model_title.tolist()
    elif isinstance(model_title, list):
        return model_title
    else:
        raise TypeError("model_title must be a string, a list of strings, or None.")


def get_predictions(model, X, y, model_threshold, custom_threshold, score):
    """
    Get predictions and threshold-adjusted predictions for a given model.
    Handles both single-model and k-fold cross-validation scenarios.

    Parameters:
    - model: The model or pipeline object to use for predictions.
    - X: Features for prediction.
    - y: True labels.
    - model_threshold: Predefined threshold for the model.
    - custom_threshold: User-defined custom threshold (overrides model_threshold).
    - score: The scoring metric to determine the threshold.

    Returns:
    - aggregated_y_true: Ground truth labels.
    - aggregated_y_prob: Predicted probabilities.
    - aggregated_y_pred: Threshold-adjusted predictions.
    - threshold: The threshold used for predictions.
    """
    # Determine the model to use for predictions
    test_model = model.test_model if hasattr(model, "test_model") else model

    # Default threshold
    threshold = 0.5

    # Set the threshold based on custom_threshold, model_threshold, or model scoring
    if custom_threshold:
        threshold = custom_threshold
    elif model_threshold:
        if score is not None:
            threshold = getattr(model, "threshold", {}).get(score, 0.5)
        else:
            threshold = getattr(model, "threshold", {}).get(
                getattr(model, "scoring", [0])[0], 0.5
            )

    def _positive_class_proba(proba):
        # this helper is binary-only; multiclass callers use
        # get_multiclass_proba instead
        proba = np.asarray(proba)
        if proba.ndim == 2 and proba.shape[1] > 2:
            raise ValueError(
                f"Model returns probabilities for {proba.shape[1]} classes. "
                "This function supports binary classification only."
            )
        return proba[:, 1]

    # Handle k-fold logic if the model uses cross-validation
    if hasattr(model, "kfold") and model.kfold:
        print("\nRunning k-fold model metrics...\n")
        aggregated_y_true = []
        aggregated_y_pred = []
        aggregated_y_prob = []

        for fold_idx, (train, test) in tqdm(
            enumerate(model.kf.split(X, y), start=1),
            total=model.kf.get_n_splits(),
            desc="Processing Folds",
        ):
            X_train, X_test = X.iloc[train], X.iloc[test]
            y_train, y_test = y.iloc[train], y.iloc[test]

            # Fit and predict for this fold
            test_model.fit(X_train, y_train.values.ravel())

            if hasattr(test_model, "predict_proba"):
                y_pred_proba = _positive_class_proba(test_model.predict_proba(X_test))
                y_pred = (y_pred_proba > threshold).astype(int)
            else:
                # Fallback if predict_proba is not available
                y_pred_proba = test_model.predict(X_test)
                y_pred = (y_pred > threshold).astype(int)

            aggregated_y_true.extend(y_test.values.tolist())
            aggregated_y_pred.extend(y_pred.tolist())
            aggregated_y_prob.extend(y_pred_proba.tolist())
    else:
        # Single-model scenario
        aggregated_y_true = y

        if hasattr(test_model, "predict_proba"):
            aggregated_y_prob = _positive_class_proba(test_model.predict_proba(X))
            aggregated_y_pred = (aggregated_y_prob > threshold).astype(int)
        else:
            # Fallback if predict_proba is not available
            aggregated_y_prob = test_model.predict(X)
            aggregated_y_pred = (aggregated_y_prob > threshold).astype(int)

    return aggregated_y_true, aggregated_y_prob, aggregated_y_pred, threshold


# Helper function
def extract_model_name(pipeline_or_model):
    """Extracts the final model name from a pipeline or standalone model."""
    if hasattr(pipeline_or_model, "steps"):  # It's a pipeline
        return pipeline_or_model.steps[-1][
            1
        ].__class__.__name__  # Final estimator's class name
    return pipeline_or_model.__class__.__name__  # Individual model class name


def validate_and_normalize_inputs(model, X, y_prob_or_pred):
    """
    Validate and normalize model/probability/prediction inputs.

    Works for both classification (y_prob) and regression (y_pred).

    Parameters
    ----------
    model : estimator or list of estimators, optional
        Trained model(s).
    X : array-like, optional
        Feature matrix.
    y_prob_or_pred : array-like or list, optional
        Predicted probabilities (classification) or predictions (regression).

    Returns
    -------
    model : list
        List of models (or None placeholders).
    y_prob_or_pred : list
        List of probability/prediction arrays.
    num_models : int
        Number of models.
    """
    if not ((model is not None and X is not None) or y_prob_or_pred is not None):
        raise ValueError("You need to provide model and X or y_prob/y_pred")

    # Normalize model to list
    if model is not None and not isinstance(model, list):
        model = [model]

    # Normalize y_prob_or_pred to list of arrays
    if y_prob_or_pred is not None:
        if isinstance(y_prob_or_pred, np.ndarray):
            y_prob_or_pred = [y_prob_or_pred]
        elif isinstance(y_prob_or_pred, list):
            # Check if it's a list of scalars (convert to single array)
            if len(y_prob_or_pred) > 0 and isinstance(y_prob_or_pred[0], (int, float)):
                y_prob_or_pred = [np.array(y_prob_or_pred)]
            # Otherwise assume it's already a list of arrays

    # Determine number of models
    num_models = len(model) if model else len(y_prob_or_pred)

    # Create placeholder models if using y_prob_or_pred
    if y_prob_or_pred is not None:
        model = [None] * num_models

    return model, y_prob_or_pred, num_models


def _y_for_model(y, idx, n_models, n_expected=None, name=None):
    """
    Resolve the target vector belonging to a single model.

    Most calls score every model against one shared ``y``. External
    validation breaks that assumption: each set of predictions comes from a
    different cohort, so ``y`` must be a per-model list whose entries differ
    in both content and length. This helper accepts either form.

    A per-model list is recognized only when ``y`` is a list/tuple, there is
    more than one model, its length equals the model count, and every element
    is itself array-like. A plain list of scalar labels therefore falls
    through to the shared-``y`` behavior even when its length coincides with
    the model count.

    Parameters
    ----------
    y : array-like, or list/tuple of array-like
        Shared target vector, or one target vector per model.
    idx : int
        Index of the current model in the loop.
    n_models : int
        Total number of models being evaluated.
    n_expected : int, optional
        Expected length of the resolved target, normally the length of this
        model's prediction vector. When given, a mismatch raises rather than
        surfacing later as an opaque scikit-learn error.
    name : str, optional
        Model title used in the mismatch message.

    Returns
    -------
    array-like
        The resolved target vector. Single-column DataFrames are squeezed to
        a Series; everything else is returned unchanged so downstream pandas
        operations (``.values``, boolean masking) keep working.

    Raises
    ------
    ValueError
        If ``n_expected`` is given and does not match the resolved length.
    """
    per_model = (
        isinstance(y, (list, tuple))
        and n_models > 1
        and len(y) == n_models
        and all(hasattr(el, "__len__") and not isinstance(el, (str, bytes)) for el in y)
    )
    y_i = y[idx] if per_model else y

    if isinstance(y_i, pd.DataFrame) and y_i.shape[1] == 1:
        y_i = y_i.iloc[:, 0]

    if n_expected is not None and y_i is not None:
        try:
            n_actual = len(y_i)
        except TypeError:
            n_actual = None
        if n_actual is not None and n_actual != n_expected:
            label = f" '{name}'" if name else f" at index {idx}"
            hint = (
                ""
                if per_model
                else (
                    " A single `y` is shared across all models; pass a list of "
                    "targets (one per model) when the models are scored on "
                    "different cohorts."
                )
            )
            raise ValueError(
                f"Length mismatch for model{label}: y has {n_actual} rows but "
                f"the predictions have {n_expected}.{hint}"
            )
    return y_i


def _binary_model_inputs(model, X, y_prob, y, model_title):
    """
    Resolve model or probability inputs into binary (name, y_true, y_prob)
    triples, one per model.

    Accepts the same inputs as the plotting functions: a model or list of
    models with `X`, or `y_prob` as one array or a list of arrays. `y` may be
    shared or a per-model list (external validation cohorts).

    Returns:
    - list of (str, np.ndarray, np.ndarray): model title, labels as int 0/1,
      and positive-class probabilities.

    Raises:
    - ValueError: If inputs are missing, a model is multiclass, or labels
      are not binary 0/1.
    """
    if y is None:
        raise ValueError("`y` (true labels) is required.")
    models, y_probs, n_models = validate_and_normalize_inputs(model, X, y_prob)
    names = normalize_model_titles(model_title, n_models)

    out = []
    for idx, (mod, name) in enumerate(zip(models, names)):
        if y_probs is not None:
            p = np.asarray(y_probs[idx], dtype=float)
            if p.ndim == 2:
                if p.shape[1] != 2:
                    raise ValueError(
                        f"'{name}' has probabilities for {p.shape[1]} classes; "
                        "this function supports binary classification only."
                    )
                p = p[:, 1]
            y_true = _y_for_model(y, idx, n_models, len(p), name)
        else:
            y_true, p, _, _ = get_predictions(mod, X, y, None, None, None)
            p = np.asarray(p, dtype=float)
        y_true = np.asarray(y_true).ravel()
        labels = np.unique(y_true)
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                f"Binary labels coded 0/1 are required; '{name}' has labels {labels}."
            )
        out.append((name, y_true.astype(int), p.ravel()))
    return out


def _prepare_group_category(group_category, y_true, name):
    """
    Validate and align `group_category` against `y_true` for grouped
    ROC / PR plots.

    - Accepts a Series, NumPy array, or list.
    - If both inputs are pandas Series with the same index labels in a
      different order, `group_category` is reindexed to match `y_true`.
      If the labels differ, a warning is issued and alignment is positional.
    - Raises if lengths do not match.
    - Missing values in `group_category` are excluded with a warning.

    Returns
    -------
    grp_label : str
        Name used in saved filenames (Series name, or "group").
    grp_masks : list of (group_value, boolean np.ndarray)
        One positional mask per non-missing group, in order of appearance.
    """
    grp_label = getattr(group_category, "name", None) or "group"

    if len(group_category) != len(y_true):
        raise ValueError(
            f"`group_category` has length {len(group_category)}, but `y` has length "
            f"{len(y_true)} ({name}). They must be the same length."
        )

    if isinstance(group_category, pd.Series):
        gc = group_category
        if isinstance(y_true, pd.Series) and not gc.index.equals(y_true.index):
            same_labels = (
                len(gc) == len(y_true)
                and gc.index.is_unique
                and y_true.index.is_unique
                and set(gc.index) == set(y_true.index)
            )
            if same_labels:
                gc = gc.reindex(y_true.index)
            else:
                warnings.warn(
                    f"`group_category` index does not match the index of `y` "
                    f"({name}); aligning by position. Reset both indexes or "
                    f"pass matching indexes to avoid mislabeled groups.",
                    UserWarning,
                )
        gc_vals = gc.to_numpy()
    else:
        gc_vals = pd.Series(np.asarray(group_category).ravel()).to_numpy()

    na_mask = pd.isna(gc_vals)
    if na_mask.any():
        warnings.warn(
            f"{int(na_mask.sum()):,} rows with missing `group_category` were "
            f"excluded from the grouped curves ({name}).",
            UserWarning,
        )

    groups = pd.unique(gc_vals[~na_mask])
    grp_masks = [(gr, (gc_vals == gr) & ~na_mask) for gr in groups]
    return grp_label, grp_masks


def _single_class_group_warning(gr, name, n_total, metric):
    warnings.warn(
        f"Skipping group '{gr}' ({name}): only one class present "
        f"(n={n_total:,}), so {metric} is undefined.",
        UserWarning,
    )


def compute_classification_metrics(y_true, y_pred, y_prob, threshold, decimal_places=3):
    """Compute classification performance metrics.

    Raises
    ------
    ValueError
        If `y_true` contains a single class.
    """
    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "y_true contains a single class; classification metrics are "
            "undefined. Provide labels containing both classes."
        )

    return {
        "Precision/PPV": round(
            precision_score(y_true, y_pred, zero_division=0), decimal_places
        ),
        "Average Precision": round(
            average_precision_score(y_true, y_prob), decimal_places
        ),
        "Sensitivity/Recall": round(
            recall_score(y_true, y_pred, zero_division=0), decimal_places
        ),
        "Specificity": round(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            decimal_places,
        ),
        "F1-Score": round(f1_score(y_true, y_pred), decimal_places),
        "AUC ROC": round(roc_auc_score(y_true, y_prob), decimal_places),
        "Brier Score": round(brier_score_loss(y_true, y_prob), decimal_places),
        "Model Threshold": round(float(threshold), decimal_places),
    }


_BOOTSTRAP_CI_METHODS = ("percentile", "basic", "bca")


def _auc_jackknife(y_true, y_prob):
    """
    Leave-one-out ROC AUC values, computed exactly from placement values.

    Dropping positive i gives (m * AUC - V_i) / (m - 1), where V_i is the
    share of negatives scored below it (ties count half); dropping negative j
    gives (n * AUC - W_j) / (n - 1), with W_j the share of positives above it.
    """
    pos = np.sort(y_prob[y_true == 1])
    neg = np.sort(y_prob[y_true == 0])
    m, n = len(pos), len(neg)
    s_pos = y_prob[y_true == 1]
    s_neg = y_prob[y_true == 0]
    v = (np.searchsorted(neg, s_pos, "left") + np.searchsorted(neg, s_pos, "right")) / (
        2 * n
    )
    w = (
        2 * m
        - np.searchsorted(pos, s_neg, "left")
        - np.searchsorted(pos, s_neg, "right")
    ) / (2 * m)
    auc = v.mean()
    out = np.empty(len(y_true))
    out[y_true == 1] = (m * auc - v) / (m - 1) if m > 1 else np.nan
    out[y_true == 0] = (n * auc - w) / (n - 1) if n > 1 else np.nan
    return out


def _bca_acceleration(theta_jack):
    """Acceleration constant from jackknife replicates (Efron 1987)."""
    theta_jack = theta_jack[np.isfinite(theta_jack)]
    d = theta_jack.mean() - theta_jack
    den = 6 * np.sum(d**2) ** 1.5
    return float(np.sum(d**3) / den) if den > 0 else 0.0


def _count_metric(metric, tp, fp, fn, tn):
    """A confusion-count metric from counts (scalars or arrays), with 0/0 = 0
    as in scikit-learn's ``zero_division=0``."""
    tp, fp, fn, tn = (np.asarray(v, dtype=float) for v in (tp, fp, fn, tn))
    num, den = {
        "Precision/PPV": (tp, tp + fp),
        "Sensitivity/Recall": (tp, tp + fn),
        "Specificity": (tn, tn + fp),
        "F1-Score": (2 * tp, 2 * tp + fp + fn),
    }[metric]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def _jackknife_replicates(metric, y_true, y_prob, y_pred=None, max_groups=500, seed=0):
    """
    Jackknife replicates for one metric. Exact leave-one-out for AUC, Brier
    Score, and the confusion-count metrics (removing a row only changes one
    cell of the confusion matrix); for Average Precision, exact up to
    `max_groups` rows and a grouped (delete-a-block) jackknife with
    `max_groups` blocks beyond that.
    """
    n = len(y_true)
    if metric == "AUC ROC":
        return _auc_jackknife(y_true, y_prob)
    if metric == "Brier Score":
        sq = (y_true - y_prob) ** 2
        return (sq.sum() - sq) / (n - 1)
    if metric in _COUNT_METRICS:
        pos, pp = y_true == 1, y_pred == 1
        tp, fp = np.sum(pos & pp), np.sum(~pos & pp)
        fn, tn = np.sum(pos & ~pp), np.sum(~pos & ~pp)
        # value after removing one row of each cell type
        loo = {
            (1, 1): _count_metric(metric, tp - 1, fp, fn, tn),
            (0, 1): _count_metric(metric, tp, fp - 1, fn, tn),
            (1, 0): _count_metric(metric, tp, fp, fn - 1, tn),
            (0, 0): _count_metric(metric, tp, fp, fn, tn - 1),
        }
        out = np.empty(n)
        for (yt_v, yp_v), val in loo.items():
            out[(y_true == yt_v) & (y_pred == yp_v)] = val
        return out
    # Average Precision
    if n <= max_groups:
        blocks = [np.array([i]) for i in range(n)]
    else:
        order = np.random.default_rng(seed).permutation(n)
        blocks = np.array_split(order, max_groups)
    keep = np.ones(n, bool)
    reps = []
    for b in blocks:
        keep[b] = False
        yt = y_true[keep]
        reps.append(
            average_precision_score(yt, y_prob[keep])
            if 0 < yt.sum() < len(yt)
            else np.nan
        )
        keep[b] = True
    return np.asarray(reps)


# metrics summarize_model_performance can bootstrap, in table order
BOOTSTRAP_METRICS = (
    "Precision/PPV",
    "Average Precision",
    "Sensitivity/Recall",
    "Specificity",
    "F1-Score",
    "AUC ROC",
    "Brier Score",
)
_COUNT_METRICS = ("Precision/PPV", "Sensitivity/Recall", "Specificity", "F1-Score")
_BOOTSTRAP_ALIASES = {
    "precision": "Precision/PPV",
    "ppv": "Precision/PPV",
    "average_precision": "Average Precision",
    "ap": "Average Precision",
    "recall": "Sensitivity/Recall",
    "sensitivity": "Sensitivity/Recall",
    "specificity": "Specificity",
    "f1": "F1-Score",
    "f1_score": "F1-Score",
    "auc": "AUC ROC",
    "roc_auc": "AUC ROC",
    "auc_roc": "AUC ROC",
    "brier": "Brier Score",
    "brier_score": "Brier Score",
}


def _resolve_bootstrap_metrics(metrics):
    """
    Map `bootstrap_metrics` to table metric names, in table order.

    Accepts None or "all" (every metric), a single name, or a list. Names
    may be the table labels ("AUC ROC") or short aliases ("auc").

    Raises:
    - ValueError: For an unknown name or an empty selection.
    """
    if metrics is None or (isinstance(metrics, str) and metrics.lower() == "all"):
        return list(BOOTSTRAP_METRICS)
    if isinstance(metrics, str):
        metrics = [metrics]
    chosen = set()
    for m in metrics:
        key = m if m in BOOTSTRAP_METRICS else _BOOTSTRAP_ALIASES.get(str(m).lower())
        if key is None:
            raise ValueError(
                f"Unknown bootstrap metric {m!r}. Choose from {list(BOOTSTRAP_METRICS)} "
                f"or the aliases {sorted(_BOOTSTRAP_ALIASES)}."
            )
        chosen.add(key)
    if not chosen:
        raise ValueError("`bootstrap_metrics` selects no metrics.")
    return [m for m in BOOTSTRAP_METRICS if m in chosen]


def _metric_values(metrics, yt, yp, pr):
    """Unrounded values of the selected metrics for one sample."""
    out = {}
    if any(m in _COUNT_METRICS for m in metrics):
        pos, pp = yt == 1, yp == 1
        tp, fp = np.sum(pos & pp), np.sum(~pos & pp)
        fn, tn = np.sum(pos & ~pp), np.sum(~pos & ~pp)
    for m in metrics:
        if m in _COUNT_METRICS:
            out[m] = float(_count_metric(m, tp, fp, fn, tn))
        elif m == "AUC ROC":
            out[m] = roc_auc_score(yt, pr)
        elif m == "Average Precision":
            out[m] = average_precision_score(yt, pr)
        else:  # Brier Score
            out[m] = float(np.mean((yt - pr) ** 2))
    return out


def _bootstrap_metric_cis(
    y_true,
    y_prob,
    y_pred=None,
    metrics=None,
    n_bootstraps=1000,
    ci_level=0.95,
    random_state=None,
    decimal_places=3,
    ci_method="percentile",
    stratified=False,
    progress_bar=True,
    desc="Bootstrapping",
):
    """
    Bootstrap confidence intervals for classification metrics.

    Each resample draws n rows with replacement, keeping labels, predicted
    labels, and probabilities together. Threshold-based metrics (precision,
    recall, specificity, F1) use the predicted labels as given, so the
    threshold stays fixed across resamples. With `stratified=True`, events
    and non-events are resampled separately, so every resample keeps the
    original event count; otherwise resamples with a single class are
    skipped.

    Interval methods:
    - "percentile": the alpha/2 and 1 - alpha/2 quantiles of the bootstrap
      estimates.
    - "basic": the percentile interval reflected around the estimate,
      (2 * est - upper quantile, 2 * est - lower quantile).
    - "bca": bias-corrected and accelerated (Efron 1987). The bias correction
      comes from the share of bootstrap estimates below the full-sample
      estimate; the acceleration from jackknife replicates.

    Parameters:
    - y_true, y_prob: Labels (0/1) and positive-class probabilities.
    - y_pred: Predicted labels at the model's threshold. Required when a
      threshold-based metric is selected.
    - metrics: None or "all" for every metric in `BOOTSTRAP_METRICS`, or a
      list of names / aliases.
    - progress_bar: Show a tqdm progress bar labelled `desc`.

    Returns:
    - dict mapping "<metric> <level>% CI" to a "(lower, upper)" string.

    Raises:
    - ValueError: If `n_bootstraps` is below 1, `ci_level` is not in (0, 1),
      `ci_method` or a metric is unknown, or `y_pred` is missing for a
      threshold-based metric.
    """
    if not isinstance(n_bootstraps, (int, np.integer)) or n_bootstraps < 1:
        raise ValueError(
            f"`n_bootstraps` must be a positive integer, got {n_bootstraps!r}."
        )
    if not 0 < ci_level < 1:
        raise ValueError(f"`ci_level` must be between 0 and 1, got {ci_level!r}.")
    if ci_method not in _BOOTSTRAP_CI_METHODS:
        raise ValueError(
            f"`ci_method` must be one of {_BOOTSTRAP_CI_METHODS}, got {ci_method!r}."
        )
    metrics = _resolve_bootstrap_metrics(metrics)
    if y_pred is None and any(m in _COUNT_METRICS for m in metrics):
        raise ValueError("`y_pred` is required for threshold-based metrics.")

    yt = np.asarray(y_true).ravel().astype(int)
    pr = np.asarray(y_prob, dtype=float).ravel()
    yp = np.zeros_like(yt) if y_pred is None else np.asarray(y_pred).ravel().astype(int)
    n = len(yt)
    rng = np.random.default_rng(random_state)
    pos_idx, neg_idx = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)

    estimates = _metric_values(metrics, yt, yp, pr)
    scores = {m: [] for m in metrics}
    for _ in tqdm(range(n_bootstraps), desc=desc, disable=not progress_bar):
        if stratified:
            idx = np.concatenate(
                [
                    rng.choice(pos_idx, len(pos_idx), replace=True),
                    rng.choice(neg_idx, len(neg_idx), replace=True),
                ]
            )
        else:
            idx = rng.integers(0, n, n)
        yt_b = yt[idx]
        if yt_b.min() == yt_b.max():
            continue
        for m, v in _metric_values(metrics, yt_b, yp[idx], pr[idx]).items():
            scores[m].append(v)

    pct = f"{ci_level * 100:g}%"
    alpha = 1 - ci_level
    d = decimal_places
    out = {}
    for metric in metrics:
        vals = np.asarray(scores[metric])
        key = f"{metric} {pct} CI"
        if vals.size == 0:
            out[key] = ""
            continue
        est = estimates[metric]
        if ci_method == "bca":
            if np.all(vals == vals[0]):
                lo = hi = float(vals[0])
            else:
                # bias correction; clipped so z0 stays finite
                prop = np.mean(vals < est)
                prop = np.clip(prop, 0.5 / vals.size, 1 - 0.5 / vals.size)
                z0 = norm.ppf(prop)
                a = _bca_acceleration(_jackknife_replicates(metric, yt, pr, yp))
                z = norm.ppf([alpha / 2, 1 - alpha / 2])
                adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
                lo, hi = np.quantile(vals, adj)
        else:
            q_lo, q_hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
            lo, hi = (
                (2 * est - q_hi, 2 * est - q_lo)
                if ci_method == "basic"
                else (q_lo, q_hi)
            )
        out[key] = f"({lo:.{d}f}, {hi:.{d}f})"
    return out


def _class_support(y_true, c):
    """One-vs-rest support for class `c` in `y_true`: 'n = 1,234, 4.1%'."""
    y_arr = np.asarray(y_true).ravel()
    n_c = int((y_arr == c).sum())
    return f"n = {n_c:,}, {n_c / len(y_arr):.1%}"


################################################################################
######################## Calibration Binning Helpers ###########################
################################################################################

_CALIBRATION_STRATEGIES = ("uniform", "quantile")


def _calibration_bins(y_true, y_prob, n_bins, strategy="uniform"):
    """
    Bin predicted probabilities and return per-bin calibration statistics.

    Uses the same bin edges and bin assignment as
    `sklearn.calibration.calibration_curve`, so `frac_pos` and `mean_pred`
    match its `prob_true` and `prob_pred` exactly. Empty bins are dropped.

    Parameters:
    - y_true (array-like): True binary labels, coded {0, 1} or {-1, 1}.
    - y_prob (array-like): Predicted probabilities of the positive class.
    - n_bins (int): Number of bins.
    - strategy (str, default="uniform"): "uniform" for equal-width bins on
      [0, 1], "quantile" for bins holding roughly equal numbers of samples.

    Returns:
    - dict with numpy arrays, one entry per non-empty bin:
      "mean_pred" (mean predicted probability), "frac_pos" (observed
      fraction of positives), "n" (samples in bin), "events" (positives
      in bin), "min_pred" and "max_pred" (range of predictions in bin).

    Raises:
    - ValueError: If `strategy` is not "uniform" or "quantile", if `y_prob`
      falls outside [0, 1], or if `y_true` is not binary {0, 1} or {-1, 1}.
    """
    if strategy not in _CALIBRATION_STRATEGIES:
        raise ValueError(
            f"`strategy` must be one of {_CALIBRATION_STRATEGIES}, got {strategy!r}."
        )

    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if len(y_true) != len(y_prob):
        raise ValueError(
            f"`y_true` and `y_prob` lengths differ ({len(y_true)} vs {len(y_prob)})."
        )
    if y_prob.min() < 0 or y_prob.max() > 1:
        raise ValueError("y_prob has values outside [0, 1].")

    labels = np.unique(y_true)
    if not (np.isin(labels, [0, 1]).all() or np.isin(labels, [-1, 1]).all()):
        raise ValueError(
            f"Calibration requires binary labels coded {{0, 1}} or {{-1, 1}}. "
            f"Provided labels {labels}."
        )
    y_pos = (y_true == 1).astype(float)

    # same edges sklearn uses
    if strategy == "quantile":
        edges = np.percentile(y_prob, np.linspace(0, 1, n_bins + 1) * 100)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_ids = np.searchsorted(edges[1:-1], y_prob)
    n = np.bincount(bin_ids, minlength=n_bins)
    events = np.bincount(bin_ids, weights=y_pos, minlength=n_bins)
    pred_sum = np.bincount(bin_ids, weights=y_prob, minlength=n_bins)

    pred_min = np.full(n_bins, np.inf)
    pred_max = np.full(n_bins, -np.inf)
    np.minimum.at(pred_min, bin_ids, y_prob)
    np.maximum.at(pred_max, bin_ids, y_prob)

    keep = n != 0
    n, events, pred_sum = n[keep], events[keep], pred_sum[keep]
    return {
        "mean_pred": pred_sum / n,
        "frac_pos": events / n,
        "n": n,
        "events": events.astype(int),
        "min_pred": pred_min[keep],
        "max_pred": pred_max[keep],
    }


def _wilson_ci(k, n, z=1.96):
    """
    Wilson score interval for a binomial proportion k / n.

    The bounds are clamped so the interval always contains the observed
    proportion and stays within [0, 1]. Without the clamp, floating-point
    error at k = 0 or k = n can push a bound a hair past p, which gives a
    negative error-bar length.

    Returns:
    - (lower, upper) tuple of floats; (nan, nan) when n is 0.
    """
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo = max(0.0, min(centre - half, p))
    hi = min(1.0, max(centre + half, p))
    return lo, hi


# interval methods available to `_calibration_ci`; add "clopper_pearson" here
_CALIBRATION_CI_METHODS = {"wilson": _wilson_ci}


def _calibration_ci(events, n, method="wilson", level=0.95):
    """
    Per-bin confidence intervals for the observed fraction of positives.

    Parameters:
    - events (array-like): Positives per bin.
    - n (array-like): Samples per bin.
    - method (str, default="wilson"): Interval method. One of the keys of
      `_CALIBRATION_CI_METHODS`.
    - level (float, default=0.95): Confidence level, strictly between 0 and 1.

    Returns:
    - (lower, upper) tuple of numpy arrays, one value per bin.

    Raises:
    - ValueError: If `method` is unknown or `level` is not in (0, 1).
    """
    if method not in _CALIBRATION_CI_METHODS:
        raise ValueError(
            f"`ci_method` must be one of {tuple(_CALIBRATION_CI_METHODS)}, "
            f"got {method!r}."
        )
    if not 0 < level < 1:
        raise ValueError(f"`ci_level` must be between 0 and 1, got {level!r}.")

    z = norm.ppf(1 - (1 - level) / 2)
    ci_func = _CALIBRATION_CI_METHODS[method]
    bounds = np.array([ci_func(k, m, z=z) for k, m in zip(events, n)], dtype=float)
    return bounds[:, 0], bounds[:, 1]


def compute_multiclass_metrics(
    y_true, y_pred, y_prob, classes, average="macro", decimal_places=3
):
    """Compute multiclass classification performance metrics.

    Precision, recall, F1, and specificity are computed one-vs-rest per class
    and combined with `average`. AUC ROC and Average Precision use one-vs-rest
    on the binarized labels. Brier Score is the multiclass form: the mean over
    observations of the summed squared error across the one-hot classes.

    Parameters
    ----------
    y_true : array-like
        True class labels.
    y_pred : array-like
        Predicted class labels.
    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities, columns ordered as `classes`.
    classes : array-like
        Class labels in the column order of `y_prob`.
    average : {"macro", "weighted", "micro"}, default="macro"
        Averaging across classes.
    decimal_places : int, default=3
        Rounding for returned values.

    Raises
    ------
    ValueError
        If `y_prob` does not have one column per class, or if `y_true` is
        missing any class (one-vs-rest AUC is undefined for that class).
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_prob = np.asarray(y_prob, dtype=float)
    classes = np.asarray(classes)

    if y_prob.ndim != 2 or y_prob.shape[1] != len(classes):
        raise ValueError(
            f"y_prob must have shape (n_samples, {len(classes)}), "
            f"got {y_prob.shape}."
        )
    missing = np.setdiff1d(classes, np.unique(y_true))
    if missing.size:
        raise ValueError(
            f"y_true is missing class(es) {missing.tolist()}; one-vs-rest "
            "metrics are undefined for an absent class."
        )

    y_bin = label_binarize(y_true, classes=classes)

    # Specificity per class from the one-vs-rest confusion counts
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    if average == "micro":
        specificity = tn.sum() / (tn.sum() + fp.sum())
    else:
        per_class = np.divide(
            tn, tn + fp, out=np.zeros(len(classes)), where=(tn + fp) > 0
        )
        weights = cm.sum(axis=1) if average == "weighted" else None
        specificity = np.average(per_class, weights=weights)

    label_kw = dict(labels=classes, average=average, zero_division=0)
    return {
        "Precision/PPV": round(
            float(precision_score(y_true, y_pred, **label_kw)), decimal_places
        ),
        "Average Precision": round(
            float(average_precision_score(y_bin, y_prob, average=average)),
            decimal_places,
        ),
        "Sensitivity/Recall": round(
            float(recall_score(y_true, y_pred, **label_kw)), decimal_places
        ),
        "Specificity": round(float(specificity), decimal_places),
        "F1-Score": round(float(f1_score(y_true, y_pred, **label_kw)), decimal_places),
        "AUC ROC": round(
            float(roc_auc_score(y_bin, y_prob, average=average)), decimal_places
        ),
        "Brier Score": round(
            float(np.mean(np.sum((y_prob - y_bin) ** 2, axis=1))), decimal_places
        ),
    }


def compute_multiclass_metrics_by_class(
    y_true, y_pred, y_prob, classes, decimal_places=3
):
    """Compute one-vs-rest metrics for each class of a multiclass model.

    Each class is scored as a binary problem (that class vs. all others) with
    the same definitions as `compute_classification_metrics`, so per-class
    values read like binary results. Brier Score here is the binary one-vs-rest
    score for that class (range 0 to 1), unlike the summed multiclass Brier
    (range 0 to 2) returned by `compute_multiclass_metrics`.

    Returns
    -------
    dict
        {class_label: {metric: value, ..., "Support": n_true}} in `classes`
        order.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_prob = np.asarray(y_prob, dtype=float)

    missing = np.setdiff1d(classes, np.unique(y_true))
    if missing.size:
        raise ValueError(
            f"y_true has no cases of class(es) {missing.tolist()}; one-vs-rest "
            "metrics are undefined for an absent class."
        )

    out = {}
    for j, c in enumerate(classes):
        yt = (y_true == c).astype(int)
        yp = (y_pred == c).astype(int)
        m = compute_classification_metrics(
            yt, yp, y_prob[:, j], threshold=0.5, decimal_places=decimal_places
        )
        m.pop("Model Threshold")
        m["Support"] = int(yt.sum())
        out[c] = m
    return out


################################################################################
############################# Multiclass Helpers ###############################
################################################################################


def _is_multiclass_input(y_prob=None, y=None):
    """True for a 2D probability matrix with more than two columns, or, when
    no probabilities are given, a target with more than two classes."""
    if y_prob is not None:
        return np.ndim(y_prob) == 2 and np.shape(y_prob)[1] > 2
    if y is not None:
        return len(np.unique(np.asarray(y).ravel())) > 2
    return False


def _reject_multiclass(func_name, y_prob=None, y=None):
    """Raise a clear error when multiclass input reaches a binary-only function."""
    if _is_multiclass_input(y_prob=y_prob, y=y):
        raise ValueError(
            f"{func_name} supports binary classification only; the input "
            "has more than two classes."
        )


def get_multiclass_proba(model, X):
    """Return (probability matrix, classes) for a multiclass model.

    Uses the model_tuner `test_model` when present, mirroring `get_predictions`.
    `classes` is None when the estimator does not expose `classes_`.

    Raises
    ------
    NotImplementedError
        For k-fold models, whose out-of-fold probabilities should be passed as
        `y_prob` instead.
    """
    if getattr(model, "kfold", False):
        raise NotImplementedError(
            "k-fold evaluation is not supported for multiclass models; pass "
            "out-of-fold y_prob instead."
        )
    test_model = model.test_model if hasattr(model, "test_model") else model
    proba = np.asarray(test_model.predict_proba(X))
    return proba, _model_classes(model)


def _model_classes(model):
    """The fitted model's `classes_`, or None when it cannot be found.

    model_tuner wrappers keep `classes_` on the fitted estimator inside them
    rather than on the wrapper itself.
    """
    test_model = model.test_model if hasattr(model, "test_model") else model
    for obj in (test_model, model, getattr(model, "estimator", None)):
        classes = getattr(obj, "classes_", None)
        if classes is not None:
            return classes
    return None


def _is_multiclass_model(model, y):
    """Multiclass check for the model + X path.

    Goes by the model's own classes when available, so a test set that happens
    to contain only two of a model's classes is still treated as multiclass.
    Falls back to the number of classes in `y`.
    """
    classes = _model_classes(model)
    if classes is not None:
        return len(classes) > 2
    return _is_multiclass_input(y=y)


def _resolve_classes(classes, y_true, n_columns, class_labels=None):
    """Class labels for the probability columns, and y expressed in them.

    Returns
    -------
    (classes, y_true)
        `classes[j]` labels probability column j; `y_true` uses the same
        labels.

    With `class_labels`, `class_labels[j]` names column j explicitly (the
    model's `classes_` order). `y_true` may hold those names, the model's
    `classes_` values, or column positions 0..K-1 when `classes_` is unknown;
    it is returned as names. Nothing is inferred, so no warning is issued.

    Without `class_labels`, uses the model's `classes_` when they match the
    labels in `y_true`; otherwise the sorted unique labels of `y_true`, which
    only line up with the columns when every class appears in `y_true`. A
    count mismatch raises instead of silently mislabeling.
    """
    if class_labels is not None:
        names = np.asarray([str(c) for c in class_labels], dtype=object)
        if len(names) != n_columns:
            raise ValueError(
                f"class_labels has {len(names)} entries but the probabilities "
                f"have {n_columns} columns."
            )
        y_arr = np.asarray(y_true).ravel()
        y_str = np.asarray([str(v) for v in y_arr], dtype=object)
        if np.isin(y_str, names).all():
            return names, y_str
        if classes is not None:
            codes = np.asarray(classes)
        elif np.isin(y_arr, np.arange(n_columns)).all():
            codes = np.arange(n_columns)
        else:
            # y_prob path: columns follow the sorted labels in y
            codes = np.unique(y_arr)
        if len(codes) == n_columns and np.isin(y_arr, codes).all():
            lookup = {c: names[j] for j, c in enumerate(codes.tolist())}
            return names, np.asarray([lookup[v] for v in y_arr.tolist()], dtype=object)
        unknown = np.setdiff1d(y_str, names)[:5].tolist()
        raise ValueError(
            f"Labels in y such as {unknown} are neither in class_labels nor "
            "among the model's classes."
        )

    y_labels = np.unique(np.asarray(y_true).ravel())
    if classes is not None:
        classes = np.asarray(classes)
        if np.isin(y_labels, classes).all():
            return classes, y_true
        # Labels in y are not the model's classes_, e.g. the model was fit on
        # encoded targets (0..K-1) and y holds the original labels. Sorted y
        # labels match a sorted encoding, so use them when the counts agree.
        if len(y_labels) == n_columns:
            warnings.warn(
                f"The model's classes_ {classes.tolist()} do not match the "
                f"labels in y {y_labels.tolist()}; using the sorted labels in "
                "y. This assumes the model was fit on label-encoded targets. "
                "Pass `class_labels` to set the mapping explicitly.",
                UserWarning,
                stacklevel=3,
            )
            return y_labels, y_true
        raise ValueError(
            f"The labels in y {y_labels.tolist()} do not match the model's "
            f"classes_ {classes.tolist()}."
        )
    if len(y_labels) != n_columns:
        raise ValueError(
            f"Probabilities have {n_columns} columns but {len(y_labels)} class "
            "labels were found. When the model does not expose `classes_`, "
            "every class must appear in `y`."
        )
    return y_labels, y_true


def _ovr_curves(y_true, y_prob, classes, kind="roc"):
    """One-vs-rest curves for each class.

    Returns
    -------
    dict
        kind="roc": {class: (fpr, tpr, auc)}
        kind="pr":  {class: (recall, precision, average_precision, aucpr)}
    """
    from sklearn.metrics import roc_curve, precision_recall_curve, auc

    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float)
    out = {}
    for j, c in enumerate(classes):
        yt = (y_true == c).astype(int)
        if kind == "roc":
            fpr, tpr, _ = roc_curve(yt, y_prob[:, j])
            out[c] = (fpr, tpr, roc_auc_score(yt, y_prob[:, j]))
        else:
            precision, recall, _ = precision_recall_curve(yt, y_prob[:, j])
            out[c] = (
                recall,
                precision,
                average_precision_score(yt, y_prob[:, j]),
                auc(recall, precision),
            )
    return out


def _macro_average_curve(curves):
    """Macro-average a set of one-vs-rest curves on a common x grid.

    Each curve is (x, y, ...). Values are interpolated onto the union of all
    x points and averaged across classes, as in the scikit-learn macro-average
    ROC example. Works for ROC (fpr, tpr) and PR (recall, precision) curves.
    """
    xs = [np.asarray(v[0]) for v in curves.values()]
    ys = [np.asarray(v[1]) for v in curves.values()]
    grid = np.unique(np.concatenate(xs))
    mean_y = np.zeros_like(grid, dtype=float)
    for x, y in zip(xs, ys):
        order = np.argsort(x, kind="stable")  # PR recall comes in descending
        mean_y += np.interp(grid, x[order], y[order])
    return grid, mean_y / len(xs)


def compute_regression_metrics(
    y_true, y_pred, n_features=None, include_adjusted_r2=False, decimal_places=3
):
    """Compute regression performance metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    exp_var = explained_variance_score(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = (
        np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        if np.any(mask)
        else np.nan
    )
    metrics = {
        "MAE": round(mae, decimal_places),
        "MAPE": round(mape, decimal_places) if not np.isnan(mape) else "NaN",
        "MSE": round(mse, decimal_places),
        "RMSE": round(rmse, decimal_places),
        "Expl. Var.": round(exp_var, decimal_places),
        "R^2": round(r2, decimal_places),
    }

    if include_adjusted_r2 and n_features is not None:
        n = len(y_true)
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
        metrics["Adj. R^2"] = round(adj_r2, decimal_places)

    return metrics


def compute_leverage_and_cooks_distance(X, standardized_residuals):
    """
    Compute leverage (hat values) and Cook's distance.

    Parameters
    ----------
    X : array-like or DataFrame
        Feature matrix
    standardized_residuals : array-like
        Standardized residuals

    Returns
    -------
    tuple
        (leverage, cooks_d, n, p) or (None, None, None, None) if calculation fails
    """
    try:
        # Convert to array if needed
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X

        # Add constant for intercept
        X_with_intercept = np.column_stack([np.ones(len(X_array)), X_array])

        # Hat matrix diagonal - use pinv for stability
        H = (
            X_with_intercept
            @ np.linalg.pinv(X_with_intercept.T @ X_with_intercept)
            @ X_with_intercept.T
        )
        leverage = np.diag(H)

        # Cook's distance
        n = len(standardized_residuals)
        p = X_with_intercept.shape[1]
        cooks_d = (standardized_residuals**2 / p) * (leverage / (1 - leverage))

        return leverage, cooks_d, n, p

    except Exception as e:
        return None, None, None, None


################################################################################
########################## Model Venn Diagram Helpers ##########################
################################################################################

_VENN_CATEGORY_SPEC = {
    "TP": dict(
        title="True Positives  (correctly caught)",
        subpop_val=1,
        in_set_val=1,
        both_role="both catch",
        outside_label="both miss (FN)",
        subpop_name="actual positives",
    ),
    "FP": dict(
        title="False Positives  (false alarms)",
        subpop_val=0,
        in_set_val=1,
        both_role="both false-alarm",
        outside_label="both clear (TN)",
        subpop_name="actual negatives",
    ),
    "FN": dict(
        title="False Negatives  (missed positives)",
        subpop_val=1,
        in_set_val=0,
        both_role="both miss",
        outside_label="both catch (TP)",
        subpop_name="actual positives",
    ),
    "TN": dict(
        title="True Negatives  (correctly cleared)",
        subpop_val=0,
        in_set_val=0,
        both_role="both correct",
        outside_label="both false-alarm (FP)",
        subpop_name="actual negatives",
    ),
}


def _venn_blend(c1, c2):
    """Return the RGB midpoint of two matplotlib color specs."""
    r1, g1, b1 = to_rgb(c1)
    r2, g2, b2 = to_rgb(c2)
    return ((r1 + r2) / 2, (g1 + g2) / 2, (b1 + b2) / 2)


def _venn_resolve_side(
    side,
    y_pred,
    model,
    X,
    y_true=None,
    y_prob=None,
    threshold=None,
    score=None,
):
    """Return integer 1-D array of predictions for one side.

    Accepts three mutually exclusive input paths for the same side:
        * y_pred  -- binary predictions, used as-is
        * y_prob  -- positive-class probabilities, thresholded internally
                     via threshold (defaulting to 0.5 if unset)
        * model + X -- predictions generated via the library's standard
                     `get_predictions` helper. The model's stored
                     `.threshold` attribute is looked up automatically
                     (falling back to 0.5 if absent); threshold
                     overrides; score picks a non-default key from the
                     model's threshold dict.
    """
    # TP/FP/FN/TN categories are binary by definition
    if y_true is not None:
        _reject_multiclass("The overlap functions", y=y_true)
    if y_prob is not None:
        _reject_multiclass("The overlap functions", y_prob=y_prob)

    provided = sum(v is not None for v in (y_pred, y_prob, model))
    if provided > 1:
        raise ValueError(
            f"For side {side!r}, supply only one of "
            f"y_pred_{side}, y_prob_{side}, or model_{side}."
        )
    if y_pred is not None:
        return np.asarray(y_pred).ravel().astype(int)
    if y_prob is not None:
        threshold = threshold if threshold is not None else 0.5
        return (np.asarray(y_prob).ravel() >= threshold).astype(int)
    if model is not None:
        if X is None:
            raise ValueError(
                f"model_{side} given but X_{side} is missing "
                f"(or pass X_a alone if both models share features)."
            )
        if not hasattr(model, "predict"):
            raise TypeError(f"model_{side} has no .predict() method.")
        _, _, y_pred, _ = get_predictions(
            model,
            X,
            y_true,
            model_threshold=True,
            custom_threshold=threshold,
            score=score,
        )
        return np.asarray(y_pred).ravel().astype(int)
    raise ValueError(
        f"Provide one of y_pred_{side}, y_prob_{side}, " f"or (model_{side}, X_{side})."
    )


def _venn_category_counts(y_true, y_pred_a, y_pred_b, cat):
    """Return (a_only, b_only, both, outside, n_sub) counts for one Venn category."""
    spec = _VENN_CATEGORY_SPEC[cat]
    sub = y_true == spec["subpop_val"]
    in_a = y_pred_a == spec["in_set_val"]
    in_b = y_pred_b == spec["in_set_val"]
    a_only = int((sub & in_a & ~in_b).sum())
    b_only = int((sub & ~in_a & in_b).sum())
    both = int((sub & in_a & in_b).sum())
    outside = int((sub & ~in_a & ~in_b).sum())
    return a_only, b_only, both, outside, int(sub.sum())


def _require_venn2():
    """
    Import `venn2` from the optional `matplotlib-venn` dependency.

    Raises:
    - ImportError: If `matplotlib-venn` is not installed.
    """
    try:
        from matplotlib_venn import venn2
    except ImportError as e:
        raise ImportError(
            "Venn diagrams require the optional 'matplotlib-venn' dependency. "
            "Install it with: pip install model_metrics[venn]"
        ) from e
    return venn2


def _draw_one_venn(
    ax,
    cat,
    counts,
    label_a,
    label_b,
    inner_fontsize,
    outer_fontsize,
    title_fontsize,
    colors,
    alpha,
    title_override=None,
    title_pad=None,
    label_kwgs=None,
):
    """Render one category's overlap Venn into the provided axes."""
    spec = _VENN_CATEGORY_SPEC[cat]
    a_only, b_only, both, outside, n_sub = counts
    a_total = a_only + both
    b_total = b_only + both

    opts = {
        "show_title": True,
        "show_subtitle": True,
        "show_set_labels": True,
        "show_set_totals": True,
        "show_inner_count": True,
        "show_inner_role": True,
    }
    if label_kwgs:
        opts.update(label_kwgs)

    # Build set labels beneath each circle
    if opts["show_set_labels"] and opts["show_set_totals"]:
        set_label_a = f"{label_a}\n{cat} total: {a_total:,}"
        set_label_b = f"{label_b}\n{cat} total: {b_total:,}"
    elif opts["show_set_labels"]:
        set_label_a, set_label_b = label_a, label_b
    elif opts["show_set_totals"]:
        set_label_a = f"{cat} total: {a_total:,}"
        set_label_b = f"{cat} total: {b_total:,}"
    else:
        set_label_a, set_label_b = "", ""

    venn2 = _require_venn2()
    v = venn2(
        subsets=(1, 1, 1),
        set_labels=(set_label_a, set_label_b),
        ax=ax,
    )

    if colors is not None:
        if len(colors) == 2:
            c_a, c_b = colors
            c_both = _venn_blend(c_a, c_b)
        elif len(colors) == 3:
            c_a, c_b, c_both = colors
        else:
            raise ValueError("colors must be a 2- or 3-tuple of color specs.")
        for rid, c in (("10", c_a), ("01", c_b), ("11", c_both)):
            patch = v.get_patch_by_id(rid)
            if patch is not None:
                patch.set_color(c)
                patch.set_alpha(alpha)

    # Inner region labels (count + role, either, or neither)
    for rid, count, role in (
        ("10", a_only, f"{label_a}"),
        ("01", b_only, f"{label_b}"),
        ("11", both, spec["both_role"]),
    ):
        lab = v.get_label_by_id(rid)
        if lab is None:
            continue
        parts = []
        if opts["show_inner_count"]:
            parts.append(f"{count:,}")
        if opts["show_inner_role"]:
            parts.append(role)
        lab.set_text("\n".join(parts))
        lab.set_fontsize(inner_fontsize)

    for sl in v.set_labels:
        if sl is not None:
            sl.set_fontsize(outer_fontsize)

    # Title
    if not opts["show_title"]:
        ax.set_title("")
        return

    main_title = title_override if title_override is not None else spec["title"]
    if opts["show_subtitle"]:
        full_title = (
            f"{main_title}\n"
            f"Out of {n_sub:,} {spec['subpop_name']}\n"
            f"{spec['outside_label']}: {outside:,}"
        )
    else:
        full_title = main_title
    ax.set_title(
        full_title,
        fontsize=title_fontsize,
        weight="bold",
        pad=title_pad if title_pad is not None else 2.0,
    )


def _venn_default_figsize(
    counts_per_cat,
    categories,
    titles,
    label_kwgs,
    title_fontsize,
    ncols,
    nrows,
):
    """Size the figure so the longest rendered title fits without overflow."""
    opts = label_kwgs or {}
    show_title = opts.get("show_title", True)
    show_subtitle = opts.get("show_subtitle", True)

    max_chars = 0
    if show_title:
        for cat in categories:
            spec = _VENN_CATEGORY_SPEC[cat]
            heading = (titles or {}).get(cat, spec["title"])
            max_chars = max(max_chars, len(heading))
            if show_subtitle:
                _, _, _, outside, n_sub = counts_per_cat[cat]
                # subtitle is rendered on two lines, size to the longer one
                line1 = f"Out of {n_sub:,} {spec['subpop_name']}"
                line2 = f"{spec['outside_label']}: {outside:,}"
                max_chars = max(max_chars, len(line1), len(line2))

    char_w_inches = title_fontsize * 0.009
    panel_w = max(5.5, max_chars * char_w_inches + 0.6)
    panel_h = 5.0
    return (panel_w * ncols, panel_h * nrows)


def _overlap_table_categorize(yt, yp):
    cats = np.empty(len(yt), dtype=object)
    cats[(yt == 1) & (yp == 1)] = "TP"
    cats[(yt == 1) & (yp == 0)] = "FN"
    cats[(yt == 0) & (yp == 1)] = "FP"
    cats[(yt == 0) & (yp == 0)] = "TN"
    return cats


def _print_overlap_summary_legend(label_a="Model A", label_b="Model B"):
    """Print the column-meaning legend for overlap_summary output."""
    text = f"""\
overlap_summary columns
-----------------------
Rows: confusion-matrix category (TP, FP, FN, TN).

  n_{label_a:<14} count {label_a} placed in this category
  n_{label_b:<14} count {label_b} placed in this category
  both             both models agreed on this category for the same observation
  {label_a}_only{' ' * max(0, 11 - len(label_a))} {label_a} placed it here, {label_b} didn't
  {label_b}_only{' ' * max(0, 11 - len(label_b))} {label_b} placed it here, {label_a} didn't
  outside          in the subpop but neither model placed it here
  subpop           denominator: actual positives for TP/FN,
                   actual negatives for FP/TN

Identity:  both + {label_a}_only + {label_b}_only + outside == subpop
"""
    print(text)


def _draw_crosstab_matrix(
    ax, ct, label_a, label_b, colors, cell_fontsize, label_fontsize
):
    """Render the 4x4 crosstab grid with per-cell colors and counts."""
    from matplotlib.patches import Rectangle

    order = list(ct.index)
    pos = {"TP", "FN"}
    n = len(order)

    for i, ra in enumerate(order):
        for j, cb in enumerate(order):
            yi = n - 1 - i  # invert so row 0 (TP) is at the top
            if (ra in pos) != (cb in pos):
                fc, tc = colors["impossible"], "#9aa0a6"
            elif ra == cb:
                fc, tc = colors["agree"], "#1e7e34"
            else:
                fc, tc = colors["disagree"], "#c82333"

            ax.add_patch(
                Rectangle(
                    (j, yi),
                    1,
                    1,
                    facecolor=fc,
                    edgecolor="white",
                    linewidth=2,
                )
            )
            val = ct.iat[i, j]
            text = (
                "-" if (isinstance(val, float) and np.isnan(val)) else f"{int(val):,}"
            )
            ax.text(
                j + 0.5,
                yi + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=cell_fontsize,
                color=tc,
                weight="bold",
            )

    # row labels (label_a categories, on the left)
    for i, ra in enumerate(order):
        ax.text(
            -0.15,
            n - 1 - i + 0.5,
            ra,
            ha="right",
            va="center",
            fontsize=label_fontsize,
            weight="bold",
        )
    # column labels (label_b categories, along the top)
    for j, cb in enumerate(order):
        ax.text(
            j + 0.5,
            n + 0.15,
            cb,
            ha="center",
            va="bottom",
            fontsize=label_fontsize,
            weight="bold",
        )

    # axis-level labels (label_a vertical on left, label_b above the columns)
    ax.text(
        -0.75,
        n / 2,
        label_a,
        ha="center",
        va="center",
        fontsize=label_fontsize + 1,
        rotation=90,
        weight="bold",
    )
    ax.text(
        n / 2,
        n + 0.55,
        label_b,
        ha="center",
        va="bottom",
        fontsize=label_fontsize + 1,
        weight="bold",
    )

    ax.set_xlim(-1.0, n + 0.2)
    ax.set_ylim(-0.3, n + 0.85)
    ax.set_aspect("equal", anchor="N")
    ax.axis("off")


def _draw_crosstab_summary(
    ax, label_b, stats, fontsize, label_fontsize=12, body_fontsize=None
):
    """Render the right-hand swap-summary text block."""
    ax.axis("off")

    if body_fontsize is None:
        body_fontsize = fontsize - 1  # preserves original default exactly

    blocks = [
        (
            f"{stats['both_fn']:,} shared false negatives",
            "#a04500",
            "Both models miss the same hard positive cases.",
        ),
        (
            f"{stats['both_tn']:,} shared true negatives",
            "#1e7e34",
            "Both models correctly rule out the same easy negatives.",
        ),
        (
            f"{stats['b_extra_tp']:,} vs {stats['b_lost_tp']:,} TP swap",
            "#1f5fb0",
            f"{label_b} catches {stats['b_extra_tp']:,} extra positives, "
            f"misses {stats['b_lost_tp']:,}. Net: {stats['net_tp']:+,} TPs.",
        ),
        (
            f"{stats['b_extra_fp']:,} vs {stats['b_avoided_fp']:,} FP swap",
            "#a02838",
            f"{label_b} adds {stats['b_extra_fp']:,} false alarms, "
            f"avoids {stats['b_avoided_fp']:,}. Net: {stats['net_fp']:+,} FPs.",
        ),
    ]

    y = 0.98
    for headline, color, body in blocks:
        ax.text(
            0.0,
            y,
            headline,
            ha="left",
            va="top",
            fontsize=label_fontsize + 5,  # was: fontsize + 6
            color=color,
            weight="bold",
            transform=ax.transAxes,
        )
        y -= 0.07
        ax.text(
            0.0,
            y,
            body,
            ha="left",
            va="top",
            fontsize=body_fontsize,  # was: fontsize - 1
            color="#5a6268",
            style="italic",
            transform=ax.transAxes,
            wrap=True,
        )
        y -= 0.14


def _draw_crosstab_legend(ax, colors, fontsize):
    """Render a horizontal color-legend strip."""
    from matplotlib.patches import Patch

    ax.axis("off")
    ax.legend(
        handles=[
            Patch(facecolor=colors["agree"], edgecolor="#999", label="agree"),
            Patch(
                facecolor=colors["disagree"], edgecolor="#999", label="disagree (swap)"
            ),
            Patch(
                facecolor=colors["impossible"],
                edgecolor="#999",
                label="impossible (true label conflict)",
            ),
        ],
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=fontsize,
    )


def _print_overlap_crosstab_legend(ct, label_a="Model A", label_b="Model B"):
    """Print the cell-meaning legend and derived swap summary for
    overlap_crosstab. Expects the raw integer-count crosstab."""
    total = int(ct.values.sum())
    agree = int(np.trace(ct.values))
    disagree = total - agree
    agree_pct = (agree / total * 100) if total else 0.0

    both_tp = int(ct.loc["TP", "TP"])
    both_fp = int(ct.loc["FP", "FP"])
    both_fn = int(ct.loc["FN", "FN"])
    both_tn = int(ct.loc["TN", "TN"])

    b_extra_tp = int(ct.loc["FN", "TP"])  # a missed, b caught
    b_lost_tp = int(ct.loc["TP", "FN"])  # a caught, b missed
    b_extra_fp = int(ct.loc["TN", "FP"])  # a cleared, b false-alarmed
    b_avoided_fp = int(ct.loc["FP", "TN"])  # a false-alarmed, b cleared

    net_tp = b_extra_tp - b_lost_tp
    net_fp = b_extra_fp - b_avoided_fp

    text = f"""\
overlap_crosstab cells
----------------------
Rows: {label_a}'s confusion-matrix category.
Cols: {label_b}'s confusion-matrix category.

  diagonal            agreement: both models put the observation in the
                      same category. (TP,TP), (FP,FP), (FN,FN), (TN,TN).
  (TP,FN) / (FN,TP)   TP swap: one model catches an actual positive the
                      other misses.
  (FP,TN) / (TN,FP)   FP swap: one model false-alarms on an actual
                      negative the other clears.
  impossible cells    the 8 cells mixing a positive-subpop category
                      (TP, FN) with a negative-subpop one (FP, TN). A
                      single observation cannot be, say, TP for one model
                      and FP for the other, because y_true is fixed.
                      Always 0, or NaN when mask_impossible=True.

Swap summary
------------
  Agreement:     {agree:,} / {total:,}  ({agree_pct:.1f}%)
  Disagreement:  {disagree:,}

  Shared TP:     {both_tp:,}
  Shared FN:     {both_fn:,}
  Shared TN:     {both_tn:,}
  Shared FP:     {both_fp:,}

  TP swap:       {label_b} catches {b_extra_tp:,}, misses {b_lost_tp:,} (net {net_tp:+,} TP)
  FP swap:       {label_b} adds {b_extra_fp:,}, avoids {b_avoided_fp:,} (net {net_fp:+,} FP)
"""
    print(text)


_FONT_ALIASES = {
    "arial": ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "helvetica": [
        "Helvetica",
        "Helvetica Neue",
        "Nimbus Sans",
        "Liberation Sans",
        "DejaVu Sans",
    ],
    "helvetica neue": [
        "Helvetica Neue",
        "Helvetica",
        "Nimbus Sans",
        "Liberation Sans",
        "DejaVu Sans",
    ],
    "times": [
        "Times New Roman",
        "Times",
        "Liberation Serif",
        "Nimbus Roman",
        "DejaVu Serif",
    ],
    "times new roman": [
        "Times New Roman",
        "Times",
        "Liberation Serif",
        "Nimbus Roman",
        "DejaVu Serif",
    ],
    "courier": [
        "Courier New",
        "Courier",
        "Liberation Mono",
        "Nimbus Mono",
        "DejaVu Sans Mono",
    ],
    "courier new": [
        "Courier New",
        "Courier",
        "Liberation Mono",
        "Nimbus Mono",
        "DejaVu Sans Mono",
    ],
    "consolas": [
        "Consolas",
        "Cascadia Code",
        "Cascadia Mono",
        "Source Code Pro",
        "Inconsolata",
        "Liberation Mono",
        "DejaVu Sans Mono",
    ],
    "georgia": ["Georgia", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "verdana": ["Verdana", "Liberation Sans", "DejaVu Sans"],
    "calibri": ["Calibri", "Carlito", "Liberation Sans", "DejaVu Sans"],
    "cambria": ["Cambria", "Caladea", "Liberation Serif", "DejaVu Serif"],
    "tahoma": ["Tahoma", "Liberation Sans", "DejaVu Sans"],
    "garamond": ["Garamond", "EB Garamond", "Liberation Serif", "DejaVu Serif"],
}


def _resolve_font_family(font):
    """Expand a font name (or list of names) to a fallback chain filtered
    to the fonts actually installed on this system.

    Returns None when the input is None (caller should leave rcParams
    untouched).

    Raises
    ------
    ValueError
        If none of the candidate fonts (after alias expansion) are
        installed on the system.
    TypeError
        If `font` is not None, a string, or a list/tuple of strings.
    """
    if font is None:
        return None

    from matplotlib import font_manager

    # build a list of candidates by expanding any aliases
    if isinstance(font, str):
        key = font.lower().strip()
        candidates = _FONT_ALIASES.get(key, [font])
    elif isinstance(font, (list, tuple)):
        candidates = []
        for f in font:
            if isinstance(f, str):
                candidates.extend(_FONT_ALIASES.get(f.lower().strip(), [f]))
            else:
                candidates.append(f)
    else:
        raise TypeError(
            f"font must be a string, a list/tuple of strings, or None. "
            f"Got {type(font).__name__}."
        )

    # filter to fonts actually installed; dedupe while preserving order
    installed, seen = [], set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        try:
            font_manager.findfont(name, fallback_to_default=False)
            installed.append(name)
        except Exception:
            continue

    if not installed:
        raise ValueError(
            f"None of the requested fonts are installed on this system: "
            f"{candidates!r}. Install one of them, pass a font from the "
            f"built-in aliases ({sorted(_FONT_ALIASES)}), or supply your "
            f"own fallback list including one font you know exists. "
            f"To see what's available: "
            f"`sorted({{f.name for f in matplotlib.font_manager.fontManager.ttflist}})`."
        )

    return installed


################################################################################
############################ Regression Helpers ################################
################################################################################


def compute_residual_diagnostics(
    residuals,
    y_true,
    y_pred,
    leverage=None,
    cooks_d=None,
    n_features=None,
    model_name="Model",
    decimal_places=4,
):
    """
    Compute comprehensive residual diagnostic statistics.

    Parameters
    ----------
    residuals : array-like
        Model residuals
    y_true : array-like
        True target values
    y_pred : array-like
        Predicted values
    leverage : array-like, optional
        Leverage values
    cooks_d : array-like, optional
        Cook's distance values
    n_features : int, optional
        Number of features
    model_name : str, default="Model"
        Name of the model
    decimal_places : int, default=4
        Decimal places for rounding

    Returns
    -------
    dict
        Dictionary of diagnostic statistics
    """
    rmse = np.sqrt(np.mean(residuals**2))

    diagnostics = {
        "model_name": model_name,
        "n_observations": len(residuals),
        "n_predictors": n_features if n_features is not None else "N/A",
        "mean_residual": residuals.mean(),
        "std_residual": residuals.std(),
        "min_residual": residuals.min(),
        "max_residual": residuals.max(),
        "mae": np.mean(np.abs(residuals)),
        "rmse": rmse,
    }

    # Add R^2 and Adjusted R^2
    if n_features is not None:
        try:
            reg_metrics = compute_regression_metrics(
                y_true,
                y_pred,
                n_features=n_features,
                include_adjusted_r2=True,
                decimal_places=decimal_places,
            )
            diagnostics["r2"] = reg_metrics["R^2"]
            diagnostics["adj_r2"] = reg_metrics["Adj. R^2"]
        except Exception:
            pass

    # Add normality test
    try:
        jb_stat, jb_pval = jarque_bera(residuals)
        diagnostics["jarque_bera_stat"] = jb_stat
        diagnostics["jarque_bera_pval"] = jb_pval
    except Exception:
        pass

    # Add autocorrelation test
    try:
        dw_stat = durbin_watson(residuals)
        diagnostics["durbin_watson"] = dw_stat
    except Exception:
        pass

    # Add leverage diagnostics
    if leverage is not None and cooks_d is not None:
        diagnostics["max_leverage"] = leverage.max()
        diagnostics["mean_leverage"] = leverage.mean()
        diagnostics["max_cooks_d"] = cooks_d.max()

        if n_features is not None:
            n = len(residuals)
            leverage_threshold = 2 * n_features / n
            diagnostics["leverage_threshold"] = leverage_threshold
            diagnostics["high_leverage_count"] = np.sum(leverage > leverage_threshold)
            diagnostics["influential_points_05"] = np.sum(cooks_d > 0.5)
            diagnostics["influential_points_10"] = np.sum(cooks_d > 1.0)

    return diagnostics


def print_resid_diagnostics_table(diagnostics, decimals=4):
    """
    Print a formatted table of diagnostic statistics.

    Parameters
    ----------
    diagnostics : dict
        Dictionary containing diagnostic statistics
    decimals : int, default=4
        Number of decimal places to display for numeric values
    """
    name = diagnostics.get("model_name", "Model")

    print(f"\n{'='*60}")
    print(f"Residual Diagnostics: {name}")
    print(f"{'='*60}")
    print(f"{'Statistic':<30} {'Value':>20}")
    print(f"{'-'*60}")

    # Basic statistics
    print(f"{'N Observations':<30} {diagnostics['n_observations']:>20}")
    if "n_predictors" in diagnostics and diagnostics["n_predictors"] != "N/A":
        print(f"{'N Predictors':<30} {diagnostics['n_predictors']:>20}")

    # Model fit metrics
    if "r2" in diagnostics:
        print(f"{'-'*60}")
        print(f"{'R-squared':<30} {diagnostics['r2']:>20.{decimals}f}")
    if "adj_r2" in diagnostics:
        print(f"{'Adjusted R-squared':<30} {diagnostics['adj_r2']:>20.{decimals}f}")

    print(f"{'-'*60}")
    # Error metrics
    print(f"{'RMSE':<30} {diagnostics['rmse']:>20.{decimals}f}")
    print(f"{'MAE':<30} {diagnostics['mae']:>20.{decimals}f}")

    print(f"{'-'*60}")
    # Residual statistics
    print(f"{'Mean Residual':<30} {diagnostics['mean_residual']:>20.{decimals}f}")
    print(f"{'Std Residual':<30} {diagnostics['std_residual']:>20.{decimals}f}")
    print(f"{'Min Residual':<30} {diagnostics['min_residual']:>20.{decimals}f}")
    print(f"{'Max Residual':<30} {diagnostics['max_residual']:>20.{decimals}f}")

    # Normality test
    if "jarque_bera_pval" in diagnostics:
        jb_pval = diagnostics["jarque_bera_pval"]
        jb_status = "Normal" if jb_pval > 0.05 else "Non-Normal"
        print(f"{'Jarque-Bera Test':<30} p={jb_pval:.{decimals}f} ({jb_status})")

    # Autocorrelation test
    if "durbin_watson" in diagnostics:
        print(f"{'Durbin-Watson':<30} {diagnostics['durbin_watson']:>20.{decimals}f}")

    # Influence diagnostics
    if "max_leverage" in diagnostics:
        print(f"{'-'*60}")
        print(
            f"{'Mean Leverage':<30} " f"{diagnostics['mean_leverage']:>20.{decimals}f}"
        )
        print(f"{'Max Leverage':<30} " f"{diagnostics['max_leverage']:>20.{decimals}f}")

        if "leverage_threshold" in diagnostics:
            print(
                f"{'Leverage Threshold (2p/n)':<30} "
                f"{diagnostics['leverage_threshold']:>20.{decimals}f}"
            )
        if "high_leverage_count" in diagnostics:
            print(
                f"{'High Leverage Points':<30} "
                f"{diagnostics['high_leverage_count']:>20}"
            )
    # Heteroskedasticity tests
    if "heteroskedasticity_tests" in diagnostics:
        print(f"{'-'*60}")
        print("Heteroskedasticity Tests:")
        for test_name, result in diagnostics["heteroskedasticity_tests"].items():
            if "error" not in result:
                status = (
                    "Heteroskedastic" if result["heteroskedastic"] else "Homoskedastic"
                )
                stat_val = result["statistic"]
                pval = result["pvalue"]
                print(f"{result['test_name']:<28}  p={pval:.{decimals}f} ({status})")

    print(f"{'='*60}\n")


def resid_diagnostics_to_dataframe(diagnostics, flatten_het_tests=True):
    """
    Convert diagnostics dictionary to a pandas DataFrame.

    Parameters
    ----------
    diagnostics : dict
        Dictionary containing diagnostic statistics from show_residual_diagnostics
    flatten_het_tests : bool, default=True
        Whether to flatten heteroskedasticity tests into separate rows.
        If True, creates rows like 'hetero_breusch_pagan_stat',
        'hetero_breusch_pagan_pval'.
        If False, keeps heteroskedasticity_tests as a nested structure.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['Statistic', 'Value']
    """

    # Make a copy to avoid modifying original
    diag_copy = diagnostics.copy()

    # Extract and flatten heteroskedasticity tests if requested
    if flatten_het_tests and "heteroskedasticity_tests" in diag_copy:
        hetero_tests = diag_copy.pop("heteroskedasticity_tests", None)

        if hetero_tests and isinstance(hetero_tests, dict):
            for test_name, result in hetero_tests.items():
                if isinstance(result, dict):
                    if "error" in result:
                        diag_copy[f"hetero_{test_name}_error"] = result["error"]
                    else:
                        diag_copy[f"hetero_{test_name}_stat"] = result.get("statistic")
                        diag_copy[f"hetero_{test_name}_pval"] = result.get("pvalue")
                        diag_copy[f"hetero_{test_name}_heteroskedastic"] = result.get(
                            "heteroskedastic"
                        )

    # Convert to DataFrame
    df = pd.DataFrame.from_dict(diag_copy, orient="index", columns=["Value"])
    df.index.name = "Statistic"
    df = df.reset_index()

    return df


def check_heteroskedasticity(
    residuals, X=None, y_pred=None, test_type="breusch_pagan", decimals=4
):
    """
    Test for heteroskedasticity in residuals.

    Parameters
    ----------
    residuals : array-like
        Model residuals
    X : array-like, optional
        Feature matrix (required for breusch_pagan and white tests)
    y_pred : array-like, optional
        Predicted values (required for goldfeld_quandt and simple tests)
    test_type : str, default="breusch_pagan"
        Type of test to perform. Options:
        - "breusch_pagan": Breusch-Pagan test
        - "white": White's test
        - "goldfeld_quandt": Goldfeld-Quandt test
        - "spearman": Spearman correlation test
        - "all": Run all applicable tests
    decimals : int, default=4
        Decimal places for rounding results.

    Returns
    -------
    dict
        Dictionary containing test results with keys:
        - 'test_name': Name of the test
        - 'statistic': Test statistic
        - 'pvalue': P-value
        - 'heteroskedastic': Boolean (True if heteroskedasticity detected at alpha=0.05)
        - 'interpretation': Text interpretation
    """
    results = {}

    # Prepare X by encoding categorical variables if present
    X_numeric = None
    if X is not None:
        try:
            # Convert to DataFrame if it isn't already
            if isinstance(X, pd.DataFrame):
                X_df = X.copy()
            else:
                X_df = pd.DataFrame(X)

            # Identify categorical columns
            cat_cols = X_df.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()

            if cat_cols:
                # Encode categorical columns using label encoding
                X_encoded = X_df.copy()
                for col in cat_cols:
                    X_encoded[col] = pd.Categorical(X_df[col]).codes
                X_numeric = X_encoded.values
            else:
                # No categorical columns, use as-is
                X_numeric = (
                    X_df.values if isinstance(X, pd.DataFrame) else np.asarray(X)
                )
        except Exception as e:
            # If encoding fails, try to use X as-is
            X_numeric = np.asarray(X)

    if test_type in ["breusch_pagan", "all"]:
        if X_numeric is not None:
            try:
                # Add constant for intercept
                X_with_const = np.column_stack([np.ones(len(X_numeric)), X_numeric])
                lm_stat, lm_pval, f_stat, f_pval = het_breuschpagan(
                    residuals, X_with_const
                )

                het_status = "heteroskedastic" if lm_pval < 0.05 else "homoskedastic"

                results["breusch_pagan"] = {
                    "test_name": "Breusch-Pagan",
                    "statistic": round(lm_stat, decimals),
                    "pvalue": round(lm_pval, decimals),
                    "heteroskedastic": lm_pval < 0.05,
                    "interpretation": (
                        f"BP test: $\\mathit{{p}}$={round(lm_pval, decimals)} "
                        f"({het_status})"
                    ),
                }
            except Exception as e:
                results["breusch_pagan"] = {"error": str(e)}

    if test_type in ["white", "all"]:
        if X_numeric is not None:
            try:
                # Add constant for intercept
                X_with_const = np.column_stack([np.ones(len(X_numeric)), X_numeric])
                lm_stat, lm_pval, f_stat, f_pval = het_white(residuals, X_with_const)

                het_status = "heteroskedastic" if lm_pval < 0.05 else "homoskedastic"

                results["white"] = {
                    "test_name": "White",
                    "statistic": round(lm_stat, decimals),
                    "pvalue": round(lm_pval, decimals),
                    "heteroskedastic": lm_pval < 0.05,
                    "interpretation": (
                        f"White test: $\\mathit{{p}}$={round(lm_pval, decimals)} "
                        f"({het_status})"
                    ),
                }
            except Exception as e:
                results["white"] = {"error": str(e)}

    if test_type in ["goldfeld_quandt", "all"]:
        if X_numeric is not None and y_pred is not None:
            try:
                # Goldfeld-Quandt needs to sort by a predictor variable
                # Sort by predicted values (or first predictor if X has multiple columns)
                if hasattr(X_numeric, "ndim"):
                    if X_numeric.ndim == 1:
                        sort_variable = X_numeric
                    else:
                        sort_variable = y_pred
                else:
                    sort_variable = y_pred

                sort_idx = np.argsort(sort_variable)
                sorted_resid = residuals[sort_idx]

                # Need X matrix for GQ test
                # Convert to numpy array first to handle DataFrame indexing issues
                X_array = np.asarray(X_numeric)

                if X_array.ndim == 1:
                    X_sorted = X_array[sort_idx].reshape(-1, 1)
                else:
                    X_sorted = X_array[sort_idx]

                # Add constant
                X_with_const = np.column_stack([np.ones(len(X_sorted)), X_sorted])

                # het_goldfeldquandt returns (F-stat, p-value, ordering)
                f_stat, f_pval, ordering = het_goldfeldquandt(
                    sorted_resid, X_with_const
                )

                het_status = "heteroskedastic" if f_pval < 0.05 else "homoskedastic"

                results["goldfeld_quandt"] = {
                    "test_name": "Goldfeld-Quandt",
                    "statistic": round(f_stat, decimals),
                    "pvalue": round(f_pval, decimals),
                    "heteroskedastic": f_pval < 0.05,
                    "interpretation": (
                        f"GQ test: $\\mathit{{p}}$={round(f_pval, decimals)} ({het_status})"
                    ),
                }
            except Exception as e:
                results["goldfeld_quandt"] = {"error": str(e)}

    if test_type in ["spearman", "all"]:
        if y_pred is not None:
            try:
                corr, pval = spearmanr(np.abs(residuals), y_pred)

                is_het = pval < 0.05 and abs(corr) > 0.1
                het_status = "heteroskedastic" if is_het else "homoskedastic"

                results["spearman"] = {
                    "test_name": "Spearman Correlation",
                    "statistic": round(corr, decimals),
                    "pvalue": round(pval, decimals),
                    "heteroskedastic": pval < 0.05 and abs(corr) > 0.1,
                    "interpretation": (
                        f"Spearman: rho={round(corr, decimals)}, "
                        f"$\\mathit{{p}}$={round(pval, decimals)} "
                        f"({het_status})"
                    ),
                }
            except Exception as e:
                results["spearman"] = {"error": str(e)}

    return results


def has_feature_importances(model):
    """Check if the model has a feature_importances_ attribute."""
    if model is None:
        return False
    if hasattr(model, "feature_importances_"):
        return True
    return isinstance(model, Pipeline) and hasattr(model[-1], "feature_importances_")


def get_feature_importances(model, feature_names, decimal_places=3):
    """Extract feature importances from model or pipeline."""
    from sklearn.pipeline import Pipeline

    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif isinstance(model, Pipeline) and hasattr(model[-1], "feature_importances_"):
        imps = model[-1].feature_importances_
    else:
        return {}
    return pd.Series(imps, index=feature_names).round(decimal_places).to_dict()


def get_coef_and_intercept(model):
    """
    Return (coef_, intercept_) from model or final pipeline step if
    present; else (None, None).
    """
    from sklearn.pipeline import Pipeline

    if model is None:
        return None, None
    if hasattr(model, "coef_"):
        return model.coef_, getattr(model, "intercept_", None)
    if isinstance(model, Pipeline) and hasattr(model[-1], "coef_"):
        return model[-1].coef_, getattr(model[-1], "intercept_", None)
    return None, None