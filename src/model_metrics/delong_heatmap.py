import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests

from .delong_test import delong_roc_test
from .metrics_utils import _binary_model_inputs
from .plot_utils import save_plot_images, apply_plot_title

################################################################################
############################ Pairwise DeLong Heatmap ###########################
################################################################################

_HEATMAP_VALUES = ("p_value", "auc_diff")
_P_ADJUST = (None, "holm", "bonferroni", "fdr_bh")


def _fmt_p(p, d):
    return f"<{10 ** -d:.{d}f}" if p < 10**-d else f"{p:.{d}f}"


def show_delong_heatmap(
    model=None,
    X=None,
    y_prob=None,
    y=None,
    model_title=None,
    value="p_value",
    p_adjust=None,
    annotate=True,
    decimal_places=3,
    cmap=None,
    figsize=None,
    title=None,
    label_fontsize=12,
    tick_fontsize=10,
    text_wrap=None,
    ax=None,
    save_plot=False,
    image_path_png=None,
    image_path_svg=None,
    image_filename=None,
    return_df=False,
):
    """
    Heatmap of pairwise DeLong tests between the ROC AUCs of several models.

    Every pair of models is compared with ``delong_roc_test`` on the same
    patients. The diagonal shows each model's AUC. Off-diagonal cells show
    either the p-value of the comparison or the AUC difference (row model
    minus column model).

    Parameters
    ----------
    model : list of estimators, optional
        Two or more trained binary classifiers. Ignored if `y_prob` is given.
    X : array-like, optional
        Feature matrix used with `model`.
    y_prob : list of array-like, optional
        Predicted probabilities of the positive class, one array per model.
    y : array-like
        True binary labels (0/1), shared by all models.
    model_title : list of str, optional
        Model names. Defaults to "Model 1", "Model 2", and so on.
    value : {"p_value", "auc_diff"}, default="p_value"
        What the off-diagonal cells show. "auc_diff" is row AUC minus column
        AUC, so the matrix is antisymmetric.
    p_adjust : {None, "holm", "bonferroni", "fdr_bh"}, default=None
        Multiple-comparison adjustment applied across the pairwise p-values
        (each pair counted once).
    annotate : bool, default=True
        Write the values in the cells.
    decimal_places : int, default=3
        Rounding for annotations and the returned table. p-values below
        ``10**-decimal_places`` are shown as "<0.001" (for 3 places).
    cmap : str, optional
        Matplotlib colormap. Defaults to "Blues_r" for p-values (smaller is
        darker) and "RdBu" centered on 0 for AUC differences.
    figsize : tuple, optional
        Figure size; defaults to a size that fits the number of models.
    title : str, optional
        Plot title. Pass "" to suppress it.
    label_fontsize, tick_fontsize : int
        Font sizes for the title and for ticks/annotations.
    text_wrap : int, optional
        Wrap the title after this many characters.
    ax : matplotlib.axes.Axes, optional
        Draw into these axes (for example inside ``combine_plots``). The plot
        is then not shown or saved.
    save_plot : bool, default=False
        Save the figure (only when the function creates it).
    image_path_png, image_path_svg : str, optional
        Directories for saved images.
    image_filename : str, optional
        File name for saved images. Defaults to "delong_heatmap".
    return_df : bool, default=False
        If True, also return one row per model pair with both AUCs, their
        difference, its CI, z, the p-value, and the adjusted p-value when
        `p_adjust` is set.

    Returns
    -------
    pandas.DataFrame or None
        Pairwise results when `return_df=True`.

    Raises
    ------
    ValueError
        If fewer than two models are given, `value` or `p_adjust` is unknown,
        inputs are missing, labels are not binary 0/1, or models are scored
        on different outcomes.
    """
    if value not in _HEATMAP_VALUES:
        raise ValueError(f"`value` must be one of {_HEATMAP_VALUES}, got {value!r}.")
    if p_adjust not in _P_ADJUST:
        raise ValueError(
            f"`p_adjust` must be one of {tuple(_P_ADJUST)}, got {p_adjust!r}."
        )

    inputs = _binary_model_inputs(model, X, y_prob, y, model_title)
    if len(inputs) < 2:
        raise ValueError("A DeLong heatmap needs at least two models.")
    y_ref = inputs[0][1]
    for name, y_true, _ in inputs[1:]:
        if len(y_true) != len(y_ref) or not np.array_equal(y_true, y_ref):
            raise ValueError(
                "DeLong tests compare models on the same patients; "
                f"'{name}' was scored on a different outcome vector."
            )
    names = [name for name, _, _ in inputs]
    k = len(names)

    # pairwise tests (upper triangle)
    rows = []
    aucs = np.zeros(k)
    for i in range(k):
        for j in range(i + 1, k):
            res = delong_roc_test(
                y_ref, inputs[i][2], inputs[j][2], verbose=False, return_dict=True
            )
            aucs[i], aucs[j] = res["auc1"], res["auc2"]
            rows.append(
                {
                    "Model A": names[i],
                    "Model B": names[j],
                    "AUC A": res["auc1"],
                    "AUC B": res["auc2"],
                    "AUC Diff (A - B)": res["auc_diff"],
                    "CI Lower": res["ci_lower"],
                    "CI Upper": res["ci_upper"],
                    "z": res["z"],
                    "p-value": res["p_value"],
                    "_i": i,
                    "_j": j,
                }
            )
    pairs = pd.DataFrame(rows)
    p_col = "p-value"
    if p_adjust is not None:
        pairs["Adjusted p-value"] = multipletests(pairs["p-value"], method=p_adjust)[1]
        p_col = "Adjusted p-value"

    # matrices
    mat = np.full((k, k), np.nan)
    for _, r in pairs.iterrows():
        i, j = int(r["_i"]), int(r["_j"])
        if value == "p_value":
            mat[i, j] = mat[j, i] = r[p_col]
        else:
            mat[i, j] = r["AUC Diff (A - B)"]
            mat[j, i] = -r["AUC Diff (A - B)"]

    # Figure setup
    if ax is None:
        size = figsize or (1.6 + 1.2 * k, 1.2 + 1.0 * k)
        fig, ax = plt.subplots(figsize=size)
        created_fig = True
    else:
        fig = ax.figure
        created_fig = False

    if value == "p_value":
        im = ax.imshow(mat, cmap=cmap or "Blues_r", vmin=0, vmax=1)
        cbar_label = "Adjusted p-value" if p_adjust else "p-value"
    else:
        lim = max(float(np.nanmax(np.abs(mat))), 1e-6)
        im = ax.imshow(mat, cmap=cmap or "RdBu", vmin=-lim, vmax=lim)
        cbar_label = "AUC difference (row - column)"
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=tick_fontsize)
    cbar.ax.tick_params(labelsize=tick_fontsize)

    # diagonal: each model's AUC on a neutral background
    for i in range(k):
        ax.add_patch(
            plt.Rectangle((i - 0.5, i - 0.5), 1, 1, color="whitesmoke", zorder=2)
        )

    if annotate:
        d = decimal_places
        for i in range(k):
            for j in range(k):
                if i == j:
                    text, color = f"AUC\n{aucs[i]:.{d}f}", "black"
                else:
                    v = mat[i, j]
                    text = (
                        _fmt_p(v, d)
                        if value == "p_value"
                        else f"{round(v, d) + 0.0:+.{d}f}"  # no "-0.000"
                    )
                    normed = im.norm(v)
                    shade = im.cmap(normed)
                    lum = 0.299 * shade[0] + 0.587 * shade[1] + 0.114 * shade[2]
                    color = "white" if lum < 0.5 else "black"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=tick_fontsize,
                    color=color,
                    zorder=3,
                )

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=tick_fontsize)
    ax.set_yticklabels(names, fontsize=tick_fontsize)
    default_title = "Pairwise DeLong Tests: " + (
        "p-values" if value == "p_value" else "AUC Differences"
    )
    if p_adjust is not None and value == "p_value":
        default_title += f" ({p_adjust} adjusted)"
    apply_plot_title(
        title,
        default_title=default_title,
        text_wrap=text_wrap,
        fontsize=label_fontsize,
        ax=ax,
    )

    if created_fig:
        fig.tight_layout()
        save_plot_images(
            "delong_heatmap",
            save_plot,
            image_path_png,
            image_path_svg,
            image_filename=image_filename,
        )
        plt.show()

    if return_df:
        out = pairs.drop(columns=["_i", "_j"]).reset_index(drop=True)
        num = out.select_dtypes("number").columns
        out[num] = out[num].round(decimal_places)
        return out
