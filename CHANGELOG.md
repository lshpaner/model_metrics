# Changelog

## 0.0.7a3

### Behavior changes

- **`hanley_mcneil_auc_test` now returns different p-values.** The previous
  standard error was built from the first model's AUC only, so the test
  compared model 1 against model 2 as if model 2's AUC were a fixed number,
  and swapping the two models changed the result. Each AUC now gets its own
  Hanley & McNeil (1982) standard error, combined as in Hanley & McNeil (1983):
  `SE(diff) = sqrt(SE1^2 + SE2^2 - 2 * r * SE1 * SE2)`. Results from earlier
  versions should be rerun.
- `hanley_mcneil_auc_test` no longer labels itself an approximation of
  DeLong's test. With the default `r=0` it treats the AUCs as independent,
  which is conservative for models scored on the same samples. Use
  `delong_roc_test` for paired comparisons.
- `show_residual_diagnostics(gridlines=False)` now hides gridlines. Passing
  `alpha` to `ax.grid()` made matplotlib draw the grid regardless of
  `visible=False`.
- `align_features` now raises `ValueError` immediately for an invalid
  `on_unmapped` or `on_all_nan` value. Previously a typo only raised when there
  was a gap to report, so it passed silently on clean data.

### Added

- `delong_roc_test(..., return_dict=True)` returns `auc1`, `auc2`, `auc_diff`,
  `se_diff`, `z`, `p_value`, `ci_lower`, `ci_upper` and `alpha`. New `alpha`
  argument sets the CI level. The printed summary now includes the CI and z.
- `hanley_mcneil_auc_test` gains `r` (correlation between the two AUCs, e.g.
  from Hanley & McNeil 1983, Table 1), `alpha`, and `return_dict=True` (adds
  `se1`, `se2` and `r` to the DeLong keys). Inputs are now checked for binary
  labels with both classes present. Identical perfect AUCs return p = 1
  instead of NaN.
- `plot_utils.apply_gridlines(ax, gridlines=True, **grid_kwgs)`, used by every
  `gridlines` flag in `model_evaluator`.

### Documentation

- `delong_roc_test` docstring states the score direction (higher score means
  the positive class; models with AUC below 0.5 are never flipped) and how to
  match pROC (`roc(..., levels=c(0, 1), direction="<")`). DeLong (1988) and
  Sun & Xu (2014) cited.

### Tests

- DeLong checked against a brute-force O(m·n) implementation of DeLong et al.
  (1988) on continuous and heavily tied ordinal scores, plus pinned reference
  values.
- New test suites for `align_features` and `apply_gridlines`.
- `test_show_residual_diagnostics_no_gridlines` now asserts that no gridlines
  are visible.

### Tooling

- Makefile uses `PYTHON_INTERPRETER = python`.

### Compatibility

- `delong_roc_test(..., return_values=True)` and
  `hanley_mcneil_auc_test(..., return_values=True)` still return
  `(auc1, auc2, p_value)`.
