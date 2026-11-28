import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model_metrics.align_features import (
    FeatureContractError,
    _raw_cols_from_column_transformer,
    align_features,
    get_expected_features,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def train():
    rng = np.random.RandomState(0)
    n = 80
    X = pd.DataFrame(
        {
            "age": rng.normal(60, 10, n),
            "egfr": rng.normal(45, 15, n),
            "sex": rng.choice(["M", "F"], n),
        }
    )
    y = rng.binomial(1, 0.4, n)
    return X, y


@pytest.fixture
def fitted_lr(train):
    X, y = train
    X = X[["age", "egfr"]]
    return LogisticRegression().fit(X, y)


@pytest.fixture
def fitted_ct(train):
    X, _ = train
    ct = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "egfr"]),
            ("cat", OneHotEncoder(), ["sex"]),
        ]
    )
    return ct.fit(X)


@pytest.fixture
def external():
    """External cohort in its own naming convention."""
    return pd.DataFrame(
        {
            "AGE_YRS": [55.0, 70.0, 63.0],
            "EGFR_CKDEPI": [40.0, 22.0, 61.0],
            "site": ["a", "b", "c"],
        },
        index=[10, 11, 12],
    )


EXPECTED = ["age", "egfr", "diabetes"]
MAP = {"AGE_YRS": "age", "EGFR_CKDEPI": "egfr"}


def _quiet(**kw):
    """Default args that suppress the gap warnings for tests that don't care."""
    return dict(on_unmapped="ignore", on_all_nan="ignore", **kw)


# --------------------------------------------------------------------------- #
# Stand-ins for estimators that aren't installed in the test env
# --------------------------------------------------------------------------- #
class _FakeXGBBooster:
    feature_names = ["b1", "b2"]


class _FakeXGBSklearn:
    def get_booster(self):
        return _FakeXGBBooster()


class _FakeLGBMBooster:
    def feature_name(self):
        return ["l1", "l2"]


class _FakeLGBMSklearn:
    feature_name_ = ["s1", "s2"]


class _FakeCatBoost:
    feature_names_ = ["c1", "c2"]


class _FakeStatsmodelsResult:
    exog_names = ["const", "x1"]


class _Wrapper:
    def __init__(self, inner, attr="model"):
        setattr(self, attr, inner)


class _NoNames:
    pass


# --------------------------------------------------------------------------- #
# _raw_cols_from_column_transformer
# --------------------------------------------------------------------------- #
def test_raw_cols_preserves_order_and_skips_remainder(train):
    X, _ = train
    ct = ColumnTransformer(
        [("num", StandardScaler(), ["egfr", "age"])], remainder="passthrough"
    ).fit(X)
    assert _raw_cols_from_column_transformer(ct) == ["egfr", "age"]


def test_raw_cols_skips_drop_and_dedupes(train):
    X, _ = train
    ct = ColumnTransformer(
        [
            ("a", StandardScaler(), ["age"]),
            ("b", StandardScaler(), ["age", "egfr"]),
            ("c", "drop", ["sex"]),
        ]
    ).fit(X)
    assert _raw_cols_from_column_transformer(ct) == ["age", "egfr"]


def test_raw_cols_single_string_column():
    class _CT:
        transformers_ = [("one", object(), "age"), ("bad", object(), None)]

    assert _raw_cols_from_column_transformer(_CT()) == ["age"]


# --------------------------------------------------------------------------- #
# get_expected_features
# --------------------------------------------------------------------------- #
def test_expected_bare_sklearn(fitted_lr):
    assert get_expected_features(fitted_lr) == ["age", "egfr"]


def test_expected_column_transformer_returns_raw_names(fitted_ct):
    assert get_expected_features(fitted_ct) == ["age", "egfr", "sex"]


def test_expected_pipeline_uses_feature_names_in(train):
    X, y = train
    pipe = Pipeline(
        [
            ("prep", ColumnTransformer([("num", StandardScaler(), ["age", "egfr"])])),
            ("clf", LogisticRegression()),
        ]
    ).fit(X, y)
    # Pipeline records all three raw input columns, including the unused one.
    assert get_expected_features(pipe) == ["age", "egfr", "sex"]


def test_expected_pipeline_falls_back_to_first_step(fitted_lr):
    class _Pipe:
        steps = [("clf", fitted_lr)]

    assert get_expected_features(_Pipe()) == ["age", "egfr"]


@pytest.mark.parametrize(
    "model, names",
    [
        (_FakeXGBSklearn(), ["b1", "b2"]),
        (_FakeXGBBooster(), ["b1", "b2"]),
        (_FakeLGBMBooster(), ["l1", "l2"]),
        (_FakeLGBMSklearn(), ["s1", "s2"]),
        (_FakeCatBoost(), ["c1", "c2"]),
        (_FakeStatsmodelsResult(), ["const", "x1"]),
    ],
)
def test_expected_other_libraries(model, names):
    assert get_expected_features(model) == names


@pytest.mark.parametrize("attr", ["model", "estimator", "best_estimator_", "test_model"])
def test_expected_descends_into_wrappers(fitted_lr, attr):
    assert get_expected_features(_Wrapper(fitted_lr, attr)) == ["age", "egfr"]


def test_expected_nested_wrappers(fitted_lr):
    assert get_expected_features(_Wrapper(_Wrapper(fitted_lr))) == ["age", "egfr"]


def test_expected_gridsearch(train):
    X, y = train
    gs = GridSearchCV(LogisticRegression(), {"C": [0.1, 1.0]}, cv=2).fit(
        X[["age", "egfr"]], y
    )
    assert get_expected_features(gs) == ["age", "egfr"]


def test_expected_calibrated_classifier(train):
    X, y = train
    cal = CalibratedClassifierCV(LogisticRegression(), cv=2).fit(X[["age", "egfr"]], y)
    assert get_expected_features(cal) == ["age", "egfr"]


def test_expected_list_wrapper_takes_first_estimator(fitted_lr):
    class _Cal:
        def __init__(self, inner):
            self.estimator = inner

    w = _Wrapper([_Cal(fitted_lr)], attr="calibrated_classifiers_")
    assert get_expected_features(w) == ["age", "egfr"]


def test_expected_skips_dead_end_wrapper_attr(fitted_lr):
    """A wrapper attr with no names is skipped and the next one is tried."""
    w = _Wrapper(_NoNames(), attr="estimator")
    w.model = fitted_lr
    assert get_expected_features(w) == ["age", "egfr"]


def test_expected_ignores_string_and_type_attrs():
    w = _Wrapper("not a model", attr="model")
    w.estimator = LogisticRegression  # a class, not a fitted instance
    with pytest.raises(FeatureContractError, match="exposes no feature names"):
        get_expected_features(w)


def test_expected_raises_without_names():
    with pytest.raises(FeatureContractError, match="Pass expected"):
        get_expected_features(_NoNames())


def test_expected_detects_cycles():
    a = _Wrapper(None)
    a.model = a
    with pytest.raises(FeatureContractError):
        get_expected_features(a)


def test_feature_contract_error_is_keyerror():
    assert issubclass(FeatureContractError, KeyError)


# --------------------------------------------------------------------------- #
# align_features: happy path
# --------------------------------------------------------------------------- #
def test_align_from_model(external, fitted_lr):
    out = align_features(external, model=fitted_lr, col_map=MAP)
    assert list(out.columns) == ["age", "egfr"]
    assert out.index.equals(external.index)
    np.testing.assert_array_equal(out["age"], external["AGE_YRS"])
    assert (out.dtypes == float).all()


def test_align_expected_overrides_model(external, fitted_lr):
    out = align_features(
        external, model=fitted_lr, col_map=MAP, expected=["egfr", "age"]
    )
    assert list(out.columns) == ["egfr", "age"]


def test_align_column_order_follows_expected(external):
    out = align_features(
        external, expected=["egfr", "age"], col_map=MAP, **_quiet()
    )
    assert list(out.columns) == ["egfr", "age"]


def test_align_one_source_to_many_destinations(external):
    out = align_features(
        external,
        expected=["age", "age_copy"],
        col_map={"AGE_YRS": ["age", "age_copy"]},
    )
    np.testing.assert_array_equal(out["age"], out["age_copy"])


def test_align_derived_callable_and_array(external):
    out = align_features(
        external,
        expected=["age", "egfr", "age_sq", "flag"],
        col_map=MAP,
        derived={"age_sq": lambda d: d["AGE_YRS"] ** 2, "flag": [1, 0, 1]},
    )
    np.testing.assert_allclose(out["age_sq"], external["AGE_YRS"] ** 2)
    np.testing.assert_array_equal(out["flag"], [1.0, 0.0, 1.0])


def test_align_derived_series_ignores_index(external):
    """A derived Series is taken positionally, not aligned on its own index."""
    s = pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2])
    out = align_features(external, expected=["x"], derived={"x": s})
    np.testing.assert_array_equal(out["x"], [1.0, 2.0, 3.0])


def test_align_copy_passthrough():
    df = pd.DataFrame({"age": [1.0, 2.0], "egfr": [3.0, 4.0], "junk": [0, 0]})
    out = align_features(df, expected=["age", "egfr"], copy_passthrough=True)
    np.testing.assert_array_equal(out["egfr"], [3.0, 4.0])


def test_align_copy_passthrough_does_not_override_col_map():
    df = pd.DataFrame({"age": [1.0, 2.0], "AGE": [9.0, 9.0]})
    with pytest.raises(FeatureContractError, match="more than once"):
        align_features(
            df, expected=["age"], col_map={"AGE": "age"}, copy_passthrough=True
        )


def test_align_dtype_none_keeps_dtypes(external):
    out = align_features(
        external,
        expected=["site"],
        col_map={"site": "site"},
        dtype=None,
    )
    assert out["site"].tolist() == ["a", "b", "c"]


def test_align_does_not_mutate_input(external):
    before = external.copy()
    align_features(external, expected=EXPECTED, col_map=MAP, fill=0, report_fill=False)
    pd.testing.assert_frame_equal(external, before)


# --------------------------------------------------------------------------- #
# align_features: contract violations
# --------------------------------------------------------------------------- #
def test_align_requires_model_or_expected(external):
    with pytest.raises(ValueError, match="model"):
        align_features(external, col_map=MAP)


def test_align_rejects_duplicate_expected(external):
    with pytest.raises(FeatureContractError, match="duplicate"):
        align_features(external, expected=["age", "age"])


def test_align_missing_source(external):
    with pytest.raises(FeatureContractError, match="absent from df"):
        align_features(external, expected=["age"], col_map={"NOPE": "age"})


def test_align_unknown_destination(external):
    with pytest.raises(FeatureContractError, match="never asked for"):
        align_features(external, expected=["age"], col_map={"AGE_YRS": "agee"})


def test_align_unknown_derived_destination(external):
    with pytest.raises(FeatureContractError, match="never asked for"):
        align_features(external, expected=["age"], derived={"bmi": [1, 2, 3]})


def test_align_destination_collision(external):
    with pytest.raises(FeatureContractError, match="more than once"):
        align_features(
            external,
            expected=["age"],
            col_map={"AGE_YRS": "age"},
            derived={"age": [1, 2, 3]},
        )


def test_align_derived_wrong_length(external):
    with pytest.raises(ValueError, match="length"):
        align_features(external, expected=["x"], derived={"x": [1, 2]})


# --------------------------------------------------------------------------- #
# align_features: gap reporting
# --------------------------------------------------------------------------- #
def test_align_unmapped_warns_by_default(external):
    with pytest.warns(UserWarning, match="never mapped.*diabetes"):
        out = align_features(external, expected=EXPECTED, col_map=MAP)
    assert out["diabetes"].isna().all()


def test_align_unmapped_raise(external):
    with pytest.raises(FeatureContractError, match="never mapped"):
        align_features(
            external, expected=EXPECTED, col_map=MAP, on_unmapped="raise"
        )


def test_align_unmapped_ignore(external):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        align_features(
            external, expected=EXPECTED, col_map=MAP, on_unmapped="ignore"
        )


def test_align_all_nan_mapped_column():
    df = pd.DataFrame({"A": [np.nan, np.nan], "B": [1.0, 2.0]})
    with pytest.warns(UserWarning, match="entirely NaN.*'a'"):
        align_features(df, expected=["a", "b"], col_map={"A": "a", "B": "b"})
    with pytest.raises(FeatureContractError, match="entirely NaN"):
        align_features(
            df, expected=["a", "b"], col_map={"A": "a", "B": "b"}, on_all_nan="raise"
        )


def test_align_partially_nan_mapped_column_is_not_reported():
    df = pd.DataFrame({"A": [np.nan, 1.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        align_features(df, expected=["a"], col_map={"A": "a"})


@pytest.mark.parametrize("arg", ["on_unmapped", "on_all_nan"])
def test_align_invalid_mode_raises_even_without_gaps(external, arg):
    """A typo in the mode must fail fast, not only when a gap happens to exist."""
    with pytest.raises(ValueError, match=arg):
        align_features(
            external, expected=["age", "egfr"], col_map=MAP, **{arg: "rasie"}
        )


# --------------------------------------------------------------------------- #
# align_features: fill
# --------------------------------------------------------------------------- #
def test_align_fill_scalar(external):
    with pytest.warns(UserWarning, match="filled rather than left missing: diabetes=0"):
        out = align_features(external, expected=EXPECTED, col_map=MAP, fill=0)
    assert (out["diabetes"] == 0).all()


def test_align_fill_dict_partial(external):
    expected = EXPECTED + ["smoker"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = align_features(
            external, expected=expected, col_map=MAP, fill={"diabetes": 1}
        )
    assert (out["diabetes"] == 1).all()
    assert out["smoker"].isna().all()


def test_align_fill_dict_none_value_leaves_nan(external):
    out = align_features(
        external, expected=EXPECTED, col_map=MAP, fill={"diabetes": None}, **_quiet()
    )
    assert out["diabetes"].isna().all()


def test_align_fill_dict_rejects_mapped_column(external):
    with pytest.raises(FeatureContractError, match="fill targets"):
        align_features(external, expected=EXPECTED, col_map=MAP, fill={"age": 0})


def test_align_fill_dict_rejects_unknown_column(external):
    with pytest.raises(FeatureContractError, match="fill targets"):
        align_features(external, expected=EXPECTED, col_map=MAP, fill={"bmi": 0})


def test_align_fill_callable(external):
    expected = EXPECTED + ["smoker"]
    fill = lambda c: 0 if c == "diabetes" else None  # noqa: E731
    out = align_features(
        external,
        expected=expected,
        col_map=MAP,
        fill=fill,
        report_fill=False,
        **_quiet(),
    )
    assert (out["diabetes"] == 0).all()
    assert out["smoker"].isna().all()


def test_align_fill_never_touches_mapped_missingness():
    df = pd.DataFrame({"A": [np.nan, 1.0]})
    out = align_features(
        df, expected=["a", "b"], col_map={"A": "a"}, fill=0, report_fill=False
    )
    assert np.isnan(out["a"].iloc[0])
    assert (out["b"] == 0).all()


def test_align_filled_column_not_reported_as_unmapped(external):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        align_features(external, expected=EXPECTED, col_map=MAP, fill=0)
    msgs = [str(w.message) for w in rec]
    assert any("filled rather than left missing" in m for m in msgs)
    assert not any("never mapped" in m for m in msgs)


def test_align_report_fill_false_is_silent(external):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        align_features(
            external, expected=EXPECTED, col_map=MAP, fill=0, report_fill=False
        )


def test_align_fill_report_truncates_long_lists():
    df = pd.DataFrame({"A": [1.0]})
    expected = ["a"] + [f"f{i}" for i in range(10)]
    with pytest.warns(UserWarning, match=r"10 unmapped.*\(\+2 more\)"):
        align_features(df, expected=expected, col_map={"A": "a"}, fill=0)
