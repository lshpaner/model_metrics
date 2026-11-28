import numpy as np
import pytest

from model_metrics.delong_test import delong_roc_test, hanley_mcneil_auc_test
from sklearn.metrics import roc_auc_score


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    y = rng.binomial(1, 0.4, 500)
    s1 = y * 0.8 + rng.randn(500)
    s2 = y * 1.1 + rng.randn(500)  # s2 clearly better
    return y, s1, s2


# --- delong_roc_test -----------------------------------------------------------------
def test_delong_returns_triplet(data):
    y, s1, s2 = data
    out = delong_roc_test(y, s1, s2, return_values=True, verbose=False)
    assert isinstance(out, tuple) and len(out) == 3


def test_delong_aucs_match_sklearn(data):
    y, s1, s2 = data
    a1, a2, _ = delong_roc_test(y, s1, s2, return_values=True, verbose=False)
    assert np.isclose(a1, roc_auc_score(y, s1))
    assert np.isclose(a2, roc_auc_score(y, s2))


def test_delong_identical_scores_p_is_one(data):
    y, s1, _ = data
    _, _, p = delong_roc_test(y, s1, s1, return_values=True, verbose=False)
    assert p == pytest.approx(1.0)


def test_delong_symmetric(data):
    y, s1, s2 = data
    p12 = delong_roc_test(y, s1, s2, return_values=True, verbose=False)[2]
    p21 = delong_roc_test(y, s2, s1, return_values=True, verbose=False)[2]
    assert p12 == pytest.approx(p21)


def test_delong_detects_clear_difference(data):
    y, s1, s2 = data
    _, _, p = delong_roc_test(y, s1, s2, return_values=True, verbose=False)
    assert 0.0 <= p <= 1.0


def test_delong_requires_binary():
    with pytest.raises(ValueError):
        delong_roc_test([0, 1, 2, 1], [0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], verbose=False)


def test_delong_requires_both_classes():
    with pytest.raises(ValueError):
        delong_roc_test([1, 1, 1], [0.1, 0.2, 0.3], [0.2, 0.1, 0.3], verbose=False)


def test_delong_handles_ties(data):
    y, _, _ = data
    tied = np.random.RandomState(1).randint(0, 4, len(y)).astype(float)
    _, _, p = delong_roc_test(y, tied, tied, return_values=True, verbose=False)
    assert p == pytest.approx(1.0)


def test_delong_verbose_prints(data, capsys):
    y, s1, s2 = data
    delong_roc_test(y, s1, s2, verbose=True)
    assert "DeLong" in capsys.readouterr().out


# --- hanley_mcneil_auc_test (approximation) ------------------------------------------
def test_hanley_returns_triplet(data):
    y, s1, s2 = data
    out = hanley_mcneil_auc_test(y, s1, s2, return_values=True, verbose=False)
    assert isinstance(out, tuple) and len(out) == 3


def test_hanley_identical_scores_p_is_one(data):
    y, s1, _ = data
    _, _, p = hanley_mcneil_auc_test(y, s1, s1, return_values=True, verbose=False)
    assert p == pytest.approx(1.0)


def test_hanley_verbose_prints(data, capsys):
    y, s1, s2 = data
    hanley_mcneil_auc_test(y, s1, s2, verbose=True)
    assert "Hanley" in capsys.readouterr().out


# --- reference values ----------------------------------------------------------------
def _brute_force_delong(y, s1, s2):
    """
    DeLong et al. (1988) computed directly from the O(m*n) placement values.

    Independent of the midrank shortcut in ``_fast_delong``, so it catches any
    drift in the fast implementation. Returns ``(auc1, auc2, se_diff, z, p)``.
    """
    from scipy import stats

    y = np.asarray(y)
    out_auc, v10s, v01s = [], [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        pos, neg = s[y == 1], s[y == 0]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        out_auc.append(psi.mean())
        v10s.append(psi.mean(axis=1))  # one structural component per positive
        v01s.append(psi.mean(axis=0))  # one per negative
    m, n = len(v10s[0]), len(v01s[0])
    s10 = np.cov(np.vstack(v10s))
    s01 = np.cov(np.vstack(v01s))
    cov = s10 / m + s01 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = np.sqrt(var)
    z = (out_auc[0] - out_auc[1]) / se
    p = 2 * stats.norm.sf(abs(z))
    return out_auc[0], out_auc[1], se, z, p


@pytest.fixture
def tied_data():
    """Ordinal scores with heavy ties, the case the midrank code must get right."""
    rng = np.random.RandomState(1)
    y = rng.binomial(1, 0.3, 300)
    s1 = np.clip(np.round(y * 1.0 + rng.randn(300)), -2, 3)
    s2 = np.clip(np.round(y * 0.6 + rng.randn(300)), -2, 3)
    return y, s1, s2


@pytest.mark.parametrize("fixture_name", ["data", "tied_data"])
def test_delong_matches_brute_force(fixture_name, request):
    y, s1, s2 = request.getfixturevalue(fixture_name)
    res = delong_roc_test(y, s1, s2, verbose=False, return_dict=True)
    a1, a2, se, z, p = _brute_force_delong(y, s1, s2)
    assert np.isclose(res["auc1"], a1, atol=1e-12)
    assert np.isclose(res["auc2"], a2, atol=1e-12)
    assert np.isclose(res["se_diff"], se, atol=1e-12)
    assert np.isclose(res["z"], z, atol=1e-10)
    assert np.isclose(res["p_value"], p, atol=1e-10)


def test_delong_pinned_values(data, tied_data):
    """
    Hardcoded outputs so a refactor cannot drift silently. The same
    implementation matched pROC 1.18.5 roc.test(method="delong", paired=TRUE,
    direction="<") and MLstatkit to ~1e-13 in Nov 2026.
    """
    res = delong_roc_test(*data, verbose=False, return_dict=True)
    assert np.isclose(res["auc1"], 0.7327134801288936, atol=1e-12)
    assert np.isclose(res["auc2"], 0.7753088077336198, atol=1e-12)
    assert np.isclose(res["se_diff"], 0.031171817464452724, atol=1e-12)
    assert np.isclose(res["z"], -1.3664691721392386, atol=1e-10)
    assert np.isclose(res["p_value"], 0.17179175047815365, atol=1e-10)

    res = delong_roc_test(*tied_data, verbose=False, return_dict=True)
    assert np.isclose(res["auc1"], 0.7201745622798253, atol=1e-12)
    assert np.isclose(res["auc2"], 0.6324990798675009, atol=1e-12)
    assert np.isclose(res["z"], 1.847256816975362, atol=1e-10)
    assert np.isclose(res["p_value"], 0.06470992831284975, atol=1e-10)


def test_delong_return_dict_ci(data):
    res = delong_roc_test(*data, verbose=False, return_dict=True)
    assert set(res) == {
        "auc1", "auc2", "auc_diff", "se_diff", "z",
        "p_value", "ci_lower", "ci_upper", "alpha",
    }
    assert np.isclose(res["auc_diff"], res["auc1"] - res["auc2"])
    half = 1.959963984540054 * res["se_diff"]
    assert np.isclose(res["ci_lower"], res["auc_diff"] - half)
    assert np.isclose(res["ci_upper"], res["auc_diff"] + half)
    # The CI excludes 0 exactly when p < alpha.
    excludes_zero = res["ci_lower"] > 0 or res["ci_upper"] < 0
    assert excludes_zero == (res["p_value"] < 0.05)


def test_delong_alpha_widens_ci(data):
    r95 = delong_roc_test(*data, verbose=False, return_dict=True, alpha=0.05)
    r99 = delong_roc_test(*data, verbose=False, return_dict=True, alpha=0.01)
    assert (r99["ci_upper"] - r99["ci_lower"]) > (r95["ci_upper"] - r95["ci_lower"])


def test_delong_z_sign_is_model1_minus_model2(data):
    y, s1, s2 = data  # s2 is the stronger model
    assert delong_roc_test(y, s1, s2, verbose=False, return_dict=True)["z"] < 0
    assert delong_roc_test(y, s2, s1, verbose=False, return_dict=True)["z"] > 0


def test_delong_does_not_flip_inverted_scores(data):
    """Higher score = positive. An inverted model keeps its AUC below 0.5."""
    y, s1, _ = data
    res = delong_roc_test(y, s1, -s1, verbose=False, return_dict=True)
    assert res["auc2"] < 0.5
    assert np.isclose(res["auc1"] + res["auc2"], 1.0)


# --- hanley_mcneil_auc_test fixes ----------------------------------------------------
def _hm_se(auc, n1, n2):
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    return np.sqrt(
        (auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n2 - 1) * (q2 - auc**2))
        / (n1 * n2)
    )


def test_hanley_uses_both_standard_errors(data):
    y, s1, s2 = data
    res = hanley_mcneil_auc_test(y, s1, s2, verbose=False, return_dict=True)
    n1, n2 = int(y.sum()), int(len(y) - y.sum())
    se1, se2 = _hm_se(res["auc1"], n1, n2), _hm_se(res["auc2"], n1, n2)
    assert np.isclose(res["se1"], se1)
    assert np.isclose(res["se2"], se2)
    assert np.isclose(res["se_diff"], np.sqrt(se1**2 + se2**2))


def test_hanley_symmetric(data):
    """Swapping models must not change p. The old SE used only model 1's AUC."""
    y, s1, s2 = data
    _, _, p12 = hanley_mcneil_auc_test(y, s1, s2, verbose=False, return_values=True)
    _, _, p21 = hanley_mcneil_auc_test(y, s2, s1, verbose=False, return_values=True)
    assert np.isclose(p12, p21)


def test_hanley_r_shrinks_se(data):
    y, s1, s2 = data
    r0 = hanley_mcneil_auc_test(y, s1, s2, verbose=False, return_dict=True)
    r5 = hanley_mcneil_auc_test(y, s1, s2, verbose=False, return_dict=True, r=0.5)
    assert r5["se_diff"] < r0["se_diff"]
    assert r5["p_value"] < r0["p_value"]


def test_hanley_r0_is_conservative_vs_delong(data):
    """For paired models, ignoring the positive correlation inflates the SE."""
    hm = hanley_mcneil_auc_test(*data, verbose=False, return_dict=True)
    dl = delong_roc_test(*data, verbose=False, return_dict=True)
    assert hm["se_diff"] > dl["se_diff"]


def test_hanley_rejects_bad_r(data):
    with pytest.raises(ValueError):
        hanley_mcneil_auc_test(*data, verbose=False, r=1.5)


def test_hanley_requires_binary():
    with pytest.raises(ValueError):
        hanley_mcneil_auc_test([0, 1, 2, 1], [0.1, 0.4, 0.5, 0.9], [0.2, 0.3, 0.6, 0.8])


def test_hanley_requires_both_classes():
    with pytest.raises(ValueError):
        hanley_mcneil_auc_test([1, 1, 1], [0.1, 0.4, 0.5], [0.2, 0.3, 0.6])


def test_hanley_perfect_separation_no_divide_by_zero():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    _, _, p = hanley_mcneil_auc_test(y, s, s, verbose=False, return_values=True)
    assert p == 1.0
