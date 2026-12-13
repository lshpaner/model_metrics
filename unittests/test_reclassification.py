"""Tests for reclassification_table (NRI / IDI)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from model_metrics import reclassification_table
from model_metrics.reclassification import _risk_category_labels


@pytest.fixture(scope="module")
def marker():
    rng = np.random.default_rng(1)
    n = 3000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    lp = -2.2 + 0.9 * x1 + 0.7 * x2
    y = rng.binomial(1, 1 / (1 + np.exp(-lp)))
    p_ref = 1 / (1 + np.exp(-(-2.1 + 0.9 * x1)))
    p_new = 1 / (1 + np.exp(-lp))
    return y, p_ref, p_new


CUTS = [0.05, 0.10, 0.20]


def _brute_force(y, p_ref, p_new, cuts):
    """Direct loop implementation of Pencina (2008) categorical NRI and IDI."""

    def cat(p):
        return sum(p >= c for c in cuts)

    up_e = down_e = up_ne = down_ne = 0
    for yi, a, b in zip(y, p_ref, p_new):
        ca, cb = cat(a), cat(b)
        if yi == 1:
            up_e += cb > ca
            down_e += cb < ca
        else:
            up_ne += cb > ca
            down_ne += cb < ca
    n_e, n_ne = int(y.sum()), int(len(y) - y.sum())
    nri = (up_e - down_e) / n_e + (down_ne - up_ne) / n_ne
    se = np.sqrt((up_e + down_e) / n_e**2 + (up_ne + down_ne) / n_ne**2)
    d = p_new - p_ref
    idi = d[y == 1].mean() - d[y == 0].mean()
    return nri, se, idi


def test_matches_brute_force(marker):
    y, p_ref, p_new = marker
    out = reclassification_table(
        y_prob=[p_ref, p_new], y=y, risk_cutoffs=CUTS, return_df=True, decimal_places=8
    )
    s = out["summary"].set_index("Metric")
    nri, se, idi = _brute_force(y, p_ref, p_new, CUTS)
    assert s.loc["NRI (categorical)", "Estimate"] == pytest.approx(nri, abs=1e-8)
    assert s.loc["NRI (categorical)", "z"] == pytest.approx(nri / se, abs=1e-6)
    assert s.loc["IDI", "Estimate"] == pytest.approx(idi, abs=1e-8)
    assert s.loc["NRI (categorical)", "Estimate"] == pytest.approx(
        s.loc["NRI (events)", "Estimate"] + s.loc["NRI (non-events)", "Estimate"],
        abs=1e-7,
    )


def test_tables_and_totals(marker):
    y, p_ref, p_new = marker
    out = reclassification_table(
        y_prob=[p_ref, p_new],
        y=y,
        model_title=["Base", "Full"],
        risk_cutoffs=CUTS,
        return_df=True,
    )
    ev, ne = out["events"], out["non_events"]
    assert ev.loc["Total", "Total"] == y.sum()
    assert ne.loc["Total", "Total"] == len(y) - y.sum()
    assert list(ev.columns) == ["<5%", "5% to <10%", "10% to <20%", ">=20%", "Total"]
    assert ev.index.name == "Base" and ev.columns.name == "Full"


def test_identical_models_give_zero(marker):
    y, p_ref, _ = marker
    s = reclassification_table(
        y_prob=[p_ref, p_ref], y=y, risk_cutoffs=CUTS, return_df=True
    )["summary"].set_index("Metric")
    assert s.loc["NRI (categorical)", "Estimate"] == 0
    assert s.loc["IDI", "Estimate"] == 0


def test_better_model_improves(marker):
    y, p_ref, p_new = marker
    s = reclassification_table(
        y_prob=[p_ref, p_new], y=y, risk_cutoffs=CUTS, return_df=True
    )["summary"].set_index("Metric")
    for metric in ("NRI (categorical)", "Continuous NRI", "IDI"):
        assert s.loc[metric, "Estimate"] > 0
        assert s.loc[metric, "p-value"] < 0.05


def test_cutoff_boundary_goes_up():
    y = np.array([1, 0, 1, 0])
    p_ref = np.array([0.04, 0.04, 0.3, 0.3])
    p_new = np.array([0.10, 0.10, 0.3, 0.3])  # exactly on the 10% cutoff
    out = reclassification_table(
        y_prob=[p_ref, p_new], y=y, risk_cutoffs=CUTS, return_df=True
    )
    assert out["events"].loc["<5%", "10% to <20%"] == 1


def test_labels():
    assert _risk_category_labels([0.05, 0.2]) == ["<5%", "5% to <20%", ">=20%"]


def test_prints(marker, capsys):
    y, p_ref, p_new = marker
    reclassification_table(y_prob=[p_ref, p_new], y=y, risk_cutoffs=CUTS)
    out = capsys.readouterr().out
    assert "Events (n = " in out and "Summary:" in out


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"risk_cutoffs": None}, "required"),
        ({"risk_cutoffs": [0.2, 0.1]}, "increasing"),
        ({"risk_cutoffs": [0.1, 1.2]}, "between 0 and 1"),
        ({"ci_level": 0}, "ci_level"),
    ],
)
def test_validation(marker, kwargs, match):
    y, p_ref, p_new = marker
    args = {"y_prob": [p_ref, p_new], "y": y, "risk_cutoffs": CUTS, **kwargs}
    with pytest.raises(ValueError, match=match):
        reclassification_table(**args)


def test_requires_two_models(marker):
    y, p_ref, _ = marker
    with pytest.raises(ValueError, match="exactly two"):
        reclassification_table(y_prob=p_ref, y=y, risk_cutoffs=CUTS)
