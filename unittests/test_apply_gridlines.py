import matplotlib.pyplot as plt
import pytest

from model_metrics.plot_utils import apply_gridlines


def _visible(ax):
    lines = ax.get_xgridlines() + ax.get_ygridlines()
    return [line for line in lines if line.get_visible()]


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    yield ax
    plt.close(fig)


def test_gridlines_on(ax):
    apply_gridlines(ax, gridlines=True)
    assert _visible(ax)


def test_gridlines_off(ax):
    apply_gridlines(ax, gridlines=False)
    assert not _visible(ax)


def test_gridlines_off_ignores_style_kwargs(ax):
    """The bug this helper exists for: ax.grid(visible=False, alpha=0.3) draws a grid."""
    apply_gridlines(ax, gridlines=False, alpha=0.3, linestyle="--")
    assert not _visible(ax)


def test_gridlines_on_applies_style_kwargs(ax):
    apply_gridlines(ax, gridlines=True, alpha=0.3, linestyle="--")
    lines = _visible(ax)
    assert lines
    assert all(line.get_alpha() == 0.3 for line in lines)
    assert all(line.get_linestyle() == "--" for line in lines)


def test_gridlines_off_after_on(ax):
    apply_gridlines(ax, gridlines=True, alpha=0.3)
    apply_gridlines(ax, gridlines=False)
    assert not _visible(ax)


def test_gridlines_default_is_on(ax):
    apply_gridlines(ax)
    assert _visible(ax)
