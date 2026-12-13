"""Tests for import-time behavior and the optional plotly / matplotlib-venn
extras.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import model_metrics
from model_metrics import plot_3d_pdp, plot_overlap_venns


@pytest.fixture
def block_module(monkeypatch):
    """Make `import <name>` raise ImportError, as if the package were absent."""

    def _block(*names):
        for name in names:
            for mod in list(sys.modules):
                if mod == name or mod.startswith(name + "."):
                    monkeypatch.delitem(sys.modules, mod, raising=False)
            monkeypatch.setitem(sys.modules, name, None)

    return _block


@pytest.fixture(scope="module")
def pdp_bundle():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = (X["a"] + X["b"] > 0).astype(int)
    return LogisticRegression().fit(X, y), X


################################################################################
############################## Import side effects #############################
################################################################################


def test_import_does_not_replace_builtin_help():
    """Importing model_metrics must leave the global help() untouched."""
    code = (
        "import builtins; before = builtins.help; "
        "import model_metrics; "
        "assert builtins.help is before, 'builtins.help was replaced'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_does_not_import_model_tuner(tmp_path):
    """A stand-in model_tuner that patches builtins.help on import must not
    run when model_metrics is imported; it is still chosen as the loader."""
    fake = tmp_path / "model_tuner"
    fake.mkdir()
    (fake / "__init__.py").write_text(
        "import builtins\n"
        "builtins.help = lambda *a, **k: None\n"
        "def loadObjects(path):\n"
        "    return 'loaded by model_tuner'\n"
    )
    code = (
        "import builtins, sys; before = builtins.help; "
        "import model_metrics; "
        "from model_metrics import model_registry as mr; "
        "assert 'model_tuner' not in sys.modules, 'model_tuner was imported'; "
        "assert builtins.help is before, 'builtins.help was replaced'; "
        "assert mr.backend() == 'model_tuner', mr.backend(); "
        "assert mr._default_loader('x') == 'loaded by model_tuner'"
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_module_doc_carries_logo_and_docs():
    assert model_metrics.model_metrics_logo in model_metrics.__doc__
    assert "Documentation: https://lshpaner.github.io" in model_metrics.__doc__
    assert f"Version: {model_metrics.__version__}" in model_metrics.__doc__


@pytest.mark.parametrize("missing", ["plotly", "matplotlib_venn", "shap", "dcurves"])
def test_package_imports_without_optional_extra(missing):
    """The core package must import when an optional extra is absent."""
    code = (
        f"import sys; sys.modules[{missing!r}] = None; "
        "import model_metrics; "
        "from model_metrics import show_calibration_curve, plot_3d_pdp, "
        "plot_overlap_venns"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


################################################################################
################################ plotly (3D PDP) ###############################
################################################################################


def test_3d_pdp_interactive_without_plotly_raises(block_module, pdp_bundle, tmp_path):
    model, X = pdp_bundle
    block_module("plotly")
    with pytest.raises(ImportError, match=r"model_metrics\[plotly\]"):
        plot_3d_pdp(
            model,
            X,
            ["a", "b"],
            x_label="a",
            y_label="b",
            z_label="pd",
            title="t",
            plot_type="interactive",
            html_file_path=str(tmp_path),
            html_file_name="pdp.html",
        )


def test_3d_pdp_static_works_without_plotly(block_module, pdp_bundle, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    model, X = pdp_bundle
    block_module("plotly")
    plot_3d_pdp(
        model,
        X,
        ["a", "b"],
        x_label="a",
        y_label="b",
        z_label="pd",
        title="t",
        plot_type="static",
        grid_resolution=5,
    )
    plt.close("all")


################################################################################
########################### matplotlib-venn (Venns) ############################
################################################################################


def test_overlap_venns_without_matplotlib_venn_raises(block_module):
    block_module("matplotlib_venn")
    y = np.array([0, 1, 1, 0])
    with pytest.raises(ImportError, match=r"model_metrics\[venn\]"):
        plot_overlap_venns(y, y_pred_a=y, y_pred_b=1 - y)
