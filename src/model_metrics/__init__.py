from .model_calculator import *
from .model_evaluator import *
from .model_registry import *
from .metrics_utils import *
from .feature_selection_utils import *
from .plot_utils import *
from .partial_dependence import *
from .delong_test import *
from .align_features import *
from .funnel_plot import *
from .calibration_stats import *
from .decision_curve import *
from .reclassification import *
from .subgroup_forest import *
from .delong_heatmap import *
from .class_separation import *
from .logo import *

# Detailed Documentation


detailed_doc = """
Welcome to Model Metrics! Model Metrics is a versatile Python 
library designed to streamline the evaluation and interpretation of machine 
learning models. It provides a robust framework for generating predictions, 
computing model metrics, analyzing feature importance, and visualizing results. 
Whether you're working with SHAP values, model coefficients, confusion matrices, 
ROC curves, precision-recall plots, and other key performance indicators.

PyPI: https://pypi.org/project/model-metrics/
Documentation: https://lshpaner.github.io/model_metrics_docs/


Version: 0.0.7a5

"""

# help(model_metrics) shows the logo and documentation through the standard
# pydoc machinery, so nothing global is changed on import
__doc__ = model_metrics_logo + detailed_doc


__version__ = "0.0.7a5"
__author__ = "Leonid Shpaner, Arthur Funnell"
__email__ = "lshpaner@ucla.edu, alafunnell@gmail.com"
