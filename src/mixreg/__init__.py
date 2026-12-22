"""mixreg: mixed linear regression with an auxiliary SVM gate (ALT-opt / EM-opt)."""

from .knee import find_knee
from .metrics import improvement_pct, mae
from .model import MixedRegression

__all__ = ["MixedRegression", "find_knee", "mae", "improvement_pct"]
