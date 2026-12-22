import numpy as np


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def improvement_pct(baseline: float, new: float) -> float:
    """Relative error reduction in percent: (baseline - new) / baseline * 100."""
    return 100.0 * (baseline - new) / baseline
