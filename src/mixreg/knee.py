import numpy as np


def find_knee(x, y) -> int:
    """Index of the knee of a decreasing, convex curve (e.g. validation MAE vs K).

    Kneedle-style: normalise both axes to [0, 1], draw the chord from the first
    to the last point, and return the point lying farthest *below* that chord.
    Falls back to argmin(y) when the curve is not convex enough to have a knee.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return int(np.argmin(y))
    xn = (x - x.min()) / (np.ptp(x) or 1.0)
    yn = (y - y.min()) / (np.ptp(y) or 1.0)
    chord = yn[0] + (yn[-1] - yn[0]) * xn
    gap = chord - yn
    if gap.max() <= 1e-12:
        return int(np.argmin(y))
    return int(np.argmax(gap))
