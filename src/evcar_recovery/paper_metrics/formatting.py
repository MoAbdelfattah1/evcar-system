"""Original half-up numerical display used by the paper tables."""
import numpy as np

def half_up(x, nd):
    return float(np.sign(x) * np.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd)


def fnum(x, nd, sign=True):
    if not np.isfinite(x):
        return "--"
    x = half_up(x, nd)
    s = f"{abs(x):,.{nd}f}"
    if x == 0:
        return s
    return ("$-$" + s) if x < 0 else (("+" + s) if sign else s)
