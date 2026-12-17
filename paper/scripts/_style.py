"""Shared print style for the paper figures.

Figures are drawn 12-15 in wide and scaled to the text width (6.5 in) in LaTeX.
apply(width_in) enlarges the default font, line widths and ticks by a common
factor so that text ends up at about 6.5 pt in print; fs(x) scales a size that
a script passes explicitly (fontsize=fs(8)). FIG_PRINT=0 keeps screen sizes.
"""
import os

import matplotlib

SCALE = 1.0


def apply(width_in, target_pt=6.5, base_pt=9.0, cap=1.7):
    global SCALE
    if os.environ.get("FIG_PRINT", "1") == "0":
        SCALE = 1.0
    else:
        SCALE = min(cap, max(1.0, target_pt / (base_pt * 6.5 / width_in)))
    s = SCALE
    matplotlib.rcParams.update({"font.size": base_pt * s, "axes.linewidth": 0.8 * s,
                                "xtick.major.width": 0.8 * s, "ytick.major.width": 0.8 * s,
                                "xtick.major.size": 3.5 * s, "ytick.major.size": 3.5 * s,
                                "lines.linewidth": 1.5 * s, "lines.markersize": 6 * s})
    return SCALE


def fs(x):
    return x * SCALE
