"""Waterfall chart of a SHAP explanation.

shap.plots.waterfall draws on pyplot's global "current figure". Streamlit closes
all pyplot figures whenever any user's script run ends, which breaks a chart that
is still being drawn for someone else. This draws the same chart on its own Figure,
which pyplot does not know about.
"""

import io

import numpy as np
from matplotlib.figure import Figure

TOWARD_PURCHASE = "#ff0051"
AWAY_FROM_PURCHASE = "#008bfb"


def waterfall(explanation, max_rows=10):
    """Show the largest contributions, with the rest combined in the last row."""
    values = np.asarray(explanation.values)
    order = np.argsort(-np.abs(values))
    shown, rest = order[: max_rows - 1], order[max_rows - 1 :]
    # Drawn from the bottom up, so the bars lead from the base value to the output.
    contributions = np.append(values[shown], values[rest].sum())[::-1]
    labels = [f"{explanation.data[i]:g} = {explanation.feature_names[i]}" for i in shown]
    labels = (labels + [f"{len(rest)} other features"])[::-1]

    ends = explanation.base_values + np.cumsum(contributions)
    starts = ends - contributions
    rows = np.arange(len(contributions))

    figure = Figure(figsize=(8, 5.5), layout="constrained")
    axes = figure.add_subplot()
    axes.barh(
        rows, contributions, left=starts, height=0.7,
        color=np.where(contributions >= 0, TOWARD_PURCHASE, AWAY_FROM_PURCHASE),
    )
    axes.vlines(ends[:-1], rows[:-1] - 0.35, rows[1:] + 0.35, color="#bbbbbb", linewidth=0.8)
    for row, contribution, end in zip(rows, contributions, ends):
        positive = contribution >= 0
        axes.annotate(
            f"{contribution:+.3f}", (end, row), xytext=(4 if positive else -4, 0),
            textcoords="offset points", va="center", ha="left" if positive else "right",
            color=TOWARD_PURCHASE if positive else AWAY_FROM_PURCHASE,
        )

    axes.axvline(explanation.base_values, color="#999999", linestyle="--", linewidth=0.8, zorder=0)
    axes.use_sticky_edges = False  # leave room for labels left of the lowest bar
    axes.margins(x=0.15)
    axes.set_yticks(rows, labels, fontsize=11)
    axes.tick_params(axis="y", length=0)
    axes.set_xlabel(
        f"Model probability: from the base value {explanation.base_values:.3f} "
        f"to {ends[-1]:.3f}"
    )
    axes.spines[["top", "right", "left"]].set_visible(False)
    return figure


def waterfall_png(explanation):
    buffer = io.BytesIO()
    waterfall(explanation).savefig(buffer, format="png", dpi=200)
    return buffer.getvalue()
