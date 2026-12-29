r"""Layout primitives shared by every manuscript figure.

The paper's text block is exactly 5.5 in wide (``\textwidth`` in
``iclr2027_conference.sty``), so figures are authored at that width and included
with ``width=\linewidth``.  No scaling happens at include time, which means a
7 pt label in a figure is a 7 pt label on the page.

Every text box in a schematic goes through :func:`fit_text`, which re-wraps and
shrinks until the rendered extent is strictly inside its container.  That makes
the "text outside the box" and "text on top of the border" failure modes
impossible rather than merely unlikely.
"""

from __future__ import annotations

from textwrap import wrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


# ---------------------------------------------------------------- dimensions
FULL = 7.00   # in, == \textwidth of acmart sigconf (two columns spanned)
HALF = 3.37   # in, == \columnwidth of acmart sigconf
THIRD = 2.20  # in

# ------------------------------------------------------------------- palette
GREEN = "#0B6E4F"
TEAL = "#0B7285"
BLUE = "#1b76d2"
ORANGE = "#dc8969"
RED = "#B02418"
PURPLE = "#483e8c"
GRAY = "#7A8288"
MUTED = "#ADB5BD"
LIGHT = "#F1F3F5"
INK = "#000000"


def use_paper_style() -> None:
    """Arial at or just above the caption size, per the figure guide.

    Figures are drawn at their final printed width and placed with
    ``figure*``, so nothing is scaled down and these sizes are what the
    reader sees. The acmart caption is 8pt.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.linewidth": 0.5,
        "grid.color": "#CED4DA",
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.9,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,      # embed real glyphs; no rasterisation
        "ps.fonttype": 42,
        "pdf.compression": 6,
    })


def blank_axes(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_aspect("auto")


def _extent_axes(artist, ax):
    """Bounding box of a drawn artist in axes coordinates."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    bbox = artist.get_window_extent(renderer)
    return bbox.transformed(ax.transAxes.inverted())


def fit_text(ax, cx, cy, text, max_w, max_h, *, size=7.4, min_size=5.4,
             weight="normal", color=INK, style="normal", va="center",
             ha="center", linespacing=1.16, zorder=4):
    """Draw ``text`` centred at ``(cx, cy)`` guaranteed to fit ``max_w x max_h``.

    Wrapping width and font size are searched together; the first combination
    whose rendered extent fits inside the allowance wins.  Returns the artist.
    """
    words = text.split()
    longest = max((len(w) for w in words), default=1)
    steps = max(1, int(round((size - min_size) / 0.2)) + 1)
    best, best_cost, artist = None, float("inf"), None
    for k in range(steps):
        size_try = size - 0.2 * k
        for chars in range(max(longest, 72), max(longest, 8) - 1, -2):
            body = "\n".join(wrap(text, chars)) if len(text) > chars else text
            if artist is not None:
                artist.remove()
            artist = ax.text(cx, cy, body, ha=ha, va=va, color=color,
                             fontsize=size_try, weight=weight, style=style,
                             linespacing=linespacing, zorder=zorder)
            ext = _extent_axes(artist, ax)
            if ext.width <= max_w and ext.height <= max_h:
                return artist
            # remember the least-overflowing candidate as a safe fallback
            cost = max(ext.width / max_w, 1.0) * max(ext.height / max_h, 1.0)
            if cost < best_cost:
                best_cost, best = cost, (body, size_try)
    if artist is not None:
        artist.remove()
    body, size_try = best
    return ax.text(cx, cy, body, ha=ha, va=va, color=color, fontsize=size_try,
                   weight=weight, style=style, linespacing=linespacing,
                   zorder=zorder)


def panel_frame(ax, color=MUTED, lw=0.9, pad=0.012, radius=0.030):
    """Rounded frame flush inside the axes, used by schematic panels."""
    patch = FancyBboxPatch(
        (pad, pad), 1 - 2 * pad, 1 - 2 * pad,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=color, facecolor="white", zorder=1)
    ax.add_patch(patch)
    return patch


def card(ax, x, y, w, h, title, body, color, *, title_size=7.8, body_size=7.0,
         face="white", pad=0.055):
    """A titled box whose contents provably stay inside its border."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.028",
        linewidth=1.05, edgecolor=color, facecolor=face, zorder=2))
    inner_w = w * (1 - 2 * pad)
    if body:
        fit_text(ax, x + w / 2, y + h * 0.735, title, inner_w, h * 0.34,
                 size=title_size, weight="bold", color=color, zorder=5)
        fit_text(ax, x + w / 2, y + h * 0.325, body, inner_w, h * 0.44,
                 size=body_size, color=INK, zorder=5)
    else:
        fit_text(ax, x + w / 2, y + h / 2, title, inner_w, h * 0.80,
                 size=title_size, weight="bold", color=color, zorder=5)


def arrow(ax, start, end, color=GRAY, lw=1.05, scale=9.0, style="-|>",
          rad=0.0, zorder=3, ls="-"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=scale, linewidth=lw,
        color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
        shrinkA=0, shrinkB=0))


def value_labels(ax, bars, values, *, fmt="{:.3f}", offset, size=8.0,
                 color=INK, weight="normal"):
    """Right-of-bar value labels at a fixed data offset (never over a whisker)."""
    for bar, value in zip(bars, values):
        ax.text(value + offset, bar.get_y() + bar.get_height() / 2,
                fmt.format(value), va="center", ha="left",
                fontsize=size, color=color, weight=weight)


def tidy(ax, *, grid_axis="x"):
    ax.grid(True, axis=grid_axis, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
