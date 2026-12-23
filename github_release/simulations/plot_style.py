"""Plot style shared by the three figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

from simulate import ROOT

INK, GRAY, GRID = "#111111", "#55534f", "#e6e5e1"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
COLUMN_WIDTH, PAGE_WIDTH = 3.5, 7.16  # inches

# label, color and marker of the noise-corrected methods
PROPOSED = ("Proposed", BLUE, "o")
TRACE = ("Trace index $V$", ORANGE, "s")
PRESUPPORT = ("Pre-support subtraction", GREEN, "D")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def two_panels(width, height, **grid):
    fig, axes = plt.subplots(1, 2, figsize=(width, height), **grid)
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    return fig, axes


def panel_label(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=8, color=INK, pad=3)


def save(fig, path):
    """Write a PDF cropped to its content (margins as in the letter)."""
    path.parent.mkdir(exist_ok=True)
    box = fig.get_tightbbox()
    margin_x, margin_y = 0.1, 1.5 / 72
    box = Bbox.from_extents(box.x0 - margin_x, box.y0 - margin_y,
                            box.x1 + margin_x, box.y1 + margin_y)
    fig.savefig(path, bbox_inches=box, metadata={"CreationDate": None})
    print("saved", path.relative_to(ROOT))
