"""Style graphique commun (palette catégorielle validée, axes discrets)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import FIG

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8c8c8c"
TEXT = "#191919"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=PALETTE), "lines.linewidth": 2,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "text.color": TEXT,
    "axes.labelcolor": TEXT, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
