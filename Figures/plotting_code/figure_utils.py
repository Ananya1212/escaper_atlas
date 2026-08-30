"""Shared, deliberately minimal styling and export helpers for manuscript figures."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


COLORS = {
    "navy": "#274060",
    "blue": "#4C78A8",
    "teal": "#2A9D8F",
    "orange": "#F28E2B",
    "red": "#D1495B",
    "purple": "#7A5195",
    "gray": "#7A7A7A",
    "light_gray": "#D9D9D9",
    "dark": "#222222",
}


def project_root() -> Path:
    """Find the repository root whether a notebook starts there or in this folder."""
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "Figures" / "plotting_code").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the cancer_atlas repository root.")


ROOT = project_root()
OUTPUT_DIR = ROOT / "Figures" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_manuscript_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 14,
            "axes.titlesize": 14,
            "axes.labelsize": 14,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.03,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_figure(fig, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return path


def finish_axis(ax) -> None:
    ax.tick_params(width=0.8, length=3)
    ax.grid(axis="y", color="#ECECEC", linewidth=0.6, zorder=0)


def close_and_report(fig, path: Path) -> None:
    plt.close(fig)
    print(f"Saved: {path}")
