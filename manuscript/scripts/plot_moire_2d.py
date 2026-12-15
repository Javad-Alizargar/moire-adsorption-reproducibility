"""Build the two-dimensional moiré benchmark figure from the saved trials."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
import numpy as np


MANUSCRIPT = Path(__file__).resolve().parents[1]
PROJECT = MANUSCRIPT.parent
sys.path.insert(0, str(PROJECT))

from moire_2d_inverse_benchmark import spatial_pattern


SOURCE = PROJECT / "results" / "moire_2d_inverse_benchmark.json"
BLUE, RUST, INK, GRID = "#28548a", "#b24626", "#182e42", "#dde5ea"
OUTPUT = MANUSCRIPT / "figures" / "fig5-sixfold-inversion.pdf"


def validate(result, summary):
    repeats = result["design"]["repeats"]
    truth = result["model"]
    d_bounds = np.log(result["design"]["D_bounds"])
    for item in summary.values():
        rows = result["trials"][item["id"]]
        assert len(rows) == repeats
        d_fit = np.array([row["D_fit"] for row in rows])
        error = 100 * (d_fit / truth["D"] - 1)
        log_distances = np.abs(np.log(d_fit[:, None]) - d_bounds)
        hits = int(np.count_nonzero(np.min(log_distances, axis=1) < 0.01))
        assert hits == item["D_bound_hits"]
        measurements = {
            "relative_D_error_percent": error,
            "absolute_relative_D_error_percent": np.abs(error),
            "beta_fit_over_true_percent": [
                100 * row["beta_fit"] / (truth["A"] * truth["gain"]) for row in rows],
            "forecast_rmse_coverage_percentage_points": [
                100 * row["holdout_rmse"] for row in rows],
        }
        for key, values in measurements.items():
            medians = item[key]
            recorded = [medians["q25"], medians["median"], medians["q75"]]
            assert np.allclose(np.percentile(values, [25, 50, 75]), recorded)


def format_panel(ax, label, title, grid=True):
    ax.set_title(f"{label}  {title}", loc="left", pad=7, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def geometry(ax, summary):
    axis = np.linspace(0, 1, 121)
    u, v = np.meshgrid(axis, axis)
    phi = spatial_pattern(u, v)
    x, y = u + 0.5 * v, np.sqrt(3) * v / 2
    plotted = ax.pcolormesh(x, y, phi, shading="auto", cmap="BrBG", rasterized=True,
                            norm=TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=1.0))
    corners = [[0, 0], [1, 0], [1.5, np.sqrt(3) / 2], [0.5, np.sqrt(3) / 2]]
    ax.add_patch(Polygon(corners, facecolor="none", edgecolor=INK, linewidth=0.8))
    for key, marker, color, label in [
        ("narrow_centered", "o", BLUE, "Antinode"),
        ("off_center_calibrated", "s", RUST, "Off antinode"),
    ]:
        u0, v0 = summary[key]["true_position"]
        ax.scatter(u0 + 0.5 * v0, np.sqrt(3) * v0 / 2, marker=marker, s=32,
                   color=color, edgecolor="white", linewidth=0.7, label=label, zorder=3)
    ax.legend(loc="lower right", facecolor="white", edgecolor="none", framealpha=1.0,
              handletextpad=0.25, borderaxespad=0.25)
    ax.set(xlabel="$x/L$", ylabel="$y/L$", xlim=(-0.12, 1.55), ylim=(-0.095, 0.92),
           aspect="equal", xticks=[0, 0.5, 1, 1.5], yticks=[0, 0.4, 0.8])
    colorbar = ax.figure.colorbar(plotted, ax=ax, shrink=0.77, pad=0.025,
                                ticks=(-0.5, 0, 0.5, 1.0))
    colorbar.set_label("Rate pattern $\\Phi$")


def point_with_quartiles(ax, x, summary, color, marker, *, label=None):
    median = summary["median"]
    intervals = [[median - summary["q25"]], [summary["q75"] - median]]
    ax.errorbar(x, median, yerr=intervals, marker=marker, color=color, label=label,
                linestyle="none", markersize=5, linewidth=1.25, capsize=3)


def footprint_panel(ax, results):
    for result in results:
        width = result["true_width_sigma_over_L"]
        distribution = result["absolute_relative_D_error_percent"]
        point_with_quartiles(ax, width, distribution, BLUE, "o")
        ax.annotate(f"{100 * result['D_bound_hit_fraction']:g}% hit bound",
                    xy=(width, distribution["q75"]), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK)
    upper = max(row["absolute_relative_D_error_percent"]["q75"] for row in results)
    ax.set(xlabel="Gaussian footprint $\\sigma/L$", ylabel="Absolute relative $D$ error (%)",
           xticks=[0.10, 0.20, 0.35], xlim=(0.046, 0.406), ylim=(-2, 1.22 * upper))


def calibration_panel(ax, groups, key, baseline, ylabel, *, legend=False):
    ax.axhline(baseline, color="#687683", linewidth=0.9, dashes=(3, 3))
    styles = [(-0.11, BLUE, "o", "Correct calibration"),
              (0.11, RUST, "s", "Nominal calibration")]
    lower, upper = baseline, baseline
    for i, rows in enumerate(groups):
        for j, (row, (shift, color, marker, label)) in enumerate(zip(rows, styles)):
            metric = row[key]
            point_with_quartiles(ax, i + shift, metric, color, marker,
                                 label=label if i == 0 and legend else None)
            lower = min(lower, metric["q25"])
            upper = max(upper, metric["q75"])
    diff = max(1.0, upper - lower)
    ax.set(xticks=[0, 1], xticklabels=["Off antinode", "Wider footprint"], ylabel=ylabel,
           xlim=(-0.30, 1.30), ylim=(lower - 0.12 * diff, upper + (0.32 if legend else 0.12) * diff))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    if legend:
        ax.legend(loc="upper left", frameon=False, handletextpad=0.05, borderaxespad=0.25)


def render():
    data = SOURCE.read_bytes()
    model = json.loads(data)
    summary = {row["id"]: row for row in model["summary"]}
    validate(model, summary)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9.2, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#576c7d", "axes.linewidth": 0.7, "xtick.color": INK,
        "ytick.color": INK, "legend.fontsize": 7.8, "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, panels = plt.subplots(2, 2, figsize=(6.72, 5.10), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.06)
    a, b, c, d = panels.ravel()
    format_panel(a, "A", "Two-dimensional rate pattern", grid=False)
    geometry(a, summary)
    format_panel(b, "B", "Calibrated footprint")
    footprint_panel(b, [summary[f"{width}_centered"] for width in ("narrow", "medium", "broad")])
    pairs = [
        [summary["off_center_calibrated"], summary["off_center_assumed_centered"]],
        [summary["width_0.15_calibrated"], summary["width_0.15_assumed_0.10"]],
    ]
    format_panel(c, "C", "Diffusivity with calibration error")
    calibration_panel(c, pairs, "relative_D_error_percent", 0, "Signed relative $D$ error (%)", legend=True)
    format_panel(d, "D", "Local excess amplitude")
    calibration_panel(d, pairs, "beta_fit_over_true_percent", 100, "Fitted $\\beta$ / true $\\beta$ (%)")
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=220, metadata={
        "Title": "Spatial-resolution and calibration sensitivity in two dimensions",
        "CreationDate": None,
        "ModDate": None,
    })
    plt.close(fig)
    evidence = {
        "source": SOURCE.relative_to(PROJECT).as_posix(),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "panel_A": "C6 three-wavevector field, antinode and off-antinodal registration",
        "panels_B_through_D": list(summary.values()),
        "display": "Markers show medians; bars span the first and third quartiles.",
    }
    (MANUSCRIPT / "moire-2d-figure-evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render()
