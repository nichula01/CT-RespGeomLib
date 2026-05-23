from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np


CASE_ID = "10"

GRAPH_DIR = Path(f"/datasets/CT_RespGeomLib/processed/AeroPath/case_{CASE_ID}/centerline_graph")
SMOKE_DIR = GRAPH_DIR / "ct_respgeomlib" / "proximal_world_smoke"
OUT_DIR = GRAPH_DIR / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITY_JSON = SMOKE_DIR / f"aeropath_case_{CASE_ID}_quality_report.json"
OUT_PNG = OUT_DIR / f"fig8_case_{CASE_ID}_quantitative_validation_summary.png"
OUT_PDF = OUT_DIR / f"fig8_case_{CASE_ID}_quantitative_validation_summary.pdf"


def fmt_sci(x):
    return f"{x:.2e}"


def main():
    report = json.loads(QUALITY_JSON.read_text())

    mesh = report["mesh"]
    graph = report["graph"]
    blocks = report["blocks"]
    port = report["shared_port_validation"]
    dist = report["ct_mask_surface_distance_mm"]

    block_hist = blocks["block_type_histogram"]

    # -----------------------------
    # Data for summary cards
    # -----------------------------
    cards = [
        ("Graph nodes", f"{graph['num_nodes']}"),
        ("Graph edges", f"{graph['num_edges']}"),
        ("Outlets", f"{graph['num_outlets']}"),
        ("Y2 branch nodes", f"{graph['num_branch_nodes']}"),
        ("Total blocks", f"{blocks['num_blocks']}"),
        ("Curved pipes", f"{block_hist.get('curved_pipe', 0)}"),
        ("Y2 blocks", f"{block_hist.get('Y2', 0)}"),
        ("Mesh vertices", f"{mesh['points']:,}"),
        ("Mesh cells", f"{mesh['cells']:,}"),
        ("Port mean error", f"{fmt_sci(port['mean_port_position_error_mm'])} mm"),
        ("Port max error", f"{fmt_sci(port['max_port_position_error_mm'])} mm"),
        ("Inside-mask vertices", f"{100.0 * dist['inside_mask_fraction']:.2f}%"),
    ]

    # -----------------------------
    # Distance bars
    # -----------------------------
    distance_labels = [
        "Mean",
        "Median",
        "P90",
        "P95",
        "Max",
    ]
    distance_values = [
        dist["mean_abs_distance"],
        dist["median_abs_distance"],
        dist["p90_abs_distance"],
        dist["p95_abs_distance"],
        dist["max_abs_distance"],
    ]

    # -----------------------------
    # Figure
    # -----------------------------
    fig = plt.figure(figsize=(14, 7), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.25, 1.0])

    ax_cards = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_text = fig.add_subplot(gs[1, 1])

    # -----------------------------
    # Cards panel
    # -----------------------------
    ax_cards.axis("off")
    ax_cards.set_title(
        f"(a) CT-RespGeomLib case {CASE_ID} reconstruction summary",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )

    ncols = 3
    nrows = int(np.ceil(len(cards) / ncols))

    x0, y0 = 0.02, 0.90
    card_w, card_h = 0.30, 0.15
    x_gap, y_gap = 0.025, 0.035

    for i, (label, value) in enumerate(cards):
        r = i // ncols
        c = i % ncols

        x = x0 + c * (card_w + x_gap)
        y = y0 - r * (card_h + y_gap)

        rect = plt.Rectangle(
            (x, y - card_h),
            card_w,
            card_h,
            transform=ax_cards.transAxes,
            fill=False,
            linewidth=1.2,
        )
        ax_cards.add_patch(rect)

        ax_cards.text(
            x + 0.015,
            y - 0.045,
            label,
            transform=ax_cards.transAxes,
            fontsize=9.5,
            va="top",
        )

        ax_cards.text(
            x + 0.015,
            y - 0.100,
            value,
            transform=ax_cards.transAxes,
            fontsize=11.5,
            fontweight="bold",
            va="top",
        )

    ax_cards.text(
        0.02,
        0.02,
        "Shared-port consistency validates exact block connectivity; CT-mask distance measures surface agreement.",
        transform=ax_cards.transAxes,
        fontsize=9,
        style="italic",
    )

    # -----------------------------
    # Distance bar panel
    # -----------------------------
    ax_bar.set_title("(b) Mesh-to-CT-mask absolute distance", loc="left", fontsize=13, fontweight="bold")
    bars = ax_bar.bar(distance_labels, distance_values)
    ax_bar.set_ylabel("Distance (mm)")
    ax_bar.grid(axis="y", alpha=0.25)

    for b, v in zip(bars, distance_values):
        ax_bar.text(
            b.get_x() + b.get_width() / 2,
            v + 0.08,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax_bar.set_ylim(0, max(distance_values) * 1.25)

    # -----------------------------
    # Compact interpretation panel
    # -----------------------------
    ax_text.axis("off")
    ax_text.set_title("(c) Interpretation", loc="left", fontsize=13, fontweight="bold")

    interpretation = (
        "• The proximal CT-derived graph is decomposed into labelled curved-pipe and Y2 blocks.\n"
        "• Shared-port errors are numerical-zero, confirming exact interface position consistency.\n"
        "• The reconstruction is centerline/radius faithful, not a direct copy of noisy CT surface detail.\n"
        "• The CT-mask overlay agreement is summarized by inside-mask fraction and distance statistics."
    )

    ax_text.text(
        0.02,
        0.92,
        interpretation,
        transform=ax_text.transAxes,
        fontsize=10,
        va="top",
        linespacing=1.5,
    )

    plt.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")

    print("Saved:")
    print(" ", OUT_PNG)
    print(" ", OUT_PDF)


if __name__ == "__main__":
    main()
