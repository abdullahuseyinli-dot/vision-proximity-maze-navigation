#!/usr/bin/env python3
"""Build the README architecture diagram for the navigation pipeline."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["svg.hashsalt"] = "vision-proximity-maze-navigation"


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "assets"


def normalize_svg(path: Path) -> None:
    """Remove generator whitespace so Git's patch checks remain clean."""
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def add_box(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    detail: str,
    *,
    facecolor: str = "#EFF6FF",
    edgecolor: str = "#2563EB",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.025,rounding_size=0.09",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    axis.add_patch(box)
    axis.text(
        x + 0.15,
        y + height - 0.3,
        title,
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#172033",
    )
    axis.text(
        x + 0.15,
        y + height - 0.68,
        detail,
        ha="left",
        va="top",
        fontsize=8.1,
        linespacing=1.35,
        color="#536273",
    )


def add_arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.4,
            color="#8391A2",
            shrinkA=2,
            shrinkB=2,
        )
    )


def main() -> None:
    fig, axis = plt.subplots(figsize=(12, 4.8))
    fig.patch.set_facecolor("white")
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 4.8)
    axis.axis("off")

    add_box(axis, 0.35, 1.55, 1.75, 1.35, "Observe", "RGB camera\n5-channel proximity\nodometry")
    add_box(axis, 2.55, 1.55, 1.75, 1.35, "Capture", "teleoperation\nsynchronized labels\nmap reconstruction")
    add_box(axis, 4.75, 2.45, 2.15, 1.1, "Single-frame policy", "MobileNetV3\n+ sonar fusion")
    add_box(axis, 4.75, 0.85, 2.15, 1.1, "Temporal policy", "MobileNetV3 + GRU\n+ sonar fusion")
    add_box(
        axis,
        7.35,
        1.55,
        1.9,
        1.35,
        "Runtime filter",
        "EMA + hysteresis\nproximity / stuck checks",
        facecolor="#ECFDF5",
        edgecolor="#087F5B",
    )
    add_box(
        axis,
        9.7,
        1.55,
        1.95,
        1.35,
        "Bounded drive",
        "speed constraints\noperator override\nfinal motor stop",
        facecolor="#FFF7ED",
        edgecolor="#C2410C",
    )

    add_arrow(axis, (2.1, 2.225), (2.55, 2.225))
    add_arrow(axis, (4.3, 2.225), (4.75, 3.0))
    add_arrow(axis, (4.3, 2.225), (4.75, 1.4))
    add_arrow(axis, (6.9, 3.0), (7.35, 2.55))
    add_arrow(axis, (6.9, 1.4), (7.35, 1.9))
    add_arrow(axis, (9.25, 2.225), (9.7, 2.225))

    axis.text(
        0.35,
        4.35,
        "From multimodal sensing to safety-filtered motion",
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
        color="#172033",
    )
    axis.text(
        0.35,
        3.9,
        "Learned policies propose actions; deterministic runtime checks retain control authority.",
        ha="left",
        va="top",
        fontsize=10,
        color="#536273",
    )
    axis.text(
        0.35,
        0.28,
        "Offline evidence: checkpoints · confusion matrices · calibration diagnostics · reconstructed maps · demo videos",
        ha="left",
        va="bottom",
        fontsize=9,
        color="#536273",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {"Creator": "vision-proximity-maze-navigation", "Date": None}
    fig.savefig(OUTPUT_DIR / "navigation_pipeline.png", dpi=180, bbox_inches="tight", metadata=metadata)
    svg_path = OUTPUT_DIR / "navigation_pipeline.svg"
    fig.savefig(svg_path, bbox_inches="tight", metadata=metadata)
    normalize_svg(svg_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
