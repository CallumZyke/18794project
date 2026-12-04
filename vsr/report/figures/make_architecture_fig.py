"""Deterministic vector architecture diagram generator for Verify--Skip--Recover (VSR).

Exports both:
  - vsr_architecture.svg
  - vsr_architecture.pdf
with identical geometry (12.0 x 5.6 in) using matplotlib Agg backend, and verifies
programmatically via renderer bounding boxes that no box text overflows its box
and no edge-condition pill overlaps any box.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str | None = None,
    linestyle: str = "-",
    lw: float = 1.35,
    top_badge: str | None = None,
    top_badge_color: str = "#6D28D9",
    registry: list | None = None,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=2,
    )
    ax.add_patch(patch)

    tc = title_color if title_color is not None else edgecolor
    cx = x + w / 2.0
    title_y = y + h - 0.19
    body_y = y + (h - 0.26) / 2.0 - 0.02

    t_title = ax.text(
        cx,
        title_y,
        title,
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=tc,
        family="DejaVu Sans",
        zorder=4,
    )
    t_body = ax.text(
        cx,
        body_y,
        body,
        ha="center",
        va="center",
        fontsize=7.15,
        color="#1E293B",
        family="DejaVu Sans",
        linespacing=1.32,
        zorder=4,
    )

    if registry is not None:
        registry.append(("box", title, (x, y, w, h), [t_title, t_body]))

    if top_badge:
        ax.text(
            cx,
            y + h + 0.02,
            top_badge,
            ha="center",
            va="center",
            fontsize=6.7,
            fontweight="bold",
            color="#FFFFFF",
            family="DejaVu Sans",
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.06",
                facecolor=top_badge_color,
                edgecolor="none",
            ),
            zorder=5,
        )


def draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#475569",
    lw: float = 1.4,
    linestyle: str = "-",
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    label_color: str | None = None,
    edge_labels: list | None = None,
):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(arrow)

    if label:
        lx, ly = label_pos if label_pos is not None else ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        lc = label_color if label_color is not None else color
        t_lbl = ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=lc,
            family="DejaVu Sans",
            bbox=dict(
                boxstyle="round,pad=0.16",
                facecolor="#FFFFFF",
                edgecolor="none",
                alpha=0.96,
            ),
            zorder=6,
        )
        if edge_labels is not None:
            edge_labels.append((label, t_lbl))


def verify_layout(fig, ax, boxes, edge_labels):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    box_rects = []
    for _, name, (bx, by, bw, bh), texts in boxes:
        box_rects.append((name, bx, by, bx + bw, by + bh))
        for t in texts:
            bb_px = t.get_window_extent(renderer=renderer)
            (tx0, ty0), (tx1, ty1) = inv.transform([[bb_px.x0, bb_px.y0], [bb_px.x1, bb_px.y1]])
            if tx0 < bx - 0.01 or tx1 > bx + bw + 0.01 or ty0 < by - 0.01 or ty1 > by + bh + 0.01:
                raise RuntimeError(
                    f"Text overflow in '{name}': text=({tx0:.2f},{ty0:.2f})-({tx1:.2f},{ty1:.2f}) "
                    f"vs box=({bx:.2f},{by:.2f})-({bx+bw:.2f},{by+bh:.2f})"
                )

    for lbl_text, t_lbl in edge_labels:
        bb_px = t_lbl.get_window_extent(renderer=renderer)
        (lx0, ly0), (lx1, ly1) = inv.transform([[bb_px.x0, bb_px.y0], [bb_px.x1, bb_px.y1]])
        for bname, bx0, by0, bx1, by1 in box_rects:
            if not (lx1 <= bx0 + 0.01 or lx0 >= bx1 - 0.01 or ly1 <= by0 + 0.01 or ly0 >= by1 - 0.01):
                raise RuntimeError(
                    f"Edge label '{lbl_text}' ({lx0:.2f},{ly0:.2f})-({lx1:.2f},{ly1:.2f}) "
                    f"overlaps box '{bname}' ({bx0:.2f},{by0:.2f})-({bx1:.2f},{by1:.2f})"
                )


def build_figure(out_dir: str) -> tuple[str, str]:
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42

    fig, ax = plt.subplots(figsize=(12.0, 5.6), facecolor="#FFFFFF")
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 5.6)
    ax.set_facecolor("#FFFFFF")
    ax.axis("off")

    boxes: list = []
    edge_labels: list = []

    # Shared horizontal columns for crisp alignment
    c1_x, c1_w = 0.16, 2.42
    c2_x, c2_w = 2.94, 2.42
    c3_x, c3_w = 6.08, 2.44
    c4_x, c4_w = 9.24, 2.60

    # ------------------------------------------------------------------
    # Top Panel: Legacy MVP Baseline (4x 8B calls, 64.83%)
    # ------------------------------------------------------------------
    ax.text(
        c1_x,
        5.40,
        "A. Legacy MVP Baseline (Fixed 4× 8B Calls, 64.83% on ScreenSpot-Pro)",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        family="DejaVu Sans",
    )

    top_y = 4.24
    top_h = 0.94

    draw_box(
        ax,
        c1_x,
        top_y,
        c1_w,
        top_h,
        "1. Full-Image 8B (Call #1)",
        "4K screenshot + query\n→ global point p₀ (54.65%)",
        facecolor="#EFF6FF",
        edgecolor="#1E40AF",
        registry=boxes,
    )
    draw_arrow(ax, c1_x + c1_w + 0.02, top_y + top_h / 2, c2_x - 0.02, top_y + top_h / 2, color="#475569")

    draw_box(
        ax,
        c2_x,
        top_y,
        c2_w,
        top_h,
        "2. Redundant Pass (Call #2)",
        "Identical full-image inputs;\ncaptures Layer-24 \",\" (ID 11)",
        facecolor="#FEF2F2",
        edgecolor="#B91C1C",
        registry=boxes,
    )
    draw_arrow(ax, c2_x + c2_w + 0.02, top_y + top_h / 2, c3_x - 0.02, top_y + top_h / 2, color="#475569")

    draw_box(
        ax,
        c3_x,
        top_y,
        c3_w,
        top_h,
        "3. K=2 Crops (Calls #3–4)",
        "1288×728 (2× upsampled)\n→ crop points {p₁, p₂}",
        facecolor="#FFFBEB",
        edgecolor="#B45309",
        registry=boxes,
    )
    draw_arrow(ax, c3_x + c3_w + 0.02, top_y + top_h / 2, c4_x - 0.02, top_y + top_h / 2, color="#B91C1C")

    draw_box(
        ax,
        c4_x,
        top_y,
        c4_w,
        top_h,
        "4. 14px Clustering (Blind)",
        "Breaks 43, misses 46 (5.6% gap)\nNo early exit (<3 calls unreachable)",
        facecolor="#FEF2F2",
        edgecolor="#B91C1C",
        lw=1.5,
        registry=boxes,
    )

    # ------------------------------------------------------------------
    # Dashed Separator
    # ------------------------------------------------------------------
    ax.plot([c1_x, c4_x + c4_w], [3.98, 3.98], linestyle="--", color="#94A3B8", linewidth=1.1, zorder=1)
    ax.text(
        c4_x + c4_w - 0.04,
        3.98,
        "Limitations: No 1–3 call regime  ·  Redundant Call #2  ·  Unverified selection",
        ha="right",
        va="center",
        fontsize=7.2,
        color="#64748B",
        style="italic",
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none"),
        zorder=3,
    )

    # ------------------------------------------------------------------
    # Bottom Panel: Proposed Verify--Skip--Recover (MVP-Merged + 2B Critic)
    # ------------------------------------------------------------------
    ax.text(
        c1_x,
        3.72,
        "B. Proposed Verify–Skip–Recover (MVP-Merged + Hard-Negative 2B Critic, Adaptive 1–4× 8B Calls)",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        family="DejaVu Sans",
    )

    row1_y = 2.15
    row1_h = 1.32
    row2_y = 0.25
    row2_h = 1.18

    # Row 1 boxes
    draw_box(
        ax,
        c1_x,
        row1_y,
        c1_w,
        row1_h,
        "MVP-Merged Call #1 (1× 8B)",
        "Single generate() extracts p₀,\nLayer-24 \",\" grid A(u), and\nfree mean_logprob & -H(A)\n(Lossless 4 → 3 calls)",
        facecolor="#EFF6FF",
        edgecolor="#1E40AF",
        registry=boxes,
    )
    draw_arrow(ax, c1_x + c1_w + 0.02, row1_y + row1_h / 2, c2_x - 0.02, row1_y + row1_h / 2, color="#1E40AF")

    draw_box(
        ax,
        c2_x,
        row1_y,
        c2_w,
        row1_h,
        "2B Critic (LoRA + Temp Cal)",
        "Gate-1 winner (Native crop500):\n500×500 hollow red circle\n(ablated Dual-View & No-Mark)\n→ calibrated s₀ = σ(z₀ / T*)",
        facecolor="#ECFDF5",
        edgecolor="#047857",
        registry=boxes,
    )
    draw_arrow(
        ax,
        c2_x + c2_w + 0.02,
        row1_y + row1_h / 2,
        c3_x - 0.02,
        row1_y + row1_h / 2,
        color="#B45309",
        label="s₀ < τ_exit",
        label_pos=((c2_x + c2_w + c3_x) / 2.0, row1_y + row1_h / 2 + 0.17),
        edge_labels=edge_labels,
    )

    draw_box(
        ax,
        c3_x,
        row1_y,
        c3_w,
        row1_h,
        "VERIFY: Top-2 Crops (2× 8B)",
        "1288×728 (2×) → {p₁, p₂}\n2B Critic scores C = {p₀, p₁, p₂}\nc* = argmax_{c ∈ C} s(c)",
        facecolor="#FFFBEB",
        edgecolor="#B45309",
        registry=boxes,
    )
    draw_arrow(
        ax,
        c3_x + c3_w + 0.02,
        row1_y + row1_h / 2,
        c4_x - 0.02,
        row1_y + row1_h / 2,
        color="#6D28D9",
        linestyle="--",
        label="s(c*) < τ_rec",
        label_pos=((c3_x + c3_w + c4_x) / 2.0, row1_y + row1_h / 2 + 0.17),
        edge_labels=edge_labels,
    )

    draw_box(
        ax,
        c4_x,
        row1_y,
        c4_w,
        row1_h,
        "RECOVER: Crop #3 (+1× 8B)",
        "Gaussian soft suppression A'(u)\n+ Crop IoU ≤ 0.6 filter\n→ 3rd crop prediction p_rec",
        facecolor="#F5F3FF",
        edgecolor="#6D28D9",
        linestyle="--",
        top_badge="Gate-2: Verify–Skip Fallback",
        top_badge_color="#6D28D9",
        registry=boxes,
    )

    # Row 2 boxes & downward branches
    draw_box(
        ax,
        c1_x,
        row2_y,
        c1_w,
        row2_h,
        "Design & Anti-Leakage Guarantees",
        "• Frozen 8B grounder (zero drift)\n• Fold-0 Hard-Neg LoRA; Fold-1 Cal\n• Gate-2 → Verify–Skip active",
        facecolor="#F8FAFC",
        edgecolor="#64748B",
        title_color="#334155",
        lw=1.1,
        registry=boxes,
    )

    # SKIP branch
    c2_mid = c2_x + c2_w / 2.0
    draw_arrow(
        ax,
        c2_mid,
        row1_y - 0.02,
        c2_mid,
        row2_y + row2_h + 0.03,
        color="#047857",
        lw=1.55,
        label="s₀ ≥ τ_exit",
        label_pos=(c2_mid, 1.80),
        edge_labels=edge_labels,
    )
    draw_box(
        ax,
        c2_x,
        row2_y,
        c2_w,
        row2_h,
        "SKIP (Early Exit)",
        "Output p₀ immediately\nCost: 1× 8B + 1× 2B\nProtects easy & large targets",
        facecolor="#ECFDF5",
        edgecolor="#047857",
        lw=1.55,
        registry=boxes,
    )

    # VERIFY Accept branch
    c3_mid = c3_x + c3_w / 2.0
    draw_arrow(
        ax,
        c3_mid,
        row1_y - 0.02,
        c3_mid,
        row2_y + row2_h + 0.03,
        color="#B45309",
        lw=1.55,
        label="s(c*) ≥ τ_rec (or Gate-2 off)",
        label_pos=(c3_mid, 1.80),
        edge_labels=edge_labels,
    )
    draw_box(
        ax,
        c3_x,
        row2_y,
        c3_w,
        row2_h,
        "VERIFY Output c*",
        "Output c* = argmax s(c)\nCost: 3× 8B + 3× 2B\nCloses 5.6% selection gap",
        facecolor="#FFFBEB",
        edgecolor="#B45309",
        lw=1.55,
        registry=boxes,
    )

    # RECOVER Guard branch
    c4_mid = c4_x + c4_w / 2.0
    draw_arrow(
        ax,
        c4_mid,
        row1_y - 0.02,
        c4_mid,
        row2_y + row2_h + 0.03,
        color="#6D28D9",
        lw=1.45,
        linestyle="--",
        label="Score p_rec → s_new",
        label_pos=(c4_mid, 1.80),
        edge_labels=edge_labels,
    )
    draw_box(
        ax,
        c4_x,
        row2_y,
        c4_w,
        row2_h,
        "Anti-Regression Guard",
        "If s_new > s(c*) + δ_rec:\n  Accept p_rec (4× 8B)\nElse: Fall back to c*",
        facecolor="#F8FAFC",
        edgecolor="#6D28D9",
        linestyle="--",
        lw=1.45,
        registry=boxes,
    )

    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    verify_layout(fig, ax, boxes, edge_labels)

    os.makedirs(out_dir, exist_ok=True)
    svg_path = os.path.join(out_dir, "vsr_architecture.svg")
    pdf_path = os.path.join(out_dir, "vsr_architecture.pdf")

    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    plt.close(fig)

    # Verify valid SVG XML and non-empty PDF
    ET.parse(svg_path)
    pdf_size = os.path.getsize(pdf_path)
    svg_size = os.path.getsize(svg_path)
    if pdf_size < 10_000:
        raise RuntimeError(f"Generated PDF unexpectedly small: {pdf_size} bytes")

    print(f"Layout verified (0 text overflows, 0 label-box overlaps).")
    print(f"Generated {svg_path} ({svg_size} bytes) and {pdf_path} ({pdf_size} bytes)")
    return svg_path, pdf_path


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    build_figure(script_dir)
