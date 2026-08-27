"""schematic diagram of a feedforward MLP for the methods chapter.

pure illustration — no data, no model loading, no training. draws a
representative handful of nodes per layer with a vertical ellipsis to
indicate omitted nodes, since the true layer widths cannot be drawn
legibly. the picture conveys "fully connected,
two hidden layers with ReLU, scalar output" without committing to a
particular configuration.

outputs:
  results/figures/mlp_schematic.pdf   (vector — for the chapter)
  results/figures/mlp_schematic.png   (200 dpi — for inline reading)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


# visible-node count per layer (the "..." stands in for the rest).
LAYERS = [
    {"key": "in",   "n_visible": 6, "show_ellipsis": True,
     "label": "Input layer\n(parameter vector, $\\boldsymbol{\\theta}$)"},
    {"key": "h1",   "n_visible": 6, "show_ellipsis": True,
     "label": "Hidden layer 1\n(ReLU)"},
    {"key": "h2",   "n_visible": 6, "show_ellipsis": True,
     "label": "Hidden layer 2\n(ReLU)"},
    {"key": "out",  "n_visible": 1, "show_ellipsis": False,
     "label": "Output\n(scalar)"},
]

NODE_RADIUS = 0.18
NODE_FILL = "#cfd8e3"   # light steel-blue
NODE_EDGE = "#34495e"   # darker slate
NODE_LW = 1.0
EDGE_COLOR = "#7f8c8d"   # neutral grey
EDGE_LW = 0.4
EDGE_ALPHA = 0.25

X_SPACING = 3.0         # horizontal gap between layer centres
Y_SPACING = 0.65         # vertical gap between visible nodes in a layer
ELLIPSIS_DY = 0.55         # how far below the lowest visible node "⋮" sits


def node_positions(layer_idx: int, n_visible: int):
    """return list of (x, y) for the visible nodes of the given layer.

    nodes in a layer are vertically centred about y=0 with constant spacing
    so the figure stays symmetric. output layer (n_visible=1) sits at y=0.
    """
    x = layer_idx * X_SPACING
    if n_visible == 1:
        return [(x, 0.0)]
    top_y = (n_visible - 1) * Y_SPACING / 2.0
    return [(x, top_y - i * Y_SPACING) for i in range(n_visible)]


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
    })

    fig, ax = plt.subplots(figsize=(8.0, 4.5))

    positions = [node_positions(i, layer["n_visible"])
                 for i, layer in enumerate(LAYERS)]

    # ─ edges first, so nodes sit on top ─────────────────────────────────────
    for i in range(len(LAYERS) - 1):
        for (x0, y0) in positions[i]:
            for (x1, y1) in positions[i + 1]:
                ax.plot([x0, x1], [y0, y1],
                        color=EDGE_COLOR, lw=EDGE_LW, alpha=EDGE_ALPHA,
                        zorder=1)

    # ─ annotate one representative edge with W1 ─────────────────────────────
    # first visible input → first visible hidden-1 node. place the label
    # along the midpoint, slightly off the line so it stays readable.
    (xa, ya), (xb, yb) = positions[0][0], positions[1][0]
    mx, my = (xa + xb) / 2.0, (ya + yb) / 2.0
    ax.text(mx, my + 0.18, r"$W_1$",
            ha="center", va="bottom", fontsize=10,
            color="#2c3e50", zorder=3)

    # ─ nodes ────────────────────────────────────────────────────────────────
    for layer_idx, layer in enumerate(LAYERS):
        for (x, y) in positions[layer_idx]:
            circ = Circle((x, y), radius=NODE_RADIUS,
                          facecolor=NODE_FILL, edgecolor=NODE_EDGE,
                          lw=NODE_LW, zorder=2)
            ax.add_patch(circ)

        # vertical ellipsis below the lowest visible node
        if layer["show_ellipsis"]:
            x_ell = layer_idx * X_SPACING
            y_ell = positions[layer_idx][-1][1] - ELLIPSIS_DY
            ax.text(x_ell, y_ell, r"$\vdots$",
                    ha="center", va="center", fontsize=18,
                    color=NODE_EDGE, zorder=2)

    # ─ small "+b1" near the first hidden node ───────────────────────────────
    (xh1, yh1) = positions[1][0]
    ax.text(xh1 + NODE_RADIUS + 0.05, yh1 + NODE_RADIUS + 0.05,
            r"$+\,b_1$",
            ha="left", va="bottom", fontsize=9,
            color="#2c3e50", zorder=3)

    # ─ per-layer captions beneath the column ────────────────────────────────
    # pick a y for captions that clears the ellipsis below every column.
    max_visible = max(layer["n_visible"] for layer in LAYERS)
    bottom_visible_y = -(max_visible - 1) * Y_SPACING / 2.0
    caption_y = bottom_visible_y - ELLIPSIS_DY - 0.55
    for layer_idx, layer in enumerate(LAYERS):
        ax.text(layer_idx * X_SPACING, caption_y, layer["label"],
                ha="center", va="top", fontsize=10, color="#1f1f1f")

    # ─ axes cosmetics ───────────────────────────────────────────────────────
    ax.set_aspect("equal")
    # x range with a little margin either side
    x_min = -X_SPACING * 0.45
    x_max = (len(LAYERS) - 1) * X_SPACING + X_SPACING * 0.45
    ax.set_xlim(x_min, x_max)
    top_y = (max_visible - 1) * Y_SPACING / 2.0 + NODE_RADIUS + 0.3
    ax.set_ylim(caption_y - 1.0, top_y)
    ax.axis("off")

    fig.tight_layout()

    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, "mlp_schematic.pdf")
    png = os.path.join(out_dir, "mlp_schematic.png")
    fig.savefig(pdf, format="pdf", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=200, bbox_inches="tight")
    print(f"Saved vector PDF : {pdf}")
    print(f"Saved PNG (200dpi): {png}")


if __name__ == "__main__":
    main()
