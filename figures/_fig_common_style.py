"""one shared style + finalize helper for the dissertation figures.
format-only: sizes, fonts, PDF/vector output — no plotted values touched.
"""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext

FULL_W = 6.3      # full-width (in)
HALF_W = 3.1      # half-width (in)


def apply():
    plt.rcParams.update({
        "savefig.format": "pdf", "savefig.bbox": "tight", "savefig.dpi": 300,
        "figure.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,   # editable vector text
        "font.family": "serif", "font.size": 10,
        "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "figure.titlesize": 10, "lines.linewidth": 1.2,
    })


def finalize(fig, out_path, width=FULL_W, rasterize=False):
    """strip suptitle, enforce fonts/sizes, set width (aspect preserved), save vector PDF."""
    st = getattr(fig, "_suptitle", None)
    if st is not None:
        st.set_visible(False)                       # remove suptitle; keep panel titles
    for ax in fig.get_axes():
        if ax.xaxis.label is not None: ax.xaxis.label.set_size(10)
        if ax.yaxis.label is not None: ax.yaxis.label.set_size(10)
        ax.tick_params(labelsize=9)
        if ax.get_title():
            ax.title.set_size(10)                    # panel identifier kept, normalised
    for t in fig.findobj(mtext.Text):
        t.set_family("serif")
    w, h = fig.get_size_inches()
    if w > 0:
        fig.set_size_inches(width, h * width / w)    # width fixed, aspect preserved
    if rasterize:
        for ax in fig.get_axes():
            for coll in list(ax.collections):
                coll.set_rasterized(True)
            for ln in list(ax.get_lines()):
                ln.set_rasterized(True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    return os.path.getsize(out_path)
