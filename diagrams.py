"""Architecture and pipeline diagrams for the report (vector PDF for Overleaf, PNG for slides).

Every size below matches train.py / tfidf_baseline.py / frozen_splits.py; parameter counts are
computed from the actual PyTorch modules, so the figures cannot drift from the code.

  python diagrams.py            -> docs/architecture/{pipeline,models}.{pdf,png}
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, EDGE = "#0b0b0b", "#52514e", "#8a8984"
SHARED = "#f0efec"                      # neutral fill for stages shared by all models
TINT = {"tfidf_lr": "#d5e4f7", "charcnn": "#fbdccf", "bilstm": "#cdeee1", "transformer": "#fbe8bf"}
ACCENT = {"tfidf_lr": "#2a78d6", "charcnn": "#eb6834", "bilstm": "#1baf7a", "transformer": "#c98500"}


from plot_results import TRANSFORMER_MAIN
TF_LAYERS, TF_FF, TF_EMB, TF_EPOCHS = TRANSFORMER_MAIN
TF_HEADS = 4


def param_counts():
    from types import SimpleNamespace
    import train
    count = lambda m, a: sum(p.numel() for p in train.build(m, a).parameters())
    base = SimpleNamespace(emb_dim=64, kernels=[3, 5, 7], dropout=0.3, max_len=200)
    tf = SimpleNamespace(emb_dim=TF_EMB, kernels=[3, 5, 7], dropout=0.3, max_len=200, tf_layers=TF_LAYERS,
                         tf_ff=TF_FF)
    return dict(charcnn=count("charcnn", base), bilstm=count("bilstm", base), transformer=count("transformer", tf))


class Canvas:
    def __init__(self, ax, lh):
        self.ax, self.lh = ax, lh          # lh = text line height in data units

    def box(self, cx, cy, w, h, title, sub=None, fill=SHARED, edge=EDGE, size=7.0, sub_size=6.0, bold=False):
        self.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                         boxstyle="round,pad=0,rounding_size=0.1",
                                         linewidth=0.8, edgecolor=edge, facecolor=fill))
        lines = [(title, size, INK, "bold" if bold else "normal")]
        lines += [(s, sub_size, MUTED, "normal") for s in (sub.split("\n") if sub else [])]
        heights = [self.lh * (1.0 if i == 0 else 0.9) for i in range(len(lines))]
        y = cy + sum(heights) / 2 - heights[0] / 2
        for (text, sz, color, weight), hgt in zip(lines, heights):
            self.ax.text(cx, y, text, ha="center", va="center", fontsize=sz, color=color, fontweight=weight)
            y -= hgt
        return (cx, cy, w, h)

    def arrow(self, x0, y0, x1, y1):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                          linewidth=0.9, color=MUTED, shrinkA=0, shrinkB=0))

    def down(self, top, bottom, x_top=None, x_bottom=None):
        self.arrow(top[0] if x_top is None else x_top, top[1] - top[3] / 2,
                   bottom[0] if x_bottom is None else x_bottom, bottom[1] + bottom[3] / 2)

    def label(self, x, y, text, color=MUTED, size=6.0, **kw):
        self.ax.text(x, y, text, ha=kw.pop("ha", "center"), va="center", fontsize=size, color=color, **kw)


# --------------------------------------------------------------------------- neural model figure
Y = dict(title=11.15, inp=10.35, enc=9.35, emb=8.35, cat=3.45, drop=2.65, fc=1.8, params=1.1)


def head(c, x, w, d=64):
    inp = c.box(x, Y["inp"], w, 0.7, "Input URL (normalized)", "e.g. paypa1-secure.com/login", fill="white")
    enc = c.box(x, Y["enc"], w, 0.7, "Character encoding", "ASCII → id;  pad / truncate to L = 200")
    c.down(inp, enc)
    emb = c.box(x, Y["emb"], w, 0.7, f"Embedding  97 → {d}", f"B × 200 × {d}")
    c.down(enc, emb)
    return emb


def tail(c, x, w, prev, d_in, model, params):
    drop = c.box(x, Y["drop"], w, 0.5, "Dropout  p = 0.3")
    c.down(prev, drop)
    fc = c.box(x, Y["fc"], w, 0.7, f"Linear {d_in} → 1  +  sigmoid", "p(phishing)", fill="white", edge=ACCENT[model])
    c.down(drop, fc)
    c.label(x, Y["params"], f"{params:,} parameters", color=ACCENT[model], size=6.6, fontweight="bold")


def cnn(c, x, w, params):
    t, a = TINT["charcnn"], ACCENT["charcnn"]
    emb = head(c, x, w)
    bw, gap = (w - 0.24) / 3, 0.12
    pools = []
    for i, k in enumerate((3, 5, 7)):
        bx = x - w / 2 + bw / 2 + i * (bw + gap)
        conv = c.box(bx, 6.75, bw, 1.15, f"Conv1d", f"width {k}\n128 filters\n+ ReLU", fill=t, edge=a,
                     size=6.6, sub_size=5.8)
        c.arrow(emb[0], emb[1] - emb[3] / 2, bx, 6.75 + 0.575)
        pool = c.box(bx, 5.25, bw, 0.85, "Max pool", "over 200\n→ 128", fill=t, edge=a, size=6.4, sub_size=5.8)
        c.down(conv, pool)
        pools.append(pool)
    cat = c.box(x, Y["cat"], w, 0.7, "Concatenate", "3 × 128 → 384", fill=t, edge=a)
    for p in pools:
        c.arrow(p[0], p[1] - p[3] / 2, x, Y["cat"] + 0.35)
    tail(c, x, w, cat, 384, "charcnn", params)
    c.label(x, Y["title"], "(a) CharCNN", color=INK, size=8.5, fontweight="bold")


def bilstm(c, x, w, params):
    t, a = TINT["bilstm"], ACCENT["bilstm"]
    emb = head(c, x, w)
    cy, h = 6.55, 1.6
    c.ax.add_patch(FancyBboxPatch((x - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                  linewidth=0.8, edgecolor=a, facecolor=t))
    c.label(x, cy + h / 2 - 0.27, "Bidirectional LSTM", color=INK, size=7.0)
    hw = (w - 0.36) / 2
    c.box(x - hw / 2 - 0.06, cy - 0.17, hw, 0.85, "Forward →", "reads left\nto right, 128", fill="white", edge=a,
          size=6.4, sub_size=5.8)
    c.box(x + hw / 2 + 0.06, cy - 0.17, hw, 0.85, "← Backward", "reads right\nto left, 128", fill="white", edge=a,
          size=6.4, sub_size=5.8)
    lstm = (x, cy, w, h)
    c.down(emb, lstm)
    pool = c.box(x, 4.9, w, 0.85, "Max over time steps", "concat states\nB × 200 × 256 → 256", fill=t, edge=a)
    c.down(lstm, pool)
    vec = c.box(x, Y["cat"], w, 0.7, "URL vector", "256", fill=t, edge=a)
    c.down(pool, vec)
    tail(c, x, w, vec, 256, "bilstm", params)
    c.label(x, Y["title"], "(b) BiLSTM", color=INK, size=8.5, fontweight="bold")


def transformer(c, x, w, params):
    t, a = TINT["transformer"], ACCENT["transformer"]
    d = TF_EMB
    emb = head(c, x, w, d)
    pos = c.box(x, 7.5, w, 0.5, f"+ position embedding  200 → {d}", fill=t, edge=a, size=6.6)
    c.down(emb, pos)
    top, bot = 7.05, 3.95
    c.ax.add_patch(FancyBboxPatch((x - w / 2, bot), w, top - bot, boxstyle="round,pad=0,rounding_size=0.1",
                                  linewidth=0.8, edgecolor=a, facecolor=t))
    iw = w - 0.3
    mha = c.box(x, 6.5, iw, 0.72, "Multi-head self-attention", f"{TF_HEADS} heads × {d // TF_HEADS} dims, pads masked",
                fill="white", edge=a, size=6.4, sub_size=5.6)
    an1 = c.box(x, 5.8, iw, 0.34, "Add & LayerNorm", fill="white", edge=a, size=6.0)
    ff = c.box(x, 5.13, iw, 0.62, f"Feed-forward  {d} → {TF_FF} → {d}", "ReLU, dropout 0.1", fill="white", edge=a,
               size=6.4, sub_size=5.6)
    an2 = c.box(x, 4.47, iw, 0.34, "Add & LayerNorm", fill="white", edge=a, size=6.0)
    c.arrow(pos[0], pos[1] - pos[3] / 2, x, 6.5 + 0.36)
    c.down(mha, an1); c.down(an1, ff); c.down(ff, an2)
    c.label(x + w / 2 - 0.12, bot + 0.15, f"× {TF_LAYERS} layers", color=a, size=6.2, fontweight="bold", ha="right")
    pool = c.box(x, Y["cat"], w, 0.7, "Masked mean pool", f"B × 200 × {d} → {d}", fill=t, edge=a)
    c.arrow(x, bot, x, Y["cat"] + 0.35)
    tail(c, x, w, pool, d, "transformer", params)
    c.label(x, Y["title"], "(c) Character Transformer", color=INK, size=8.5, fontweight="bold")


def models_figure(path_base, params):
    fig, ax = plt.subplots(figsize=(7.16, 5.0))       # IEEE double-column width
    ax.set_xlim(0, 15); ax.set_ylim(0.25, 11.5); ax.axis("off")
    c = Canvas(ax, lh=0.27)
    w = 4.5
    cnn(c, 2.45, w, params["charcnn"])
    bilstm(c, 7.5, w, params["bilstm"])
    transformer(c, 12.55, w, params["transformer"])
    c.label(7.5, 0.5, "Shared training: binary cross-entropy · Adam, lr 10⁻³ · batch 256 · early stopping (patience 3) "
            f"on validation AUROC · ≤ 15 epochs (Transformer ≤ {TF_EPOCHS}).   B = batch size.", size=6.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# --------------------------------------------------------------------------- pipeline figure
def pipeline_figure(path_base):
    fig, ax = plt.subplots(figsize=(7.16, 2.9))
    ax.set_xlim(0, 21); ax.set_ylim(0, 8.5); ax.axis("off")
    c = Canvas(ax, lh=0.36)
    y, h = 6.0, 3.0
    s1 = c.box(1.5, y, 2.9, h, "Dataset", "PhiUSIIL (UCI)\n235,795 URLs\nURL + label", fill="white")
    s2 = c.box(4.85, y, 2.9, h, "Clean", "drop missing\ntrim spaces\nremove exact\nduplicates\n→ 235,370")
    s3 = c.box(8.65, y, 3.9, h, "Frozen domain split", "by registrable domain,\nno site in two parts\n"
               "train  166,319\nval  35,457\ntest  33,594")
    s4 = c.box(12.45, y, 2.9, h, "Normalize", "strip: remove\nscheme + www.\nhost: hostname\nonly")
    for a_, b_ in ((s1, s2), (s2, s3), (s3, s4)):
        c.arrow(a_[0] + a_[2] / 2, y, b_[0] - b_[2] / 2, y)
    mx, mw = 17.95, 4.6
    models = [("tfidf_lr", "TF-IDF + LR (baseline)", "char 2–5-grams"),
              ("charcnn", "CharCNN", "parallel widths 3, 5, 7"),
              ("bilstm", "BiLSTM", "128 units per direction"),
              ("transformer", "Character Transformer", f"{TF_LAYERS} layers, {TF_HEADS} heads")]
    ys = [y + 1.2 - i * 0.8 for i in range(4)]
    gx0, gx1, gy0, gy1 = mx - mw / 2 - 0.2, mx + mw / 2 + 0.2, ys[-1] - 0.55, ys[0] + 1.05
    ax.add_patch(FancyBboxPatch((gx0, gy0), gx1 - gx0, gy1 - gy0, boxstyle="round,pad=0,rounding_size=0.1",
                                linewidth=0.8, edgecolor=EDGE, facecolor="none", linestyle=(0, (3, 2))))
    c.label(mx, gy1 - 0.3, "4 models × 3 seeds", color=INK, size=6.6, fontweight="bold")
    for (m, name, sub), yy in zip(models, ys):
        c.box(mx, yy, mw, 0.7, name, sub, fill=TINT[m], edge=ACCENT[m], size=6.2, sub_size=5.4)
    c.arrow(s4[0] + s4[2] / 2, y, gx0, y)
    ey = 1.15
    evals = [(4.2, "Test metrics", "precision, recall, F1,\nAUROC, AUPRC\nmean ± std over seeds"),
             (10.5, "Robustness (no retraining)", "disguised phishing URLs:\nhomoglyph, insert, swap,\n"
                                                  "drop digits, .com ending"),
             (16.8, "Error analysis", "confusion matrices,\nmiss rate by URL trait,\nURLs missed by all")]
    for ex, title, sub in evals:
        c.box(ex, ey, 5.2, 2.0, title, sub, fill="white", size=6.8, sub_size=5.9)
        c.arrow(mx, gy0, ex, ey + 1.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# --------------------------------------------------------------------------- system architecture (icon style)
HEADER = "#fbe8bf"      # yellow header labels
MODULE_IN = "#dce9f7"   # light blue module bar
MODULE_OUT = "#d9f0e6"  # light green module bar
ICON = "#3d3c39"


def _icon_db(ax, cx, cy, s, col="#2a78d6"):
    from matplotlib.patches import Ellipse, Rectangle
    w, h, e = 0.62 * s, 0.62 * s, 0.2 * s
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=col, edgecolor="none"))
    for yy in (cy - h / 2, cy - h / 6, cy + h / 6):
        ax.add_patch(Ellipse((cx, yy), w, e, facecolor=col, edgecolor="white", linewidth=0.8))
    ax.add_patch(Ellipse((cx, cy + h / 2), w, e, facecolor="#8fb8ea", edgecolor="white", linewidth=0.8))


def _icon_gear(ax, cx, cy, s, col=ICON, r=None):
    import numpy as np
    from matplotlib.patches import Circle, Polygon
    r = r or 0.32 * s
    n, pts = 8, []
    for i in range(n * 4):
        a = 2 * np.pi * i / (n * 4)
        rr = r if (i % 4) in (0, 1) else r * 0.75
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="none"))
    ax.add_patch(Circle((cx, cy), r * 0.33, facecolor="white", edgecolor="none"))


def _icon_doc(ax, cx, cy, s, col=ICON, accent="#2a78d6"):
    from matplotlib.patches import Polygon, Rectangle
    w, h, f = 0.5 * s, 0.66 * s, 0.14 * s
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h - f), (x0 + w - f, y0 + h), (x0, y0 + h)],
                         closed=True, facecolor="white", edgecolor=col, linewidth=0.9))
    for i, frac in enumerate((0.75, 0.55, 0.35, 0.15)):
        lw = w * (0.7 if i % 2 else 0.55)
        ax.add_patch(Rectangle((x0 + 0.1 * s, y0 + frac * h), lw, 0.035 * s,
                               facecolor=accent if i == 1 else col, edgecolor="none"))


def _icon_globe(ax, cx, cy, s, col="#1baf7a"):
    from matplotlib.patches import Circle, Ellipse
    r = 0.3 * s
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=col, linewidth=1.1))
    ax.add_patch(Ellipse((cx, cy), r, 2 * r, facecolor="none", edgecolor=col, linewidth=0.8))
    for dy in (-0.45 * r, 0, 0.45 * r):
        half = (r ** 2 - dy ** 2) ** 0.5
        ax.plot([cx - half, cx + half], [cy + dy, cy + dy], color=col, linewidth=0.8)


def _icon_split(ax, cx, cy, s):
    from matplotlib.patches import Rectangle
    w, h = 0.8 * s, 0.16 * s
    x0 = cx - w / 2
    for frac, col, lab in ((0.70, "#2a78d6", "train"), (0.15, "#eb6834", "val"), (0.15, "#1baf7a", "test")):
        ax.add_patch(Rectangle((x0, cy - h / 2), w * frac - 0.02 * s, h, facecolor=col, edgecolor="none"))
        x0 += w * frac
    # domain groups (small squares) each land in exactly one partition
    for i in range(4):
        ax.add_patch(Rectangle((cx - w / 2 + 0.04 * s + i * 0.12 * s, cy + 0.16 * s), 0.08 * s, 0.08 * s,
                               facecolor="#2a78d6", edgecolor="none"))
    ax.add_patch(Rectangle((cx + 0.17 * s, cy + 0.16 * s), 0.08 * s, 0.08 * s, facecolor="#eb6834", edgecolor="none"))
    ax.add_patch(Rectangle((cx + 0.29 * s, cy + 0.16 * s), 0.08 * s, 0.08 * s, facecolor="#1baf7a", edgecolor="none"))


def _icon_browser(ax, cx, cy, s, col=ICON):
    from matplotlib.patches import Circle, Rectangle
    w, h = 0.84 * s, 0.56 * s
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="white", edgecolor=col, linewidth=0.9))
    ax.add_patch(Rectangle((x0, y0 + h - 0.12 * s), w, 0.12 * s, facecolor=col, edgecolor="none"))
    for i in range(3):
        ax.add_patch(Circle((x0 + 0.07 * s + i * 0.07 * s, y0 + h - 0.06 * s), 0.018 * s, facecolor="white"))
    fs = 1.55 * s
    ty1, ty2 = y0 + h * 0.52, y0 + h * 0.2
    t = ax.text(cx, ty1, "https://www.", fontsize=fs, color="#d03b3b", ha="center", va="center")
    ax.plot([cx - 0.24 * s, cx + 0.24 * s], [ty1, ty1], color="#d03b3b", linewidth=0.9)
    ax.text(cx, ty2, "site.com/login", fontsize=fs, color=INK, ha="center", va="center")


def _icon_cnn(ax, cx, cy, s, col="#eb6834"):
    from matplotlib.patches import Rectangle
    n, cell = 7, 0.11 * s
    x0 = cx - n * cell / 2
    for row in range(3):
        for i in range(n):
            on = 2 <= i <= 4
            ax.add_patch(Rectangle((x0 + i * cell, cy - 0.15 * s + row * cell), cell * 0.88, cell * 0.88,
                                   facecolor=col if on else "#f3cdbd", edgecolor="none"))
    ax.add_patch(Rectangle((x0 + 2 * cell - 0.02 * s, cy - 0.17 * s), 3 * cell + 0.02 * s, 3 * cell + 0.03 * s,
                           facecolor="none", edgecolor=INK, linewidth=0.9))


def _icon_lstm(ax, cx, cy, s, col="#1baf7a"):
    from matplotlib.patches import Circle
    xs = [cx - 0.3 * s + i * 0.2 * s for i in range(4)]
    for x in xs:
        ax.add_patch(Circle((x, cy), 0.065 * s, facecolor=col, edgecolor="none"))
    for x0, x1 in zip(xs, xs[1:]):
        ax.add_patch(FancyArrowPatch((x0 + 0.07 * s, cy + 0.12 * s), (x1 - 0.07 * s, cy + 0.12 * s),
                                     arrowstyle="-|>", mutation_scale=4, color=ICON, linewidth=0.7))
        ax.add_patch(FancyArrowPatch((x1 - 0.07 * s, cy - 0.12 * s), (x0 + 0.07 * s, cy - 0.12 * s),
                                     arrowstyle="-|>", mutation_scale=4, color=ICON, linewidth=0.7))


def _icon_attention(ax, cx, cy, s, col="#c98500"):
    from matplotlib.patches import Circle
    xs = [cx - 0.27 * s + i * 0.18 * s for i in range(4)]
    for xa in xs:
        for xb in xs:
            ax.plot([xa, xb], [cy - 0.15 * s, cy + 0.15 * s], color=col, linewidth=0.5, alpha=0.7)
    for x in xs:
        for y in (cy - 0.15 * s, cy + 0.15 * s):
            ax.add_patch(Circle((x, y), 0.05 * s, facecolor=col, edgecolor="white", linewidth=0.5))


def _icon_chart(ax, cx, cy, s, col=ICON):
    from matplotlib.patches import Rectangle
    base = cy - 0.25 * s
    for i, (hh, c_) in enumerate(zip((0.32, 0.4, 0.42, 0.28), ("#2a78d6", "#eb6834", "#1baf7a", "#eda100"))):
        ax.add_patch(Rectangle((cx - 0.3 * s + i * 0.16 * s, base), 0.12 * s, hh * s, facecolor=c_,
                               edgecolor="none"))
    ax.plot([cx - 0.34 * s, cx + 0.34 * s], [base, base], color=col, linewidth=0.9)


def _icon_shield(ax, cx, cy, s, col="#6250d6"):
    from matplotlib.patches import Polygon
    w, h = 0.5 * s, 0.6 * s
    pts = [(cx - w / 2, cy + h / 2), (cx + w / 2, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2),
           (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="none"))
    ax.plot([cx - 0.11 * s, cx - 0.02 * s, cx + 0.13 * s], [cy + 0.02 * s, cy - 0.08 * s, cy + 0.12 * s],
            color="white", linewidth=1.3)


def _icon_magnifier(ax, cx, cy, s, col=ICON):
    from matplotlib.patches import Circle
    r = 0.19 * s
    ax.add_patch(Circle((cx - 0.06 * s, cy + 0.06 * s), r, facecolor="#fde2e2", edgecolor=col, linewidth=1.2))
    ax.plot([cx + 0.07 * s, cx + 0.25 * s], [cy - 0.07 * s, cy - 0.25 * s], color=col, linewidth=2.2,
            solid_capstyle="round")
    ax.text(cx - 0.06 * s, cy + 0.06 * s, "✗", ha="center", va="center", fontsize=5.5, color="#d03b3b")


def _card(ax, x0, y0, w, h, header, icon, sub=None, s=1.4):
    """White card with a yellow header label on top (like a module card)."""
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.08", linewidth=0.8,
                                edgecolor=EDGE, facecolor="white"))
    hh = 0.55
    ax.add_patch(FancyBboxPatch((x0 + 0.1, y0 + h - 0.1 - hh), w - 0.2, hh,
                                boxstyle="round,pad=0,rounding_size=0.06", linewidth=0.6, edgecolor="#d9b86a",
                                facecolor=HEADER))
    ax.text(x0 + w / 2, y0 + h - 0.1 - hh / 2, header, ha="center", va="center", fontsize=5.6, color=INK,
            fontweight="bold")
    icon_y = y0 + (h - hh - 0.1) / 2 + (0.4 if sub else 0)
    icon(ax, x0 + w / 2, icon_y, s)
    if sub:
        ax.text(x0 + w / 2, y0 + 0.5, sub, ha="center", va="center", fontsize=4.8, color=MUTED, linespacing=1.15)
    return (x0, y0, w, h)


def _module_bar(ax, x0, y0, w, h, text, fill):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.08", linewidth=0.8,
                                edgecolor=EDGE, facecolor=fill))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", rotation=90, fontsize=6.8, color=INK,
            fontweight="bold")


def _arrow(ax, p0, p1, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, linewidth=1.0, color=MUTED,
                                 shrinkA=0, shrinkB=0, **kw))


def system_figure(path_base):
    fig, ax = plt.subplots(figsize=(7.16, 3.35))
    ax.set_xlim(0, 25); ax.set_ylim(0, 11.6); ax.set_aspect("equal"); ax.axis("off")

    # input side: dataset -> preprocessing
    ds = _card(ax, 0.2, 6.5, 3.6, 4.4, "URL Dataset", _icon_db, "PhiUSIIL (UCI)\n235,795 URLs", s=2.2)
    pre = _card(ax, 0.2, 0.9, 3.6, 4.4, "Preprocessing", _icon_gear, "clean + deduplicate\n→ 235,370 URLs", s=2.2)
    _arrow(ax, (2.0, 6.5), (2.0, 5.3))

    # leakage-control module bar
    _module_bar(ax, 4.4, 0.9, 1.0, 10.0, "Leakage Control Module", MODULE_IN)
    _arrow(ax, (3.8, 3.1), (4.4, 3.1))

    # top row: domain grouping -> frozen split -> normalization
    top_y, top_h, cw = 6.5, 4.4, 4.0
    xs = [6.0, 10.6, 15.2]
    g = _card(ax, xs[0], top_y, cw, top_h, "Domain Grouping", _icon_globe, "registrable domain\nlogin.x.com = x.com",
              s=2.2)
    sp = _card(ax, xs[1], top_y, cw, top_h, "Frozen Split", _icon_split, "train / val / test\n166k / 35k / 34k",
               s=2.4)
    nm = _card(ax, xs[2], top_y, cw, top_h, "Normalization", _icon_browser, "strip: no scheme, www.\n"
                                                                           "host: hostname only", s=2.4)
    _arrow(ax, (5.4, 8.7), (6.0, 8.7))
    _arrow(ax, (xs[0] + cw, 8.7), (xs[1], 8.7))
    _arrow(ax, (xs[1] + cw, 8.7), (xs[2], 8.7))

    # detection container with four models
    cx0, cy0, cwid, chei = 6.0, 0.9, 13.2, 5.0
    ax.add_patch(FancyBboxPatch((cx0, cy0), cwid, chei, boxstyle="round,pad=0,rounding_size=0.1", linewidth=0.9,
                                edgecolor=EDGE, facecolor="#fbfbfa"))
    lab_w = 12.2
    ax.add_patch(FancyBboxPatch((cx0 + (cwid - lab_w) / 2, cy0 - 0.35), lab_w, 0.7,
                                boxstyle="round,pad=0,rounding_size=0.06", linewidth=0.7, edgecolor="#d9b86a",
                                facecolor=HEADER))
    ax.text(cx0 + cwid / 2, cy0, "Phishing URL Detection with Character-Level Models", ha="center", va="center",
            fontsize=5.6, color=INK, fontweight="bold")
    models = [(_icon_doc, "TF-IDF + LR", "baseline\nchar 2–5-grams"),
              (_icon_cnn, "CharCNN", "widths 3, 5, 7\n130k params"),
              (_icon_lstm, "BiLSTM", "2 × 128 units\n205k params"),
              (_icon_attention, "Transformer", f"{TF_LAYERS} layers, {TF_HEADS} heads\n568k params")]
    step = cwid / 4
    for i, (icon, name, sub) in enumerate(models):
        mx = cx0 + step * (i + 0.5)
        icon(ax, mx, cy0 + 3.55, 1.9)
        ax.text(mx, cy0 + 2.25, name, ha="center", va="center", fontsize=6.6, color=INK, fontweight="bold")
        ax.text(mx, cy0 + 1.35, sub, ha="center", va="center", fontsize=5.3, color=MUTED, linespacing=1.15)
    _arrow(ax, (xs[2] + cw / 2, top_y), (xs[2] + cw / 2, cy0 + chei))
    ax.text(xs[2] + cw / 2 + 0.15, top_y - 0.3, "3 seeds each", fontsize=5.2, color=MUTED, ha="left", va="center",
            style="italic")

    # evaluation module
    _module_bar(ax, 19.8, 0.9, 1.0, 10.0, "Evaluation Module", MODULE_OUT)
    _arrow(ax, (cx0 + cwid, 3.4), (19.8, 3.4))
    ev = [("Test Metrics", _icon_chart, "F1, AUROC, AUPRC"),
          ("Robustness", _icon_shield, "disguised phishing"),
          ("Error Analysis", _icon_magnifier, "missed URLs")]
    eh = 3.05
    for i, (hdr, icon, sub) in enumerate(ev):
        ey0 = 0.9 + (2 - i) * (eh + 0.42)
        _card(ax, 21.4, ey0, 3.5, eh, hdr, icon, sub, s=1.6)
        _arrow(ax, (20.8, ey0 + eh / 2), (21.4, ey0 + eh / 2))

    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/architecture")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    system_figure(os.path.join(a.out, "system"))
    pipeline_figure(os.path.join(a.out, "pipeline"))
    models_figure(os.path.join(a.out, "models"), param_counts())
    print(f"wrote {a.out}/system, pipeline and models (.pdf and .png)")
