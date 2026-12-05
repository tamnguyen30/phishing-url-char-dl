"""Report figures from the per-run result files written by train.py.

  python plot_results.py results_registrable
  -> results_registrable/figures/model_comparison.png   F1 / AUROC per model and input (mean +/- std over seeds)
     results_registrable/figures/training_curves.png    validation AUROC per epoch (neural models)
     results_registrable/figures/robustness.png         phishing recall on disguised URLs
     results_registrable/figures/ablation.png           CNN kernel-width / dropout ablation (if run)

Only full runs are used; --include_debug also plots --max_rows trial runs (for checking the code).
"""
import argparse
import glob
import json
import os

import numpy as np

MODELS = ["tfidf_lr", "charcnn", "bilstm", "transformer"]
MODEL_LABELS = {"tfidf_lr": "TF-IDF + LR", "charcnn": "CharCNN", "bilstm": "BiLSTM", "transformer": "Transformer"}
# fixed categorical order (validated for colour-vision deficiency); colour follows the model, never its rank
MODEL_COLORS = {"tfidf_lr": "#2a78d6", "charcnn": "#eb6834", "bilstm": "#1baf7a", "transformer": "#eda100"}
NORM_ORDER = ["none", "strip", "host"]
DEFAULT_KERNELS, DEFAULT_DROPOUT = [3, 5, 7], 0.3
# (layers, feed-forward width, embedding size, max epochs) of the Transformer reported as main;
# the default 2-layer / 64-d / 15-epoch Transformer is the one with results on all inputs and seeds
TRANSFORMER_MAIN = (2, 128, 64, 15)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 10,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
    })


def load_runs(result_dir, include_debug=False):
    runs = []
    for f in sorted(glob.glob(os.path.join(result_dir, "*.json"))):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        if "args" not in r or (r["args"].get("max_rows") and not include_debug):
            continue
        r["_file"] = f
        runs.append(r)
    return runs


def is_main_config(a):
    """True for the default settings of each model, False for ablation runs."""
    if a["model"] == "tfidf_lr":
        return True
    if a["model"] == "charcnn" and list(a.get("kernels", DEFAULT_KERNELS)) != DEFAULT_KERNELS:
        return False
    if a["model"] == "transformer":  # the reported Transformer is the default configuration (TRANSFORMER_MAIN)
        return ((a.get("tf_layers", 2), a.get("tf_ff", 128), a.get("emb_dim", 64), a.get("epochs", 15))
                == TRANSFORMER_MAIN and a.get("dropout", DEFAULT_DROPOUT) == DEFAULT_DROPOUT)
    return (a.get("dropout", DEFAULT_DROPOUT) == DEFAULT_DROPOUT and a.get("emb_dim", 64) == 64
            and a.get("epochs", 15) == 15)


def _norms(runs):
    present = {r["args"]["normalize"] for r in runs}
    return [n for n in NORM_ORDER if n in present]


def _models(runs):
    present = {r["args"]["model"] for r in runs}
    return [m for m in MODELS if m in present]


def _grouped_bars(ax, groups, models, values, errors=None, label_fmt=None):
    """Bars grouped by `groups`, one colour per model; values[g][m] may be missing."""
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(groups))
    for i, m in enumerate(models):
        ys = [values.get(g, {}).get(m, np.nan) for g in groups]
        es = [errors.get(g, {}).get(m, 0) for g in groups] if errors else None
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, ys, width * 0.92, yerr=es, color=MODEL_COLORS[m], label=MODEL_LABELS[m],
                      error_kw=dict(ecolor=MUTED, elinewidth=0.8, capsize=2))
        if label_fmt:
            for b, y, e in zip(bars, ys, es or [0] * len(ys)):
                if not np.isnan(y):  # horizontal, just above the error bar so they don't overlap it
                    ax.text(b.get_x() + b.get_width() / 2, y + e + 0.003, label_fmt.format(y),
                            ha="center", va="bottom", fontsize=5, color=MUTED)
    ax.set_xticks(x, groups)
    return ax


def model_comparison(runs, path):
    import matplotlib.pyplot as plt
    main = [r for r in runs if is_main_config(r["args"])]
    norms, models = _norms(main), _models(main)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, metric, title in zip(axes, ("f1", "auroc"), ("F1 (phishing class)", "AUROC")):
        mean, std = {}, {}
        for n in norms:
            for m in models:
                v = [r["test"][metric] for r in main if r["args"]["normalize"] == n and r["args"]["model"] == m]
                if v:
                    mean.setdefault(n, {})[m], std.setdefault(n, {})[m] = np.mean(v), np.std(v)
        _grouped_bars(ax, norms, models, mean, std, label_fmt="{:.3f}")
        lo = min(v for d in mean.values() for v in d.values())
        ax.set_ylim(max(0, lo - 0.08), 1.025)  # headroom for the value labels
        ax.set_title(title); ax.set_xlabel("URL input")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Test performance by model and URL input (mean ± std over seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.legend(handles, labels, loc="lower center", ncol=len(models), fontsize=8)
    fig.savefig(path, dpi=200); plt.close(fig)


def training_curves(runs, path):
    import matplotlib.pyplot as plt
    neural = [r for r in runs if r["args"]["model"] != "tfidf_lr" and is_main_config(r["args"])
              and r["extra"].get("curve")]
    if not neural:
        return False
    seed = min(r["args"]["seed"] for r in neural)
    norms = _norms(neural)
    fig, axes = plt.subplots(1, len(norms), figsize=(3.6 * len(norms), 3), squeeze=False)
    for ax, n in zip(axes[0], norms):
        for m in _models(neural):
            for r in neural:
                a = r["args"]
                if a["normalize"] == n and a["model"] == m and a["seed"] == seed:
                    c = r["extra"]["curve"]
                    ax.plot([e["epoch"] for e in c], [e["val_auroc"] for e in c], color=MODEL_COLORS[m],
                            linewidth=2, marker="o", markersize=3, label=MODEL_LABELS[m])
        ax.set_title(f"input: {n}"); ax.set_xlabel("epoch"); ax.set_ylabel("validation AUROC")
        ax.grid(axis="x", visible=False)
        ax.xaxis.get_major_locator().set_params(integer=True)  # whole epochs only
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"Validation AUROC during training (seed {seed}; early stopping on this curve)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return True


def robustness(runs, path):
    import matplotlib.pyplot as plt
    # raw URLs are left out: the formatting shortcut makes recall ~0.99 under every disguise
    rob = [r for r in runs if is_main_config(r["args"]) and r["extra"].get("robustness")
           and r["args"]["normalize"] != "none"]
    if not rob:
        return False
    conditions = list(rob[0]["extra"]["robustness"])
    norms, models = _norms(rob), _models(rob)
    fig, axes = plt.subplots(len(norms), 1, figsize=(9, 2.9 * len(norms)), squeeze=False)
    for ax, n in zip(axes[:, 0], norms):
        mean = {}
        for c in conditions:
            for m in models:
                v = [r["extra"]["robustness"][c]["phish_recall"] for r in rob
                     if r["args"]["normalize"] == n and r["args"]["model"] == m]
                if v:
                    mean.setdefault(c, {})[m] = np.mean(v)
        _grouped_bars(ax, conditions, models, mean)
        ax.set_ylim(0, 1.08); ax.set_ylabel("phishing recall"); ax.set_title(f"input: {n}")
        ax.tick_params(axis="x", labelsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Share of phishing URLs still detected after disguises (no retraining; mean over seeds)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.legend(handles, labels, loc="lower center", ncol=len(models), fontsize=8)
    fig.savefig(path, dpi=200); plt.close(fig)
    return True


def ablation(runs, path):
    import matplotlib.pyplot as plt
    cnn = [r for r in runs if r["args"]["model"] == "charcnn"]
    configs = sorted({(tuple(r["args"].get("kernels", DEFAULT_KERNELS)), r["args"].get("dropout", DEFAULT_DROPOUT))
                      for r in cnn}, key=lambda kd: (len(kd[0]), kd[0], kd[1]))
    if len(configs) < 2:
        return False
    # only inputs where the ablation was run (more than the main configuration)
    norms = [n for n in _norms(cnn) if len({(tuple(r["args"].get("kernels", DEFAULT_KERNELS)),
                                             r["args"].get("dropout", DEFAULT_DROPOUT))
                                            for r in cnn if r["args"]["normalize"] == n}) > 1]
    fig, axes = plt.subplots(1, len(norms), figsize=(3.8 * len(norms), 3), squeeze=False)
    for ax, n in zip(axes[0], norms):
        labels, means, stds = [], [], []
        for k, d in configs:
            v = [r["test"]["f1"] for r in cnn if r["args"]["normalize"] == n
                 and tuple(r["args"].get("kernels", DEFAULT_KERNELS)) == k and r["args"].get("dropout", DEFAULT_DROPOUT) == d]
            if v:
                labels.append(f"k={','.join(map(str, k))}\ndrop={d:g}"); means.append(np.mean(v)); stds.append(np.std(v))
        main = [i for i, l in enumerate(labels) if l == "k=3,5,7\ndrop=0.3"]
        colors = [MODEL_COLORS["charcnn"] if i in main else "#f5b49a" for i in range(len(labels))]
        ax.bar(range(len(labels)), means, 0.6, yerr=stds, color=colors,
               error_kw=dict(ecolor=MUTED, elinewidth=0.8, capsize=2))
        for i, y in enumerate(means):
            ax.text(i, y + stds[i] + 0.001, f"{y:.3f}", ha="center", va="bottom", fontsize=7, color=MUTED)
        ax.set_xticks(range(len(labels)), labels, fontsize=7)
        ax.set_ylim(max(0, min(means) - 0.05), min(1, max(means) + 0.03))
        ax.set_title(f"input: {n}"); ax.set_ylabel("test F1")
    fig.suptitle("CharCNN ablation: kernel widths and dropout (dark bar = main configuration)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return True


def main(result_dir, include_debug=False):
    style()
    runs = load_runs(result_dir, include_debug)
    if not runs:
        raise SystemExit(f"no result files in {result_dir}/ (use --include_debug for trial runs)")
    out = os.path.join(result_dir, "figures")
    os.makedirs(out, exist_ok=True)
    made = ["model_comparison.png"]
    model_comparison(runs, os.path.join(out, "model_comparison.png"))
    for name, fn in (("training_curves.png", training_curves), ("robustness.png", robustness),
                     ("ablation.png", ablation)):
        if fn(runs, os.path.join(out, name)):
            made.append(name)
    print(f"wrote {out}/: " + ", ".join(made))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default="results_registrable")
    ap.add_argument("--include_debug", action="store_true")
    a = ap.parse_args()
    main(a.results, a.include_debug)
