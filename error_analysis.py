"""Error analysis on saved test-set predictions: confusion matrices, error rates by URL
characteristics, the most confident mistakes, and phishing URLs that every model misses.

Reads <results>/preds/*.csv (written by train.py unless --no_preds) for one seed and the
main configuration of each model (ablation runs are skipped).

  python error_analysis.py results_registrable
  -> results_registrable/analysis/confusion_matrices.png
     results_registrable/analysis/ERRORS.md
     results_registrable/analysis/errors_summary.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from plot_results import MODEL_LABELS, MODELS, NORM_ORDER, is_main_config, load_runs, style

THRESHOLD = 0.5


def url_traits(urls):
    """Simple, interpretable URL characteristics used to group the errors."""
    s = pd.Series(urls, dtype=str)
    host = s.str.split(r"[/?#]", n=1, regex=True).str[0]
    return pd.DataFrame({
        "has digit": s.str.contains(r"\d"),
        "has hyphen": s.str.contains("-", regex=False),
        "has path or query": s.str.contains(r"[/?#].", regex=True),
        "ends in .com": host.str.lower().str.endswith(".com"),
        "long (> 40 chars)": s.str.len() > 40,
    })


def load_predictions(result_dir, seed, include_debug=False):
    """{(normalize, model): DataFrame[url, y, p]} for the main config of each model at one seed."""
    out = {}
    for r in load_runs(result_dir, include_debug):
        a = r["args"]
        if a["seed"] != seed or not is_main_config(a):
            continue
        csv = os.path.join(result_dir, "preds", os.path.basename(r["_file"])[:-5] + ".csv")
        if os.path.exists(csv):
            out[(a["normalize"], a["model"])] = pd.read_csv(csv, dtype={"url": str}, keep_default_na=False)
    return out


def plot_confusions(preds, path):
    import matplotlib.pyplot as plt
    style()
    norms = [n for n in NORM_ORDER if any(k[0] == n for k in preds)]
    models = [m for m in MODELS if any(k[1] == m for k in preds)]
    fig, axes = plt.subplots(len(norms), len(models), figsize=(2.6 * len(models), 2.6 * len(norms)),
                             squeeze=False)
    for i, norm in enumerate(norms):
        for j, model in enumerate(models):
            ax = axes[i][j]
            df = preds.get((norm, model))
            if df is None:
                ax.axis("off"); continue
            pred = (df.p >= THRESHOLD).astype(int)
            cm = np.array([[((df.y == t) & (pred == p)).sum() for p in (0, 1)] for t in (0, 1)])
            share = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for t in (0, 1):
                for p in (0, 1):
                    ax.text(p, t, f"{cm[t, p]:,}\n{share[t, p]:.1%}", ha="center", va="center", fontsize=8,
                            color="white" if share[t, p] > 0.6 else "#0b0b0b")
            ax.set_xticks([0, 1], ["legit", "phish"]); ax.set_yticks([0, 1], ["legit", "phish"])
            ax.set_xlabel("predicted"); ax.set_ylabel("true" if j == 0 else "")
            ax.set_title(f"{MODEL_LABELS[model]} ({norm})", fontsize=9)
    fig.suptitle("Test-set confusion matrices (count and share of each true class)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def md_url(u, n=70):
    u = u if len(u) <= n else u[: n - 1] + "…"
    return "`" + u.replace("`", "'").replace("|", "\\|") + "`"


def analyse(result_dir, seed, top_k, include_debug=False):
    preds = load_predictions(result_dir, seed, include_debug)
    if not preds:
        raise SystemExit(f"no main-config predictions for seed {seed} in {result_dir}/preds/")
    out_dir = os.path.join(result_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    plot_confusions(preds, os.path.join(out_dir, "confusion_matrices.png"))

    summary, lines = {}, [f"# Error analysis (test set, seed {seed}, threshold {THRESHOLD})", ""]
    for norm in [n for n in NORM_ORDER if any(k[0] == n for k in preds)]:
        models = [m for m in MODELS if (norm, m) in preds]
        lines += [f"## Input: `{norm}`", "", "| Model | False negatives (missed phishing) | False positives (flagged legit) |",
                  "|---|---|---|"]
        trait_rows, missed_by = [], {}
        for m in models:
            df = preds[(norm, m)]
            hit = df.p >= THRESHOLD
            fn, fp = (df.y == 1) & ~hit, (df.y == 0) & hit
            n_ph, n_lg = int((df.y == 1).sum()), int((df.y == 0).sum())
            summary[f"{norm}/{m}"] = dict(false_negatives=int(fn.sum()), false_positives=int(fp.sum()),
                                          fnr=float(fn.sum() / n_ph), fpr=float(fp.sum() / n_lg))
            lines.append(f"| {MODEL_LABELS[m]} | {fn.sum():,} of {n_ph:,} ({fn.sum() / n_ph:.1%}) | "
                         f"{fp.sum():,} of {n_lg:,} ({fp.sum() / n_lg:.1%}) |")
            traits = url_traits(df.url)
            for t in traits:
                ph = (df.y == 1) & traits[t]
                trait_rows.append(dict(model=MODEL_LABELS[m], trait=t, phishing_urls=int(ph.sum()),
                                       miss_rate=float((fn & traits[t]).sum() / max(ph.sum(), 1))))
            missed_by[m] = set(df.url[fn])

        lines += ["", "**Phishing miss rate by URL trait** (share of phishing URLs with the trait that the model misses):", ""]
        tr = pd.DataFrame(trait_rows).pivot(index="trait", columns="model", values="miss_rate")
        counts = pd.DataFrame(trait_rows).groupby("trait").phishing_urls.first()
        cols = [MODEL_LABELS[m] for m in models]
        lines += ["| Trait | Phishing URLs | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for t, row in tr.iterrows():
            lines.append(f"| {t} | {counts[t]:,} | " + " | ".join(f"{row[c]:.1%}" for c in cols) + " |")

        if len(models) > 1:
            common = set.intersection(*missed_by.values())
            summary[f"{norm}/missed_by_all"] = len(common)
            # after normalization two original URLs can become the same string -> one score per string
            ref = preds[(norm, models[0])].groupby("url").p.max()
            lines += ["", f"**Phishing URLs missed by every model:** {len(common):,}. Examples:", ""]
            for u in sorted(common, key=lambda u: ref.get(u, 0))[:top_k]:
                lines.append(f"- {md_url(u)}")

        for m in models:
            df = preds[(norm, m)]
            fn = df[(df.y == 1) & (df.p < THRESHOLD)].nsmallest(top_k, "p")
            fp = df[(df.y == 0) & (df.p >= THRESHOLD)].nlargest(top_k, "p")
            lines += ["", f"### {MODEL_LABELS[m]}: most confident mistakes", "",
                      "| Missed phishing URL | p(phishing) | Flagged legitimate URL | p(phishing) |", "|---|---|---|---|"]
            for k in range(max(len(fn), len(fp))):
                a = (md_url(fn.url.iloc[k]), f"{fn.p.iloc[k]:.3f}") if k < len(fn) else ("", "")
                b = (md_url(fp.url.iloc[k]), f"{fp.p.iloc[k]:.3f}") if k < len(fp) else ("", "")
                lines.append(f"| {a[0]} | {a[1]} | {b[0]} | {b[1]} |")
        lines.append("")

    with open(os.path.join(out_dir, "ERRORS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "errors_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out_dir}/confusion_matrices.png, ERRORS.md, errors_summary.json")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default="results_registrable")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top_k", type=int, default=10, help="examples per list")
    ap.add_argument("--include_debug", action="store_true", help="also use --max_rows trial runs")
    a = ap.parse_args()
    analyse(a.results, a.seed, a.top_k, a.include_debug)
