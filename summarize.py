"""Aggregate results/*.json into results/summary.csv (mean +/- std over seeds) and print a markdown table."""
import glob, json, sys
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
for f in glob.glob(f"{d}/*.json"):
    r = json.load(open(f)); a = r["args"]
    if a.get("max_rows"):  # skip debug subsamples
        continue
    neural = a["model"] != "tfidf_lr"
    rows.append(dict(model=a["model"], normalize=a["normalize"], max_len=a["max_len"], emb_dim=a["emb_dim"],
                     kernels="-".join(map(str, a.get("kernels", [3, 5, 7]))) if a["model"] == "charcnn" else "",
                     dropout=a.get("dropout", 0.3) if neural else "",
                     layers=f"L{a.get('tf_layers', 2)}-ff{a.get('tf_ff', 128)}" if a["model"] == "transformer" else "",
                     epochs=a.get("epochs", 15) if neural else "",
                     seed=a["seed"], **r["test"]))
if not rows:
    sys.exit(f"no result files found in {d}/")
df = pd.DataFrame(rows)
keys = ["normalize", "model", "max_len", "emb_dim", "kernels", "dropout", "layers", "epochs"]
cols = ["precision", "recall", "f1", "auroc", "auprc"]
g = df.groupby(keys)[cols].agg(["mean", "std"])
g.columns = ["_".join(c) for c in g.columns]
g["n_seeds"] = df.groupby(keys).size()
g = g.reset_index().sort_values(["normalize", "model"])
g.to_csv(f"{d}/summary.csv", index=False)
sys.stdout.reconfigure(encoding="utf-8")  # "±" on Windows consoles
print("| norm | model | emb | kernels | layers | dropout | epochs | n | precision | recall | F1 | AUROC |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in g.iterrows():
    fmt = lambda c: f"{r[c + '_mean']:.4f} ± {0 if pd.isna(r[c + '_std']) else r[c + '_std']:.4f}"
    print(f"| {r['normalize']} | {r['model']} | {r['emb_dim']} | {r['kernels']} | {r['layers']} | {r['dropout']} | "
          f"{r['epochs']} | {int(r['n_seeds'])} | {fmt('precision')} | {fmt('recall')} | {fmt('f1')} | {fmt('auroc')} |")
