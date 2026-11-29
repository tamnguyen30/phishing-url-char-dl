"""Robustness of trained models to character-level URL disguises (test set only).

Attackers often disguise phishing URLs with small character edits. We simulate two families:

Noise-style disguises (typosquatting tricks), at 1 or 3 edits per URL:
  * homoglyph:   swap letters for look-alike digits (paypal -> paypa1, google -> g00gle)
  * insert:      insert random characters (paypal -> pay-pal)
  * swap:        swap two neighbouring characters, i.e. a typo (paypal -> papyal)
Evasion-style disguises, which remove cues that the training data ties to phishing:
  * drop_digits: delete 1 or 3 digits/hyphens (secure-login1.net -> securelogin1.net)
  * tld_com:     change the ending to .com (paypal-verify.xyz -> paypal-verify.com)

Only PHISHING test URLs are edited, because the
attacker controls those; legitimate test URLs stay unchanged. The trained model is NOT retrained:
we only re-score the edited test set and report how many phishing URLs it still catches.

train.py calls evaluate() after training. To aggregate the saved results over seeds:
  python robustness.py results_registrable
"""
import glob
import json
import random
import sys

import numpy as np
from sklearn.metrics import recall_score, roc_auc_score

HOMOGLYPHS = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5", "g": "9", "b": "8", "t": "7"}
INSERT_CHARS = "-._0123456789abcdefghijklmnopqrstuvwxyz"
SEVERITIES = (1, 3)


def homoglyph(url, n, rng):
    spots = [i for i, c in enumerate(url) if c.lower() in HOMOGLYPHS]
    chars = list(url)
    for i in rng.sample(spots, min(n, len(spots))):
        chars[i] = HOMOGLYPHS[chars[i].lower()]
    return "".join(chars)


def insert(url, n, rng):
    chars = list(url)
    for _ in range(n):
        chars.insert(rng.randrange(len(chars) + 1), rng.choice(INSERT_CHARS))
    return "".join(chars)


def swap(url, n, rng):
    chars = list(url)
    if len(chars) < 2:
        return url
    for _ in range(n):
        i = rng.randrange(len(chars) - 1)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def drop_digits(url, n, rng):
    """Remove digits/hyphens, which legitimate URLs in this dataset rarely contain (cue removal)."""
    spots = [i for i, c in enumerate(url) if c.isdigit() or c == "-"]
    drop = set(rng.sample(spots, min(n, len(spots))))
    return "".join(c for i, c in enumerate(url) if i not in drop)


def tld_com(url, n, rng):
    """Replace the top-level domain with .com, the most common legitimate ending (n is unused)."""
    start = url.find("://")
    start = start + 3 if start >= 0 else 0
    end = min([j for j in (url.find(ch, start) for ch in "/?#") if j != -1] + [len(url)])
    host, port = url[start:end], ""
    if ":" in host:
        host, port = host.split(":", 1)
        port = ":" + port
    if "." not in host or host.replace(".", "").isdigit() or host.rsplit(".", 1)[1].lower() == "com":
        return url
    return url[:start] + host.rsplit(".", 1)[0] + ".com" + port + url[end:]


PERTURBATIONS = {"homoglyph": homoglyph, "insert": insert, "swap": swap, "drop_digits": drop_digits,
                 "tld_com": tld_com}
# (kind, edits per URL); tld_com is a single edit by definition
CONDITIONS = [(k, n) for k in ("homoglyph", "insert", "swap", "drop_digits") for n in SEVERITIES] + [("tld_com", 1)]


def perturb_phishing(urls, labels, kind, n, seed):
    """Edit only phishing URLs (label 1); same seed -> same edits for every model."""
    rng = random.Random(f"{seed}-{kind}-{n}")
    return [PERTURBATIONS[kind](u, n, rng) if y == 1 else u for u, y in zip(urls, labels)]


def _scores(y, p, clean_hit=None):
    hit = p >= 0.5
    out = dict(phish_recall=float(recall_score(y, hit, zero_division=0)), auroc=float(roc_auc_score(y, p)))
    if clean_hit is not None:  # phishing URLs caught when clean but missed after the edit
        caught = (y == 1) & clean_hit
        out["evasion_rate"] = float((caught & ~hit).sum() / max(caught.sum(), 1))
    return out


def evaluate(predict, urls, labels, seed=0):
    """predict: list of URL strings -> phishing probabilities. Returns scores per condition."""
    urls, y = list(urls), np.asarray(labels)
    clean = predict(urls)
    out = {"clean": _scores(y, clean)}
    for kind, n in CONDITIONS:
        out[f"{kind}_{n}"] = _scores(y, predict(perturb_phishing(urls, y, kind, n, seed)), clean >= 0.5)
    return out


def summarize(result_dir):
    """Mean +/- std over seeds of the robustness block saved by train.py."""
    import pandas as pd
    from plot_results import is_main_config
    rows = []
    for f in glob.glob(f"{result_dir}/*.json"):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        a, rob = r["args"], r["extra"].get("robustness")
        if not rob or a.get("max_rows") or not is_main_config(a):  # ablation runs are reported separately
            continue
        for cond, s in rob.items():
            rows.append(dict(normalize=a["normalize"], model=a["model"], condition=cond, seed=a["seed"], **s))
    if not rows:
        sys.exit(f"no robustness results in {result_dir}/")
    df = pd.DataFrame(rows)
    g = df.groupby(["normalize", "model", "condition"])[["phish_recall", "auroc", "evasion_rate"]].agg(["mean", "std"])
    g.columns = ["_".join(c) for c in g.columns]
    g["n_seeds"] = df.groupby(["normalize", "model", "condition"]).size()
    g = g.reset_index()
    g.to_csv(f"{result_dir}/robustness_summary.csv", index=False)
    sys.stdout.reconfigure(encoding="utf-8")
    print("| norm | model | condition | phishing recall | evasion rate | AUROC |\n|---|---|---|---|---|---|")
    for _, r in g.iterrows():
        ev = "" if pd.isna(r["evasion_rate_mean"]) else f"{r['evasion_rate_mean']:.4f}"
        print(f"| {r['normalize']} | {r['model']} | {r['condition']} | {r['phish_recall_mean']:.4f} | "
              f"{ev} | {r['auroc_mean']:.4f} |")
    return g


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else "results_registrable")
