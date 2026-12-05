# Deep Learning for Phishing URL Detection Using Character-Level Features

COSC 50523 course project. We compare a TF-IDF + logistic regression baseline with three
character-level neural models (CNN, BiLSTM, Transformer encoder) on URL strings, after removing
formatting shortcuts and domain leakage, and test how each model handles disguised phishing URLs.

**Final results:** see [Final experiments](#final-experiments-frozen-registrable-domain-split) below.
The "Results" table further down is the earlier midterm protocol (hostname split).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data (not included)
Download the PhiUSIIL Phishing URL dataset (UCI ML Repository) and place the CSV at
`data/PhiUSIIL_Phishing_URL_Dataset.csv`. The dataset is published under CC BY 4.0
(Mendeley Data, doi:10.17632/shwpxscxy2.2); cite Prasad & Chandra, "PhiUSIIL: A diverse security
profile empowered phishing URL detection framework based on similarity index and incremental
learning," Computers & Security 136 (2024) 103545.
Only the `URL` and `label` columns are used (`label=0` means phishing, `label=1` legitimate).

## Run
```bash
# single experiment
python train.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --model charcnn --normalize strip

# all models x normalizations x seeds (27 runs; skips finished runs)
python run_all.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv

# aggregate results (mean +/- std over seeds) -> results/summary.csv
python summarize.py

# quick smoke test
python train.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --model charcnn --normalize strip --max_rows 5000 --epochs 2 --out results_debug
```
Models: `tfidf_lr`, `charcnn`, `bilstm`, `transformer`. Per-run results are written to `results/*.json`
(test metrics, validation curve, timing, full config).

## Normalization options
- `none`: raw URL
- `strip`: remove the scheme (`https://`) and a leading `www.`, keep the path
- `host`: hostname only (also removes the path)

In this dataset every benign URL is a bare `https://www.<domain>` homepage, so raw-URL scores are
inflated by formatting shortcuts. `strip` and `host` remove those cues.

## Protocol
- Exact duplicate URLs removed.
- 70/15/15 train/val/test split grouped by hostname (no host appears in two splits; asserted in code).
- Model selection on validation AUROC; test set touched once per run.
- Seeds 42, 43, 44. Each seed changes both the split and the model initialization.

## Final experiments (frozen registrable-domain split)

All final numbers use one frozen split grouped by registrable domain (`login.paypal.com` and
`www.paypal.com` count as the same site), so no site appears in two partitions: 166,319 train /
35,457 validation / 33,594 test URLs, zero pairwise domain overlap, split fingerprint
`96fe7538fc21`. Seeds 42, 43, 44 change model initialization only. Model selection uses validation
AUROC; the test set is scored once per run. Inputs: `strip` (scheme and `www.` removed) and `host`
(hostname only) are the main comparison. Raw URLs (`none`) were also run on the same split, only to
show the formatting shortcut described below: every model scores 0.997-0.998 F1 on them.
The reported Transformer is the default configuration (2 layers, 4 heads, 64-d, 86k parameters,
`TRANSFORMER_MAIN` in `plot_results.py`).

### Reproduce
```bash
# 1. frozen split (private, ignored by Git; byte-identical on Windows and Linux)
python frozen_splits.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv \
  --manifest private_splits/robustness-seed42.split-manifest.json --seed 42

# 2. all four models x {strip, host} x 3 seeds (neural models need a GPU; about 3-5 min per run on a T4)
python run_all.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --group_by registrable \
  --split_manifest private_splits/robustness-seed42.split-manifest.json \
  --norms strip host --out results_registrable

#    raw URLs (shortcut check), same command with --norms none
python run_all.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --group_by registrable \
  --split_manifest private_splits/robustness-seed42.split-manifest.json \
  --norms none --out results_registrable

# 3. CharCNN ablation, one run per setting and seed, e.g.
python train.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --model charcnn --normalize strip \
  --group_by registrable --split_manifest private_splits/robustness-seed42.split-manifest.json \
  --kernels 3 --seed 42 --out results_registrable
#    settings used: --kernels 3 | --kernels 7 9 | --dropout 0.1 | --dropout 0.5

# 4. tables, figures and error analysis
python summarize.py results_registrable      # -> summary.csv
python robustness.py results_registrable     # -> robustness_summary.csv
python plot_results.py results_registrable   # -> figures/*.png
python error_analysis.py results_registrable # -> analysis/ (confusion matrices, ERRORS.md)
```
Every training run also re-scores the test set with disguised phishing URLs (`robustness.py`;
skip with `--no_robustness`). The raw-URL (`none`) runs were executed on a MacBook (PyTorch MPS backend). For `strip` and
`host`, the TF-IDF runs were executed on CPU and the neural runs on a Colab
T4 GPU with the same code, dataset checksum and split fingerprint.

### Model comparison (test set, mean ± std over 3 seeds)
| Input | Model | Parameters | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|---|
| none (raw) | TF-IDF + LR | n/a | 1.000 | 0.994 | 0.997 ± 0.000 | 0.999 ± 0.000 |
| none (raw) | CharCNN | 130k | 1.000 | 0.995 | 0.998 ± 0.000 | 0.999 ± 0.000 |
| none (raw) | BiLSTM | 205k | 1.000 | 0.996 | 0.998 ± 0.000 | 0.999 ± 0.000 |
| none (raw) | Transformer | 86k | 1.000 | 0.995 | 0.997 ± 0.000 | 0.998 ± 0.000 |
| strip | TF-IDF + LR | n/a | 0.931 | 0.797 | 0.859 ± 0.000 | 0.935 ± 0.000 |
| strip | CharCNN | 130k | 0.953 | 0.791 | 0.865 ± 0.002 | 0.938 ± 0.001 |
| strip | BiLSTM | 205k | 0.960 | 0.790 | **0.867 ± 0.001** | 0.937 ± 0.000 |
| strip | Transformer | 86k | 0.952 | 0.766 | 0.849 ± 0.001 | 0.921 ± 0.001 |
| host | TF-IDF + LR | n/a | 0.885 | 0.737 | 0.804 ± 0.000 | 0.906 ± 0.000 |
| host | CharCNN | 130k | 0.901 | 0.738 | **0.811 ± 0.002** | 0.908 ± 0.001 |
| host | BiLSTM | 205k | 0.929 | 0.720 | **0.811 ± 0.004** | 0.910 ± 0.001 |
| host | Transformer | 86k | 0.938 | 0.661 | 0.776 ± 0.004 | 0.882 ± 0.001 |

TF-IDF + logistic regression is deterministic on a frozen split, so its standard deviation is 0.

### CharCNN ablation (test F1, mean ± std over 3 seeds)
| Kernel widths | Dropout | strip | host |
|---|---|---|---|
| 3 | 0.3 | 0.856 ± 0.001 | 0.799 ± 0.002 |
| 7, 9 | 0.3 | 0.863 ± 0.001 | 0.803 ± 0.005 |
| 3, 5, 7 | 0.1 | 0.864 ± 0.001 | 0.811 ± 0.001 |
| 3, 5, 7 (main) | 0.3 | 0.865 ± 0.002 | 0.811 ± 0.002 |
| 3, 5, 7 | 0.5 | 0.866 ± 0.002 | 0.812 ± 0.001 |

### Robustness to disguised phishing URLs (strip input, mean over 3 seeds)
Phishing recall after the disguise, with the evasion rate (phishing URLs caught when clean but
missed after the disguise) in brackets. Full table: `results_registrable/robustness_summary.csv`.

| Disguise | TF-IDF + LR | CharCNN | BiLSTM | Transformer |
|---|---|---|---|---|
| none (clean) | 0.797 | 0.791 | 0.790 | 0.766 |
| 3 neighbour swaps (typos) | 0.789 (6.9%) | 0.810 (4.4%) | 0.783 (4.2%) | 0.766 (2.5%) |
| 3 digit/hyphen removals | 0.784 (1.9%) | 0.775 (2.2%) | 0.775 (2.0%) | 0.747 (2.7%) |
| ending changed to `.com` | 0.750 (6.8%) | 0.733 (7.9%) | 0.731 (8.1%) | 0.709 (8.7%) |

### Error analysis (seed 42)
`results_registrable/analysis/ERRORS.md` lists confusion counts, miss rates by URL trait, the most
confident mistakes and the phishing URLs missed by every model. On `strip`, 2,102 phishing test
URLs are missed by all four models; phishing URLs with a path or query are almost never missed
(at most 0.1%), while 31-36% of phishing URLs ending in `.com` are missed.

### Figures
`results_registrable/figures/`: `model_comparison.png`, `training_curves.png`, `robustness.png`,
`ablation.png`; `results_registrable/analysis/confusion_matrices.png`. `robustness.png` and
`ablation.png` show `strip` and `host` only (the ablation was not run on raw URLs, and raw URLs are only used
as a shortcut check).

## Midterm results (hostname split, test set, mean ± std over 3 seeds)
| norm | model | F1 | AUROC |
|---|---|---|---|
| none | tfidf_lr | 0.9968 ± 0.0002 | 0.9989 ± 0.0001 |
| none | charcnn | 0.9978 ± 0.0003 | 0.9989 ± 0.0002 |
| none | bilstm | 0.9979 ± 0.0001 | 0.9990 ± 0.0002 |
| strip | tfidf_lr | 0.8833 ± 0.0016 | 0.9469 ± 0.0014 |
| strip | charcnn | 0.8843 ± 0.0024 | 0.9462 ± 0.0011 |
| strip | bilstm | 0.8847 ± 0.0021 | 0.9465 ± 0.0006 |
| host | tfidf_lr | 0.8367 ± 0.0035 | 0.9220 ± 0.0028 |
| host | charcnn | 0.8314 ± 0.0062 | 0.9206 ± 0.0007 |
| host | bilstm | 0.8320 ± 0.0066 | 0.9215 ± 0.0019 |

Full table (precision, recall, etc.) is in `results/summary.csv`.

## Not committed
Datasets, checkpoints, weights, and per-URL predictions (see `.gitignore`).

## AI assistance
We used Claude (Anthropic) as a coding and writing assistant: it drafted parts of the code
(training, splitting and plotting scripts), helped review pull requests, and helped draft the README,
report and slides. The team ran all experiments and checked every reported number against the
result files in this repo.

## Reproduce dataset and environment provenance
After installing `requirements.txt`, run with the original local CSV and a fresh output directory:
```bash
python provenance.py --data /absolute/path/PhiUSIIL_Phishing_URL_Dataset.csv --out provenance/full
```
This records the CSV SHA-256, starting Git commit and working-tree status, Python,
OS, installed dependency versions, GPU/CUDA availability, and `pip freeze --all`
in `provenance.json` and `requirements-environment.txt`. Use the snapshot with
`python -m pip install -r provenance/full/requirements-environment.txt` in a compatible
Python/OS environment. This captures the current environment; it cannot recover
the environment used for the original 27 runs.

The shared training loader reports original, non-missing, and deduplicated row and
class counts (`label=0` phishing; other non-missing labels legitimate). Cleaning
removes missing URL/label values, strips URL whitespace, then keeps the first row
for each exact URL; no normalization or subsampling is applied by this command.
Signed differences compare against 235,795 original rows and 235,370 cleaned URLs
(100,520 phishing, 134,850 legitimate). Missing values, whitespace, duplicate order,
or a different dataset version can affect these counts; the checksum identifies
the exact input. URLs are processed only as strings and are never fetched.

The original CSV found locally in Downloads was verified: 235,795 original rows
(100,945 phishing, 134,850 legitimate), no missing URL/label rows, and 235,370
deduplicated URLs (100,520 phishing, 134,850 legitimate). All reference differences
are zero; deduplication removes 425 phishing rows. Local capture artifacts are in
`provenance/full/`. Input SHA-256:
`a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`. Verify the synthetic fixture and training integration with
`python -m unittest discover -s tests -v`. The historical training environment
and a new full training run remain unverified. The command captures provenance
only; use `run_all.py` separately for training. Keep datasets and per-URL outputs
out of Git; CSV files, `preds/` directories, and `provenance/` are ignored.

## Registrable-domain splits and offline leakage audit
Hostname grouping remains the default, with the original two-stage 70/15/15 group
split and seeds. To group subdomains such as `shop.example.co.uk` and
`login.example.co.uk` together, select `--group_by registrable`:
```bash
python train.py --data /absolute/path/PhiUSIIL_Phishing_URL_Dataset.csv --model charcnn --normalize strip --group_by registrable --out results_registrable --no_preds
python run_all.py --data /absolute/path/PhiUSIIL_Phishing_URL_Dataset.csv --group_by registrable --out results_registrable
python summarize.py results_registrable
python audit_splits.py --data /absolute/path/PhiUSIIL_Phishing_URL_Dataset.csv --out results_leakage_new --seeds 42 43 44
python -m unittest discover -s tests -v
```
Registrable training defaults to `results_registrable`; the audit requires a fresh
output directory and refuses `results/`. Keep different grouping methods in separate
training directories. All CSV and `preds/` outputs remain ignored; nothing is pushed.

Domain grouping uses `tldextract==5.3.0` and the committed [PSL snapshot](suffixes/README.md)
(version `2025-04-07_15-51-09_UTC`), without network access or cache updates. Private
suffixes are included, so `a.blogspot.com` and `b.blogspot.com` are separate tenants.
Hostnames are lowercased, IDNA-encoded and stripped of a final dot for domain grouping.
IPv4/IPv6 literals group by canonical address. Valid hosts with unknown suffixes,
single-label hosts and suffix-only hosts fall back to their full canonical hostname.
Empty or malformed hosts (including invalid ports, brackets, IDNA or DNS labels) all
share one conservative fallback group. Fallback keys have separate namespaces;
`registrable_domains` excludes them, while `domain_group_keys` includes them.
Fallback row counts are recorded overall and per partition. Groups are computed
before model normalization; group fractions need not equal URL/class fractions.

The audit reconstructs original splits from deduplicated URLs with `normalize=none`
and compares both grouping methods using the same splitter. It saves aggregate
`audit.json` plus the actual environment's dependency snapshot, including input
checksum, starting Git state and parser/snapshot versions. No URL, host, domain,
canonical key, or template lists are saved. Partition counts include URLs, classes,
hostnames, registrable domains and fallback groups. For each partition pair:

- `shared_registrable_domains` counts distinct registrable domains present on both
  sides; `shared_domain_group_keys` also includes fallback keys.
- `scheme_www_hostcase_exact` counts distinct URL strings shared after removing the
  scheme and one leading `www.` and lowercasing the hostname. Credentials, explicit
  ports, trailing dots, path/query/fragment spelling and empty delimiters are retained;
  percent escapes and default ports are not normalized. Malformed hosts are excluded
  from all three URL/template audits with an explicit count. `left_urls`/`right_urls` count contributing original rows.
- `possible_path_similarities` uses the case-sensitive raw path, replacing every
  ASCII digit run with `{n}`. Empty paths are excluded; `/` is retained as a broad
  homepage similarity. There is no percent decoding, slash collapsing or other normalization.
- `possible_query_similarities` uses a sorted tuple of decoded query parameter
  names, preserving repeated names and ignoring all values and their order. Parsing
  uses `parse_qsl(..., keep_blank_values=True)`; empty queries are excluded. Paths
  and fragments are ignored for this separate query audit.

A template is counted once per partition pair only when at least one occurrence
on each side belongs to a different domain grouping key. Contributing URL counts
include only rows with a different-domain counterpart. Path and query counts are
separate and must not be added as unique URLs. These broad templates indicate
**possible similarities**, not confirmed leakage, copied content, or measured model
impact. Identical templates confined to the same domain do not count.

Real-data results and partition counts are in [the audit report](results_leakage/REPORT.md).
All nine original seed/normalization split configurations were compared against the
previous commit and matched exactly. The original 27 result JSON files and summary
remain unchanged. Two 500-row TF-IDF training smoke tests passed; full model
retraining has not been performed.

## Freeze and reload fixed domain assignments (no scores)

The documented original 27 experiments used the full cleaned CSV with seeds 42–44;
there is no evidence of domains untouched by previous training or evaluation.
Therefore this freeze is a **same-dataset robustness holdout**, not an independent
unseen-data test. The earlier audit and smoke runs also used this dataset. No model
scores were inspected to choose this freeze, and no models were fitted or scored
in this step. The frozen test partition remains reserved from model selection.

Freeze once, before any new model evaluation (exclusive creation refuses overwrite):

```bash
.venv/bin/python frozen_splits.py --data /Users/shanabilliot/Downloads/PhiUSIIL_Phishing_URL_Dataset.csv --manifest private_splits/robustness-seed42.split-manifest.json --seed 42
.venv/bin/python frozen_splits.py --data /Users/shanabilliot/Downloads/PhiUSIIL_Phishing_URL_Dataset.csv --manifest private_splits/robustness-seed42.split-manifest.json --verify
# Validate the training entry point across all models and input settings, without scoring:
.venv/bin/python run_all.py --data /Users/shanabilliot/Downloads/PhiUSIIL_Phishing_URL_Dataset.csv --group_by registrable --split_manifest private_splits/robustness-seed42.split-manifest.json --seeds 42 --split_only
.venv/bin/python -m unittest discover -s tests -v
```

Use your CSV's absolute path if different. For a new freeze, use a new manifest
filename. Share that same manifest across every model, normalization, max length,
embedding size and initialization seed. With a manifest, `--seed` controls model
initialization only; the manifest records the split seed. `--max_rows` is rejected.
Manifest loading verifies the raw CSV SHA-256, loader columns/class mapping,
cleaned URL coverage and uniqueness, original URL hashes, recomputed domain keys,
parser/PSL/cleaning policy, partition names, split counts and zero pairwise group
overlap. It never silently regenerates assignments. Assignments are applied before
normalization; any empty normalized inputs are filtered within their existing
partition and counts are printed per partition (and saved in training args).
The manifest stores SHA-256 hashes of cleaned original URLs, domain group keys,
partitions, dataset checksum, cleaning counts, seed and grouping policy. It contains
private domain identifiers: creation uses mode 0600; `private_splits/` and
`*.split-manifest.json` are ignored. Keep it locally for reproduction. Model output
filenames include a manifest checksum suffix to distinguish frozen runs from older
results. `--split_only` exits before fitting, model selection, prediction or scoring;
retain that option for this step. Normal training without it retains the existing
validation-selection and final-test evaluation behavior for a later evaluation step.

The real seed-42 freeze used CSV SHA-256
`a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`:

| Partition | URLs | Domain groups (including fallback) |
|---|---:|---:|
| train | 166,319 | 138,395 |
| validation | 35,457 | 29,657 |
| test | 33,594 | 29,657 |

All 235,370 assignments survived save/reload exactly. Train/validation, train/test
and validation/test group overlaps are each zero. Across all three models and all
three normalizations, assignments are identical; preprocessing filters zero rows
in each partition on this CSV. Cleaning first removes 425 duplicate rows and zero
missing URL/label rows from 235,795 originals. Synthetic tests additionally cover
filtered malformed inputs, duplicate/missing rows, checksum/policy/assignment/count
mismatches, exclusive creation and private file permissions. No new test scores
were produced, and historical results remain unchanged.

## Formatting and truncation diagnostics on frozen training + validation

With the same CSV and existing seed-42 manifest, run from the repository root
(after activating the environment and installing requirements):

```bash
python summarize_inputs.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --manifest private_splits/robustness-seed42.split-manifest.json --out results_input_effects_new
python -m unittest discover -s tests -v
```

Replace `--data` with the location of your local CSV. The output directory must be
new. Reload the existing manifest; do not create a different split for this analysis.
The command verifies the dataset and assignments before writing aggregate-only
`REPORT.md` and `summary.json`. It fits no models and computes no scores. The JSON
records dataset/manifest checksums, split seed, selected partition sizes, filtering
counts, parser failures and unrounded percentages. Real-data outputs are committed
in [results_input_effects/REPORT.md](results_input_effects/REPORT.md) and
[summary.json](results_input_effects/summary.json).

Both exploratory tables pool **training and validation only**: 166,319 + 35,457 =
201,776 rows. Frozen test rows are excluded. Each denominator is the count for that
class after input preprocessing; percentages are within that class and input.
Formatting counts overlap and should not be added together. The prefix check is
literal, case-sensitive `https://www.`. A nonempty parsed path includes `/`.
A query means a nonempty parsed query string; a bare `?` does not count. Scheme-less
stripped inputs are parsed as authorities by prepending `//` for parsing only,
so their host is recognized instead of being miscounted as a path. Malformed
bracket syntax is recorded as a parse failure, with no path/query flags.

Training and the analysis share `preprocessing.py`. The order is shared CSV cleaning
(drop missing URL/label, trim surrounding whitespace, keep first exact duplicate),
frozen assignment lookup on original cleaned URLs, input normalization, removal of
empty transformed inputs, then measurement/truncation at 200 Python characters.
`raw` corresponds to `--normalize none`; `stripped` removes the scheme and one
leading `www.`; `host-only` uses the training hostname extraction. No deduplication
is repeated after normalization. Truncation affects lengths strictly greater than
200; removed characters are `transformed_length - 200`. Medians use affected URLs
only; N/A means none were affected. On the real CSV no selected rows are filtered,
and there are no formatting parse failures.

A separately labeled **full-dataset historical check** only verifies the reported
raw-length claim: 1,427 of 235,370 deduplicated raw URLs exceed 200 characters,
all 1,427 phishing and zero legitimate. This check includes the frozen test rows
solely to reproduce that historical aggregate; new formatting and transformed-input
exploration remains confined to training and validation. The observed increase in
median removal from raw to stripped is over different affected subsets: stripping
makes some URLs short enough to leave that subset.

## Paired full versus 200-character TF-IDF baseline (validation only)

Use the existing frozen registrable-domain manifest. From the repository root,
with the environment activated and dependencies installed:

```bash
python compare_tfidf_lengths.py --data data/PhiUSIIL_Phishing_URL_Dataset.csv --manifest private_splits/robustness-seed42.split-manifest.json --out results_tfidf_lengths_new --seed 42
python -m unittest discover -s tests -v
```

Replace the CSV path with its location on your machine. Use a fresh output directory.
This one command runs both comparisons and writes aggregate `comparison.json` and
`REPORT.md`, separately from `results/` and its original 27 experiments. The real
run's exact command, input/manifest checksums, partition/class sample counts,
row-and-label digests, dependency versions, full estimator settings, convergence
diagnostics and unrounded validation metrics are recorded with the results.
The manifest's split seed determines assignments; `--seed` seeds the paired runs.

The command removes test rows before input normalization and never fits,
transforms, predicts or scores the frozen test partition. Manifest integrity
validation still verifies all assignments and group disjointness. Only training
and validation are used in the comparison. Both runs use identical cleaned rows,
labels, stripping, hyperparameters and a fixed 0.5 probability threshold (positive
class is phishing). Empty stripped inputs are filtered once, before either run;
counts are recorded. One run uses full stripped strings; the other takes the first
200 Python characters **after** stripping, without repeating deduplication.
Each run independently fits its vocabulary and IDF on its own training inputs,
then transforms validation with that fitted vectorizer.

Both entry points share the existing baseline constructors: character TF-IDF,
2–5-grams, `min_df=5`, sublinear TF, at most 500,000 features, case preserved;
logistic regression `C=10`, `max_iter=1000`, with all other existing defaults.
The comparison records those defaults and fixes numerical thread pools to one
thread for both runs. No hyperparameters or thresholds are selected. Reported
changes are **200 characters minus full length**, in absolute metric units.
The results are a validation comparison on the same-dataset robustness split,
not a test-set evaluation or an independent-dataset generalization claim.

Real-CSV results: [comparison report](results_tfidf_lengths/REPORT.md) and
[complete aggregate record](results_tfidf_lengths/comparison.json). Split seed 42;
166,319 training rows and 35,457 validation rows; zero rows filtered. At threshold
0.5, full-length validation phishing precision/recall/F1 are
0.939464/0.825049/0.878547; first-200 results are
0.939416/0.825375/0.878711. Changes (200 minus full, computed before rounding) are
−0.000047/+0.000326/+0.000164. Both fits converged without convergence warnings
(34 and 60 iterations). Truncation changed 984 training and 176 validation inputs.
These are descriptive results for this fixed split; no uncertainty estimate or
independent-dataset comparison is included. They do not reproduce the historical
training environment, which remains undocumented.
