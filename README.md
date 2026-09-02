<div align="center">

# Data Quality Detection

**A two-tier system for finding defective records in tabular data: a deterministic schema contract for the defects you can name, and a learned residual detector for the ones you cannot.**

[![CI](https://github.com/CHAITANYA-2002/data-quality-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/CHAITANYA-2002/data-quality-detection/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Coverage 96%](https://img.shields.io/badge/coverage-96%25-brightgreen.svg)](#testing-and-continuous-integration)
[![Tests 154](https://img.shields.io/badge/tests-154%20passing-brightgreen.svg)](#testing-and-continuous-integration)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)

</div>

---

## Headline result

Measured on a held-out test split of **1,096 records, 168 of them defective (15.3%)**. The test split was touched exactly once, at the end.

| Strategy | Precision | Recall | F1 | Accuracy | PR-AUC | What it is |
|---|---:|---:|---:|---:|---:|---|
| Flag nothing | 0.000 | 0.000 | 0.000 | **0.847** | – | The null model. Note the accuracy. |
| Tier 1 rules only | **1.000** | 0.655 | 0.791 | 0.947 | 0.708 | Schema contract, no training |
| Tier 2 model only | 0.850 | 0.911 | 0.879 | 0.962 | 0.938 | Learned detector |
| **Tier 1 + Tier 2 (shipped)** | **0.850** | **0.911** | **0.879** | **0.962** | **0.938** | What the CLI and API run |

> **153** of 168 defects caught, at the cost of **27** false positives out of 928 clean records.

The number that matters most is not in that table. It is this one:

<div align="center"><img src="docs/images/accuracy_trap.png" alt="Accuracy versus recall for the null model, the rule engine, and the full system" width="820"></div>

**A detector that flags nothing scores 84.7% accuracy on this data and catches zero defects.** Any headline accuracy near that number is reporting the class balance, not a detector. Every metric in this repository is reported against that baseline for exactly this reason — see [What was wrong before](#what-was-wrong-before).

---

## Contents

- [What this project does](#what-this-project-does)
- [What was wrong before](#what-was-wrong-before)
- [Architecture](#architecture)
- [The data and its contract](#the-data-and-its-contract)
- [Defect taxonomy](#defect-taxonomy)
- [Tier 1: the rule engine](#tier-1-the-rule-engine)
- [Tier 2: the learned detector](#tier-2-the-learned-detector)
- [Experimental protocol](#experimental-protocol)
- [Results in full](#results-in-full)
- [Limitations and honest failure analysis](#limitations-and-honest-failure-analysis)
- [Quickstart](#quickstart)
- [Command-line reference](#command-line-reference)
- [HTTP API](#http-api)
- [Docker](#docker)
- [Configuration reference](#configuration-reference)
- [Project layout](#project-layout)
- [Testing and continuous integration](#testing-and-continuous-integration)
- [Adapting this to your own dataset](#adapting-this-to-your-own-dataset)
- [Reproducibility](#reproducibility)
- [FAQ](#faq)
- [Roadmap](#roadmap)
- [License](#license)

---

## What this project does

Given a batch of tabular records, decide for each one: **is this record defective, and why?**

Two things are true at once, and a serious system has to handle both.

1. **Most real data defects are boring and enumerable.** A price is null. A category is spelled `YES` instead of `yes`. A count is negative. You do not need machine learning for these. You need a written contract and a validator, and it should catch them at 100% recall with zero false positives — anything less is a bug in the validator.

2. **The defects that survive a validator are the expensive ones.** A price recorded in thousands instead of units. Two adjacent digits of a floor area transposed at data entry. Two columns swapped by a bad ETL mapping. Every value is the right type, inside its allowed range, drawn from a valid category. No cell-level rule can reject them, and they flow straight into whatever you build downstream.

This repository builds both tiers and, critically, **measures which one is doing the work for each family of defect**. That per-family breakdown is the deliverable; an aggregate F1 that mixes the two hides the only interesting question.

```mermaid
flowchart LR
    A[Incoming batch] --> B{"Tier 1<br/>schema contract"}
    B -->|violation| R["<b>rule_violation</b><br/>deterministic, explained"]
    B -->|passes| C{"Tier 2<br/>learned detector"}
    C -->|score &ge; threshold| M["<b>model_anomaly</b><br/>probabilistic, ranked"]
    C -->|score &lt; threshold| K["<b>clean</b>"]

    style R fill:#1f4e79,color:#fff
    style M fill:#2e7d32,color:#fff
    style K fill:#eeeeee,color:#333
```

---

## What was wrong before

This repository began as a single notebook. The rewrite was not cosmetic: the original experiment could not have worked, and its reported numbers were an artifact. That history is worth keeping, because every design decision below is a direct answer to one of these defects.

| # | Defect in the original approach | Why it broke the result |
|---|---|---|
| 1 | **The label was a proxy for the wrong thing.** The target was `y = (df.isnull().sum(axis=1) > 0)`, but corruption injected four families: nulls, invalid strings, out-of-range numbers, and bad categories. | Three of the four families never produce a null, so every row corrupted by them was labelled **clean**. The model was trained against a target that contradicted the data. |
| 2 | **The signal was imputed away before training.** `X = preprocess_data(df_bad)` filled every missing value with `SimpleImputer(strategy="most_frequent")`, then the model was asked to detect missingness. | The one feature that defined the label had been erased from the feature matrix. Recall on the positive class was **0.00**. |
| 3 | **Accuracy on a 2% positive class was the headline metric.** Reported: `Model Accuracy: 0.9817`. | The classification report in the same cell showed `precision 0.00, recall 0.00, f1 0.00` for class 1. The 98% was the majority-class rate: 107 of 109 test rows were negative. |
| 4 | **The "new unseen data" test reused the training rows.** `df_test_bad = introduce_errors(df)` re-corrupted the same 545 rows the model had trained on. | 540 of 545 test rows were rows the model had already seen. The 90.6% is memorisation. |
| 5 | **Every transformer was fitted on the full dataset before splitting.** `LabelEncoder` and `SimpleImputer` were fitted inside `preprocess_data`, which ran on everything. | Textbook leakage. Worse, the encoder was refitted separately per call, so the same category mapped to different integers in train and test. |
| 6 | **Categorical nulls were silently destroyed.** `df[col].astype(str)` converted `NaN` to the literal string `"nan"`, which `LabelEncoder` then encoded as a legitimate category. | The imputer never saw those nulls. Meanwhile the label counted them as corrupt — defect #1 again, from the other direction. |
| 7 | **The model comparison compared incomparable numbers.** The final bar chart plotted a test accuracy, a cross-validation score, and another test accuracy side by side. | Three different quantities on one axis. The tuned model found by `RandomizedSearchCV` was never evaluated at all. |
| 8 | **Nothing was reproducible.** `np.random` was used with no seed; the data path was hardcoded as `D:\Ck\Programming\github\BAD_DATA\Data\Housing.csv`. | Nobody else could run it, and two runs on the same machine disagreed. |
| 9 | **`requirements.txt` was a `pip freeze` of the author's global environment.** 156 packages including `anthropic`, `dgl`, `faiss-cpu`, and `digital-patient @ file:///C:/Users/chait/Downloads/...`. | `pip install -r requirements.txt` failed outright for anyone else, and it leaked local filesystem paths. |
| 10 | **Dead and unrelated code.** A redefined `introduce_errors` that ran after training; a `feature_engineering` function never called; a from-scratch neural network on `make_moons` whose loss *increased* from 0.724 to 0.731; a YOLOv5 webcam script that opened a camera at import time. | None of it related to data quality. All of it is preserved in git history and removed from the working tree. |

Every one of these is now covered by a test that fails if it comes back. The load-bearing ones:

```python
# tests/test_corruption.py - the label comes from injection provenance, not a proxy
def test_labels_match_provenance_exactly(clean_frame): ...

# tests/test_features.py - the signal survives into the feature matrix
def test_missingness_survives_into_the_features(fitted, clean_frame): ...

# tests/test_pipeline.py - no clean record appears in two splits
def test_clean_rows_never_cross_the_split_boundary(clean_frame, fast_settings): ...

# tests/test_evaluate.py - the null model is scored, and it scores zero recall
def test_majority_baseline_scores_high_accuracy_and_zero_recall(): ...
```

---

## Architecture

```mermaid
flowchart TB
    subgraph contract["Contract - dqd/schema.py"]
        S["TableSchema<br/>6 numeric specs, 7 categorical specs,<br/>1 cross-field invariant"]
    end

    subgraph data["Data generation - dqd/corruption.py"]
        C1["inject()"] --> C2["CorruptionResult<br/>frame + per-cell provenance"]
    end

    subgraph t1["Tier 1 - dqd/rules.py"]
        R1["RuleEngine.evaluate()"] --> R2["7 rules<br/>null, type, range, integer,<br/>category, cross_field, duplicate"]
    end

    subgraph t2["Tier 2 - dqd/features.py + residuals.py + model.py"]
        F1["FeatureExtractor<br/>65 features"] --> F2["ResidualEncoder<br/>6 reconstruction residuals"]
        F2 --> F3["RandomForestClassifier<br/>71 features total"]
    end

    subgraph eval["Evaluation - dqd/pipeline.py + evaluate.py"]
        E1["split &rarr; inject &rarr; fit &rarr; threshold &rarr; score"]
        E2["4 strategies &times; 9 defect families"]
    end

    subgraph out["Interfaces"]
        O1["dqd CLI"]
        O2["FastAPI service"]
        O3["docs/images + artifacts"]
    end

    S --> C1
    S --> R1
    S --> F1
    C2 --> R1
    R1 --> F1
    F3 --> E1
    E1 --> E2
    E2 --> O3
    F3 --> O1
    F3 --> O2
```

| Module | Lines | Responsibility |
|---|---:|---|
| [`dqd/schema.py`](src/dqd/schema.py) | 141 | The data contract. Frozen dataclasses; the single source of truth for every other module. |
| [`dqd/corruption.py`](src/dqd/corruption.py) | 449 | Nine defect injectors with per-cell provenance. Never mutates its input. |
| [`dqd/rules.py`](src/dqd/rules.py) | 184 | Tier 1. Vectorised, unfitted, batch-aware. |
| [`dqd/features.py`](src/dqd/features.py) | 240 | 65 features from the **raw** record. Immutable fit. |
| [`dqd/residuals.py`](src/dqd/residuals.py) | 174 | Per-column reconstruction models; 6 residual features. |
| [`dqd/model.py`](src/dqd/model.py) | 210 | Estimator registry, persistence, and the serving-time `detect()` contract. |
| [`dqd/evaluate.py`](src/dqd/evaluate.py) | 215 | Metrics, per-family recall, threshold selection. |
| [`dqd/pipeline.py`](src/dqd/pipeline.py) | 376 | Orchestration and the leakage-proof ordering. |
| [`dqd/report.py`](src/dqd/report.py) | 366 | Every figure in this README, plus the CSV/JSON artifacts. |
| [`dqd/config.py`](src/dqd/config.py) | 152 | Pydantic settings; invalid runs fail at startup. |
| [`dqd/cli.py`](src/dqd/cli.py) | 241 | Seven subcommands, argparse only. |
| [`dqd/api.py`](src/dqd/api.py) | 194 | FastAPI service with per-record explanations. |

Runtime dependencies: **numpy, pandas, scikit-learn, joblib, pydantic, PyYAML**. That is the whole list. matplotlib and FastAPI are optional extras.

---

## The data and its contract

The [Kaggle housing dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset): **545 records, 13 columns, zero nulls, zero duplicates**. It is clean, which is exactly what makes it usable as ground truth — every defect in the experiment is one we put there and can account for.

<div align="center"><img src="docs/images/data_profile.png" alt="Distributions of the six numeric columns in the clean dataset" width="900"></div>

### The contract

Bounds are **domain** bounds, not bounds fitted to this sample. Fitting bounds to the sample would turn every legitimate held-out extreme into a false positive, and would leak test information into the rules.

| Column | Kind | Allowed | Observed range |
|---|---|---|---|
| `price` | numeric, integer | `[1,000 – 1,000,000,000]` | 1,750,000 – 13,300,000 |
| `area` | numeric, integer | `[100 – 1,000,000]` | 1,650 – 16,200 |
| `bedrooms` | numeric, integer | `[0 – 30]` | 1 – 6 |
| `bathrooms` | numeric, integer | `[0 – 20]` | 1 – 4 |
| `stories` | numeric, integer | `[1 – 100]` | 1 – 4 |
| `parking` | numeric, integer | `[0 – 20]` | 0 – 3 |
| `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea` | categorical | `yes`, `no` | both |
| `furnishingstatus` | categorical | `furnished`, `semi-furnished`, `unfurnished` | all three |

Plus one cross-field invariant: **`bathrooms <= bedrooms`**, which holds for 545 of 545 reference records.

> **Why is the `price` lower bound as low as 1,000?** Deliberately. A "price recorded in thousands" defect divides `price` by 1,000, landing around 4,340 — well inside the contract. If the bound were tighter, a range rule would catch that defect and the two-tier comparison would be measuring nothing. The bound is set by what a price *could* legitimately be, and the defect is left for tier 2 to earn.

---

## Defect taxonomy

Nine defect families, split by whether a schema contract can express them. This split is enforced by a test, not by assertion:

```python
# tests/test_corruption.py
@pytest.mark.parametrize("defect", sorted(SOFT_DEFECTS - {DefectType.DUPLICATE_ROW}, ...))
def test_soft_defects_never_violate_the_contract(clean_frame, defect):
    """Soft defects must be invisible to tier 1 - that is what makes tier 2 necessary."""
```

### Hard defects — break the contract

| Family | What is injected | Example |
|---|---|---|
| `missing` | A null in any of the 13 columns | `price = None` |
| `type_violation` | A non-numeric token in a numeric column | `bedrooms = "unknown"`, `"###"`, `"N/A"` |
| `range_violation` | A negative or absurd magnitude | `area = -47,213` |
| `unknown_category` | A value outside the vocabulary | `mainroad = "YES"`, `furnishingstatus = "maybe"` |

### Soft defects — satisfy every rule and are still wrong

| Family | What is injected | Why no rule catches it |
|---|---|---|
| `unit_scale` | `price` divided by 1,000 | 4,340 is a legal price under the contract |
| `digit_transposition` | Two adjacent digits of `area` swapped | 4,720 is a perfectly ordinary floor area |
| `column_swap` | `bedrooms` and `stories` exchanged | Same dtype, overlapping ranges, no invariant between them |
| `duplicate_row` | A record overwritten with a copy of another | Every cell is individually valid |
| `plausible_outlier` | A value pushed far outside the empirical distribution but inside the contract | A 30,000 sq ft house is legal, just not like anything else here |

Two details worth stating, because both are places where a careless implementation produces poison labels:

- **`duplicate_row` labels both members of the pair.** Given only the data, you cannot tell which copy is the interloper. A detector that flagged one and not the other would be scored unfairly.
- **Soft injectors roll back if they would trip a rule.** Swapping `bedrooms` and `stories` can incidentally make `bathrooms > bedrooms`, which the cross-field rule catches. That would silently reclassify a soft defect as a hard one and corrupt the whole comparison, so the injector checks and reverts. This bug was found by the test above, not by inspection.

<div align="center"><img src="docs/images/corruption_mix.png" alt="Counts of each injected defect family across all splits" width="860"></div>

**656 defects** injected across the three splits at a 15% row-level rate.

---

## Tier 1: the rule engine

A pure function of the contract and the batch under test. It is **never fitted**, so it cannot leak and it needs no retraining when the data drifts — only a contract review.

| Rule | Fires when | Scope |
|---|---|---|
| `null` | Value is null, or a whitespace-only string, in a non-nullable column | cell |
| `type` | A numeric column holds something that will not coerce to a number | cell |
| `range` | A parsed numeric value falls outside `[minimum, maximum]` | cell |
| `integer` | A column declared integral holds a fractional value | cell |
| `category` | A categorical value is not in the contract vocabulary (case-sensitive) | cell |
| `cross_field` | `bathrooms > bedrooms`, skipped when either side is null or unparseable | row |
| `duplicate` | The record appears more than once **within its batch** | batch |

```python
from dqd.rules import RuleEngine

report = RuleEngine().evaluate(frame)
report.predictions       # row-level 0/1 verdict
report.rule_flags        # boolean matrix, one column per rule
report.cell_flags        # boolean matrix, one column per (rule, column) pair
report.violations()      # tidy audit trail: row, rule, column
report.summary()         # rows flagged per rule
```

**On the reference data, tier 1 fires zero times.** That is asserted in CI, and it is what lets us report tier-1 precision as exactly 1.000 rather than "about 1".

**Duplicate detection is batch-scoped by design.** Whether a record is a duplicate is only defined relative to the records it arrived with; two identical rows in different daily files are not duplicates of each other. Pass `check_duplicates=False` when scoring a single record in isolation.

---

## Tier 2: the learned detector

### Features are computed from the raw record — never from an imputed one

This is the direct fix for defect #2 in the audit. Missingness, type-coercion failure, and range violation become **features**, not things to erase before training.

**71 features per record:**

| Family | Count | Examples |
|---|---:|---|
| Null indicators | 13 | `price__is_null`, `mainroad__is_null` |
| Type-coercion failures | 6 | `area__is_uncastable` |
| Range violations | 6 | `price__out_of_range` |
| Unknown-category flags | 7 | `furnishingstatus__unknown_category` |
| Robust z-scores (columns) | 6 | `price__robust_z` |
| Log-scaled values | 6 | `area__log1p` |
| Derived ratios | 6 | `price_per_area__value`, `bath_per_bed__value` |
| Robust z-scores (ratios) | 6 | `area_per_bedroom__robust_z` |
| **Reconstruction residuals** | **6** | `price__residual_z`, `stories__residual_z` |
| Row aggregates | 9 | `n_rules_fired`, `is_duplicate`, `max_abs_robust_z` |

Robust z-scores use the **median and MAD**, not the mean and standard deviation. With 15% contamination a mean-based z-score is dragged toward the outliers it is meant to expose. Scores are clipped at ±1,000 robust sigmas so one absurd cell cannot dominate a scale-sensitive model.

### Reconstruction residuals: the idea that makes soft defects visible

A schema rule asks *"is this cell inside its allowed set?"*. A residual asks a harder question: **"given everything else in this record, is this cell the value we would have predicted?"**

For each numeric column, a small gradient-boosted regressor predicts that column from every other column. The robustly standardised residual becomes a feature.

```mermaid
flowchart LR
    A["area, bedrooms, bathrooms,<br/>stories, parking,<br/>7 categoricals"] --> B["HistGradientBoostingRegressor<br/>target: log1p(price)"]
    B --> C["predicted price"]
    D["observed price"] --> E{"residual"}
    C --> E
    E --> F["robust standardisation<br/>(median, MAD of training residuals)"]
    F --> G["<b>price__residual_z</b>"]
    style G fill:#2e7d32,color:#fff
```

A worked example. Record 0 of the dataset: `price = 13,300,000`, `area = 7,420`, 4 bedrooms, 2 bathrooms, 3 stories.

| | `price` | `n_rules_fired` | `price__residual_z` |
|---|---:|---:|---:|
| Clean | 13,300,000 | 0 | ≈ 0 |
| After `unit_scale` | 13,300 | **0** — no rule fires | **large** |

Tier 1 sees nothing wrong. The residual model, which knows what a 7,420 sq ft four-bedroom house costs in this dataset, sees an impossible number. That is the entire argument for tier 2 in one row.

The residual regressors are fitted on training rows that **pass tier 1** — information available at deployment time, unlike the labels. Soft defects survive that filter, so the fit set carries a few percent contamination; shallow boosted trees tolerate it, and the alternative (fitting on labels) would leak the target into the features.

### Estimator

`RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample")`, chosen by the comparison in [Results](#estimator-comparison). Two alternatives ship and are benchmarked on every run.

---

## Experimental protocol

The ordering is the whole point. Four rules, each one a direct answer to an audit finding.

```mermaid
flowchart TB
    A["545 clean records"] --> B["Split the CLEAN data<br/>55% train / 20% val / 25% test"]
    B --> C1["train: 299 clean rows"]
    B --> C2["val: 109 clean rows"]
    B --> C3["test: 137 clean rows"]

    C1 --> D1["inject &times; 8 replicas<br/>seeds 42..49"]
    C2 --> D2["inject &times; 8 replicas<br/>seeds 1042..1049"]
    C3 --> D3["inject &times; 8 replicas<br/>seeds 2042..2049"]

    D1 --> E1["2,392 rows<br/>15.05% defective"]
    D2 --> E2["872 rows<br/>14.68% defective"]
    D3 --> E3["1,096 rows<br/>15.33% defective"]

    E1 --> F["fit FeatureExtractor<br/>fit ResidualEncoder<br/>fit RandomForest"]
    F --> G["choose threshold on validation<br/>argmax F1 &rarr; 0.71"]
    E2 --> G
    G --> H["score test ONCE"]
    E3 --> H

    style C3 fill:#c0504d,color:#fff
    style E3 fill:#c0504d,color:#fff
    style H fill:#c0504d,color:#fff
```

1. **Split the clean data first, then corrupt each split independently.** No defective record and its clean original ever straddle the train/test boundary. Asserted by `test_clean_rows_never_cross_the_split_boundary`.
2. **Fit every transformer on the training split only.** The feature extractor, the residual regressors, and the estimator all see training rows and nothing else.
3. **Choose the threshold on validation only.** Test is not used for any decision.
4. **Score the test split exactly once.**

### On replicas

545 clean rows leave roughly 21 defective test records — far too few to say anything about per-family recall when a family gets 2 of them. Each split is therefore corrupted **8 times with independent seeds**, growing the test set to 1,096 rows and 168 defects.

This is not resampling and it is not augmentation of the test set with training information. Every replica draws from the same clean rows that split already owns; no clean record crosses a boundary. Each replica is tagged with a batch id, and duplicate detection is scoped within a batch so that re-corrupted copies of the same clean row are not mistaken for duplicates of each other.

### Baselines

Two, both reported on every run:

- **`majority_class`** — flag nothing. Exists so nobody can quote an accuracy without seeing what accuracy is worth here.
- **`rules_only`** — the deterministic engine alone. This is the real competition. A machine-learning system that does not beat a schema validator has not justified its existence.

---

## Results in full

### Strategy comparison

<div align="center"><img src="docs/images/strategy_comparison.png" alt="Precision, recall and F1 for the rule engine, the model, and both tiers combined" width="820"></div>

| Strategy | Precision | Recall | F1 | Accuracy | Balanced acc. | PR-AUC | ROC-AUC | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_class` | 0.000 | 0.000 | 0.000 | 0.847 | 0.500 | – | – | 0 | 0 | 168 | 928 |
| `rules_only` | **1.000** | 0.655 | 0.791 | 0.947 | 0.827 | 0.708 | 0.827 | 110 | **0** | 58 | 928 |
| `model_only` | 0.850 | 0.911 | 0.879 | 0.962 | 0.938 | 0.938 | 0.952 | 153 | 27 | 15 | 901 |
| `rules_or_model` | 0.850 | **0.911** | **0.879** | **0.962** | **0.938** | **0.938** | **0.952** | 153 | 27 | 15 | 901 |

`rules_or_model` matches `model_only` exactly here: the model already catches every hard defect, because the rule flags are among its features. The union is still what ships — it degrades gracefully if the model is ever unavailable or mis-calibrated, and every rule verdict comes with a deterministic explanation the model cannot provide.

### Recall by defect family — the table that actually matters

<div align="center"><img src="docs/images/per_defect_recall.png" alt="Recall for each defect family under tier 1 alone versus both tiers" width="860"></div>

| Family | Defect | Support | Tier 1 only | Tier 1 + Tier 2 | Δ |
|---|---|---:|---:|---:|---:|
| hard | `missing` | 30 | 1.000 | 1.000 | — |
| hard | `range_violation` | 22 | 1.000 | 1.000 | — |
| hard | `type_violation` | 26 | 1.000 | 1.000 | — |
| hard | `unknown_category` | 18 | 1.000 | 1.000 | — |
| soft | `duplicate_row` | 14 | 1.000 | 1.000 | — |
| soft | `unit_scale` | 19 | **0.000** | **1.000** | **+1.000** |
| soft | `plausible_outlier` | 10 | **0.000** | **1.000** | **+1.000** |
| soft | `column_swap` | 15 | **0.000** | **0.867** | **+0.867** |
| soft | `digit_transposition` | 14 | 0.000 | 0.071 | +0.071 |

This is the result. Tier 1 is perfect on everything it can express and blind on everything it cannot. Tier 2 closes the gap on three of the four blind spots and barely dents the fourth — see [Limitations](#limitations-and-honest-failure-analysis) for why that last one is a property of the defect rather than of the model.

### Precision-recall and ROC

<div align="center"><img src="docs/images/pr_roc_curves.png" alt="Precision-recall and ROC curves with the rule engine marked as a single operating point" width="960"></div>

The diamond is the rule engine. It is a single point, not a curve — a deterministic validator has no threshold to trade off. Its precision of 1.000 is unbeatable and its recall of 0.655 is a hard ceiling. The model's curve passes above and to the right of it across most of the range, which is the compact statement of what tier 2 buys.

### Confusion matrix

<div align="center"><img src="docs/images/confusion_matrix.png" alt="Confusion matrix for the shipped two-tier system" width="520"></div>

**27 false positives out of 928 clean records (2.9%)** and **15 missed defects out of 168 (8.9%)**. For a review queue that an analyst works through, that trade is usually right: a false positive costs one glance, a missed defect propagates into everything downstream.

### Operating point

<div align="center"><img src="docs/images/threshold_sweep.png" alt="Precision, recall and F1 across the full threshold range" width="820"></div>

The threshold of **0.71** was chosen on the validation split by maximising F1. If your costs are asymmetric, switch objectives in the config:

```yaml
threshold:
  objective: recall_at_precision   # maximise recall subject to a precision floor
  min_precision: 0.95
```

### Score separation

<div align="center"><img src="docs/images/score_distribution.png" alt="Histogram of model scores split by true label, log scale" width="820"></div>

Clean records pile up near zero; defective records pile up near one. The residual mass between them is where the 27 false positives and 15 false negatives live — and, unsurprisingly, most of the false negatives are `digit_transposition`.

### Estimator comparison

Three estimators, **the same 71 features, the same training split, the same test split, each with its own threshold chosen on validation**. This is the comparison the original notebook could not make, because it plotted a test accuracy next to a cross-validation score.

<div align="center"><img src="docs/images/model_comparison.png" alt="Precision, recall, F1 and PR-AUC for three estimators on identical inputs" width="820"></div>

| Estimator | Threshold | Precision | Recall | F1 | Accuracy | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`random_forest`** (default) | 0.71 | 0.850 | **0.911** | **0.879** | **0.962** | **0.938** | **0.952** |
| `hist_gradient_boosting` | 0.98 | 0.747 | 0.810 | 0.777 | 0.929 | 0.878 | 0.941 |
| `logistic_regression` | 0.98 | **0.909** | 0.768 | 0.832 | 0.953 | 0.870 | 0.935 |

`random_forest` wins on recall, F1 and both AUCs. `logistic_regression` buys 6 points of precision for 14 points of recall — reasonable if your review capacity is the binding constraint, and one config line away:

```yaml
model:
  name: logistic_regression
```

### What the model learned

<div align="center"><img src="docs/images/feature_importance.png" alt="Permutation importance of the top 18 features" width="900"></div>

Permutation importance, measured as **average-precision points lost when a feature is shuffled** — not the impurity-based `feature_importances_`, which is biased toward high-cardinality features.

| Rank | Feature | Importance | What it encodes |
|---:|---|---:|---|
| 1 | `n_rules_fired` | 0.360 | Tier 1's verdict, handed to the model as a feature |
| 2 | `stories__residual_z` | 0.029 | Reconstruction residual — catches `column_swap` |
| 3 | `max_abs_robust_z` | 0.007 | The most extreme value anywhere in the row |
| 4 | `bedrooms__residual_z` | 0.005 | The other half of `column_swap` |
| 5 | `mean_abs_robust_z` | 0.003 | Overall row-level unusualness |

The dominance of `n_rules_fired` is expected and correct: 54% of injected defects are hard, and the rules identify them perfectly. The interesting rows are 2 and 4 — **the residual features are the second and fourth most important signals, and they exist purely to catch defects no rule can express.**

---

## Limitations and honest failure analysis

### `digit_transposition` recall is 0.071, and that is mostly not fixable

This is the one place the system clearly underperforms, so it is worth being precise about why.

Enumerating every possible adjacent-digit swap on the `area` column of all 545 records gives 1,308 candidate transpositions:

| Magnitude of the resulting error | Share of possible transpositions |
|---|---:|
| under 1% | 17.4% |
| under 2% | 26.5% |
| under 5% | **38.4%** |
| under 10% | 50.4% |
| *median* | *9.4%* |

**Nearly 40% of transpositions change the floor area by less than 5%.** A 3,185 sq ft house recorded as 3,158 sq ft is not distinguishable from ordinary variation by any method that only sees the row — the price, the room counts, and the categorical features are all equally consistent with either value. Detecting these needs an external source of truth (the original document, a second system of record, a checksum), not a better model.

The remaining ~50% with larger errors *should* be catchable, and 0.071 recall says the current features are not extracting all of that. The most promising next step is a residual model for `area` conditioned more tightly on `price` and `price_per_area` jointly, which is on the [roadmap](#roadmap).

### Other honest caveats

| Caveat | Detail |
|---|---|
| **Synthetic defects** | Every defect is one we injected. The families are drawn from real data-entry and ETL failure modes, but the *mix* is a modelling assumption. On your data, re-weight `corruption.weights` to match what you actually see. |
| **One dataset, 545 clean rows** | Replicas expand the evaluation set, not the underlying diversity. Metrics would shift on a different domain. |
| **`is_duplicate` is transductive** | It depends on the batch a record arrives in. In the single-record API path, `check_duplicates=False` sets it to zero. Documented, tested, and not a leak — just a property to know about. |
| **Residual models absorb some contamination** | They fit on rule-clean training rows, which still contain soft defects. Shallow trees limit the damage but do not eliminate it. |
| **No drift monitoring yet** | The contract is static. A real deployment needs alerting when the input distribution moves away from the fitted reference. On the roadmap. |
| **Cross-field rules are hand-written** | Only one invariant is encoded (`bathrooms <= bedrooms`). Mining more invariants automatically would strengthen tier 1 — and correspondingly shrink tier 2's measured contribution, which is fine and honest. |

---

## Quickstart

```bash
git clone https://github.com/CHAITANYA-2002/data-quality-detection.git
cd data-quality-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

Reproduce everything in this README — trains the model, writes the metric tables, and regenerates all eleven figures:

```bash
dqd report
```

Or step through it:

```bash
dqd profile      # check the reference data against the contract
dqd train        # train and persist to artifacts/
dqd evaluate     # print every evaluation table
```

<details>
<summary><b>Expected output of <code>dqd profile</code></b></summary>

```text
Dataset: data/raw/housing.csv
-----------------------------
rows: 545   columns: 13

Numeric summary
---------------
   column  count       mean        std       min       25%       50%       75%        max
    price  545.0 4766729.25 1870439.62 1750000.0 3430000.0 4340000.0 5740000.0 13300000.0
     area  545.0    5150.54    2170.14    1650.0    3600.0    4600.0    6360.0    16200.0
 bedrooms  545.0       2.97       0.74       1.0       2.0       3.0       3.0        6.0
bathrooms  545.0       1.29       0.50       1.0       1.0       1.0       2.0        4.0
  stories  545.0       1.81       0.87       1.0       1.0       2.0       2.0        4.0
  parking  545.0       0.69       0.86       0.0       0.0       0.0       1.0        3.0

Contract violations in the reference data
-----------------------------------------
       rule  rows
       null     0
       type     0
      range     0
    integer     0
   category     0
cross_field     0
  duplicate     0

0 of 545 reference rows violate the contract.
```

</details>

Scan a file of your own:

```bash
dqd inject -o data/interim --rate 0.2      # make a dirty file to try
dqd scan data/interim/corrupted.csv -o scanned.csv
```

```text
Verdicts
--------
       verdict  records
         clean      443
rule_violation       67
 model_anomaly       35

First 10 flagged records
------------------------
 row        verdict rules_fired  defect_probability
   1 rule_violation        null            0.933062
   2  model_anomaly                        0.768121
  10  model_anomaly                        0.975362
  15  model_anomaly                        0.990487
  17  model_anomaly                        0.996750
  22 rule_violation        type            0.938466
  34 rule_violation        null            0.941805
  41 rule_violation   duplicate            0.960000
```

---

## Command-line reference

| Command | What it does |
|---|---|
| `dqd profile` | Profile the reference dataset and check it against the contract |
| `dqd inject` | Write a corrupted copy of the dataset plus its full defect log |
| `dqd train` | Train the detector and persist it to `artifacts/` |
| `dqd evaluate` | Train, then print every evaluation table |
| `dqd report` | Train, persist artifacts, and render all eleven figures |
| `dqd scan FILE` | Score a CSV with the saved two-tier detector |
| `dqd serve` | Run the FastAPI scoring service |

Global flags: `--config PATH` (defaults to `configs/default.yaml`), `--version`.

<details>
<summary><b>Per-command options</b></summary>

```text
dqd inject   -o/--out DIR       output directory (default: data/interim)
             --rate FLOAT       override the corruption rate
             --seed INT         override the corruption seed

dqd train    -o/--out DIR       artifact directory (default: from config)

dqd report   --no-figures       skip chart rendering (no matplotlib needed)

dqd scan     FILE               CSV to scan (required)
             -m/--model DIR     artifact directory holding model.joblib
             -o/--out FILE      write the annotated results to this CSV
             --threshold FLOAT  override the fitted decision threshold

dqd serve    --host HOST        default 127.0.0.1
             --port PORT        default 8000
```

</details>

Every command exits `0` on success and `2` on a handled error with a message on stderr — no tracebacks for user mistakes.

---

## HTTP API

```bash
dqd train && dqd serve
```

Interactive docs at `http://127.0.0.1:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness, plus whether a model is loadable |
| `GET` | `/model` | Metadata for the served model |
| `POST` | `/validate` | Tier 1 only — deterministic checks, **no trained model required** |
| `POST` | `/detect` | Full two-tier detection with a per-record explanation |

> **A deliberate design choice:** the request model does **not** strictly type its fields. A validator that rejected `"price": "unknown"` at the API boundary would reject exactly the records this service exists to detect. Missing *keys* are a malformed request (`422`); wrong *values* are data (`200` with a defect verdict).

```bash
curl -s -X POST http://127.0.0.1:8000/detect \
  -H 'content-type: application/json' \
  -d '{
    "records": [
      {"price": 4340000, "area": 5150, "bedrooms": 3, "bathrooms": 1, "stories": 2,
       "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no",
       "airconditioning": "yes", "parking": 1, "prefarea": "no",
       "furnishingstatus": "semi-furnished"},
      {"price": "unknown", "area": 5150, "bedrooms": 3, "bathrooms": 1, "stories": 2,
       "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no",
       "airconditioning": "yes", "parking": 1, "prefarea": "no",
       "furnishingstatus": "semi-furnished"}
    ]
  }'
```

```json
{
  "threshold": 0.71,
  "n_records": 2,
  "n_defective": 1,
  "results": [
    {
      "index": 0, "verdict": "clean", "is_defective": false,
      "rule_violation": false, "rules_fired": [],
      "model_violation": false, "defect_probability": 0.197869
    },
    {
      "index": 1, "verdict": "rule_violation", "is_defective": true,
      "rule_violation": true, "rules_fired": ["type"],
      "model_violation": true, "defect_probability": 0.975719
    }
  ]
}
```

`verdict` is always one of `clean`, `rule_violation`, or `model_anomaly` — so a downstream consumer can route deterministic failures and probabilistic ones to different queues.

---

## Docker

```bash
docker build -t dqd:latest .
docker run -p 8000:8000 dqd:latest
curl -s localhost:8000/health
```

The image is multi-stage: a build stage produces the wheel, and the runtime stage installs it into `python:3.11-slim` with no compiler and no build cache. It **trains the model at build time** and verifies it loads, so the container ships ready to serve. It runs as an unprivileged user (`uid 10001`) and declares a `HEALTHCHECK`.

---

## Configuration reference

Everything that changes a result is in [`configs/default.yaml`](configs/default.yaml) and is validated by pydantic on load. An unknown key or an out-of-range value fails at startup with a readable message, not halfway through training with a numpy broadcast error.

```yaml
corruption:
  rate: 0.15            # fraction of rows receiving exactly one defect family
  seed: 42
  replicas: 8           # independent corruption passes per split
  weights:              # relative frequency of each family
    missing: 0.18
    type_violation: 0.12
    range_violation: 0.12
    unknown_category: 0.12
    unit_scale: 0.12
    digit_transposition: 0.12
    column_swap: 0.10
    duplicate_row: 0.06
    plausible_outlier: 0.06

split:                  # applied to the CLEAN data, before any corruption
  test_size: 0.25
  val_size: 0.20
  seed: 7

model:
  name: random_forest   # or hist_gradient_boosting | logistic_regression
  seed: 42
  params: {}            # merged over the tested defaults
  compare_with: [hist_gradient_boosting, logistic_regression]

threshold:
  objective: f1         # or recall_at_precision
  min_precision: 0.90

paths:
  data: data/raw/housing.csv
  artifacts: artifacts
  images: docs/images
```

Override per run. A precision-first variant ships as [`configs/high_precision.yaml`](configs/high_precision.yaml) — `logistic_regression` with `objective: recall_at_precision` and a 0.95 precision floor:

```bash
dqd --config configs/high_precision.yaml evaluate
```

| Config | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| `default.yaml` | 0.850 | **0.911** | **0.879** | **0.938** |
| `high_precision.yaml` | **0.913** | 0.810 | 0.858 | 0.895 |

---

## Project layout

```text
data-quality-detection/
├── .github/workflows/ci.yml       # lint, test matrix, end-to-end run, docker smoke test
├── configs/default.yaml           # every knob, validated by pydantic
├── data/raw/housing.csv           # 545 clean reference records
├── docs/
│   ├── images/*.png               # 11 figures, all regenerated by `dqd report`
│   ├── ARCHITECTURE.md            # module map and extension points
│   ├── METHODOLOGY.md             # experimental design, choice by choice
│   └── FINDINGS.md                # full audit and results discussion
├── notebooks/01_walkthrough.ipynb # narration over the package, executed with outputs
├── src/dqd/
│   ├── schema.py                  # the data contract
│   ├── corruption.py              # 9 injectors with per-cell provenance
│   ├── rules.py                   # tier 1
│   ├── features.py                # 65 features from the raw record
│   ├── residuals.py               # 6 reconstruction residuals
│   ├── model.py                   # estimators, persistence, serving contract
│   ├── evaluate.py                # metrics and threshold selection
│   ├── pipeline.py                # leakage-proof orchestration
│   ├── report.py                  # figures and artifacts
│   ├── config.py                  # pydantic settings
│   ├── cli.py                     # 7 subcommands
│   └── api.py                     # FastAPI service
├── tests/                         # 154 tests, 96% coverage
├── Dockerfile                     # multi-stage, non-root, healthchecked
├── Makefile                       # make help
├── pyproject.toml                 # packaging, ruff, pytest, coverage gate
└── requirements.txt               # 6 runtime dependencies, pinned by range
```

---

## Testing and continuous integration

```bash
make test        # 154 tests
make cov         # with coverage; fails under 80%
make lint        # ruff check + ruff format --check
```

| Module | Coverage | | Module | Coverage |
|---|---:|---|---|---:|
| `api.py` | 100% | | `features.py` | 96% |
| `model.py` | 100% | | `corruption.py` | 94% |
| `pipeline.py` | 100% | | `config.py` | 89% |
| `rules.py` | 100% | | `cli.py` | 88% |
| `report.py` | 99% | | | |
| `evaluate.py` | 98% | | **Total** | **96%** |
| `residuals.py`, `schema.py` | 97% | | | |

The tests are written as **invariants of the design**, not line-coverage padding. The ones that would catch a regression to the original approach:

| Test | Guards against |
|---|---|
| `test_labels_match_provenance_exactly` | Labels drifting back to a proxy like "has a null" |
| `test_every_corrupted_row_actually_changed` | Poison labels on rows that were never modified |
| `test_soft_defects_never_violate_the_contract` | The soft/hard split silently collapsing |
| `test_hard_defects_always_trip_a_rule` | Tier 1 developing a blind spot |
| `test_clean_data_produces_zero_violations` | Tier 1 developing a false-positive rate |
| `test_clean_rows_never_cross_the_split_boundary` | Train/test contamination |
| `test_missingness_survives_into_the_features` | Imputing away the signal before training |
| `test_majority_baseline_scores_high_accuracy_and_zero_recall` | Anyone quoting accuracy again |
| `test_save_and_load_round_trip` | Train/serve skew |
| `test_validate_accepts_junk_values_as_data` | The API rejecting the records it exists to find |

Two of these — the soft-defect and changed-row invariants — **found real bugs during development**: the `digit_transposition` injector was dropping a leading zero (turning `3000` into `300`, a 10× error rather than a subtle one), and `column_swap` and `plausible_outlier` could incidentally break the cross-field rule and silently reclassify themselves as hard defects.

CI runs on every push: ruff, a test matrix across Python 3.10/3.11/3.12 on Ubuntu and Windows, a full end-to-end pipeline run with **regression gates on the metrics** (tier-1 precision must stay at 1.000, recall ≥ 0.85, F1 ≥ 0.82, every hard defect family at 1.000 recall), and a Docker build with an API smoke test.

---

## Adapting this to your own dataset

The housing data is a vehicle. The structure transfers.

**1. Write your contract** in `src/dqd/schema.py`:

```python
MY_SCHEMA = TableSchema(
    numeric=(
        NumericSpec("amount", minimum=0, maximum=1_000_000_000),
        NumericSpec("quantity", minimum=0, maximum=10_000),
    ),
    categorical=(
        CategoricalSpec("status", ("pending", "settled", "failed")),
    ),
    cross_field=(
        CrossFieldSpec("refund_le_amount", "refund", "amount", "<=",
                       "A refund never exceeds the original amount."),
    ),
)
```

Only encode invariants that hold for **100%** of your reference data. Anything softer belongs to the model, not the rule engine.

**2. Re-weight the defect mix** in `configs/default.yaml` to match the failures you actually see. If your ETL never transposes digits but frequently swaps columns, say so.

**3. Adjust the swappable pairs and outlier ranges** in `src/dqd/corruption.py` — `SWAPPABLE_PAIRS` and `PLAUSIBLE_OUTLIER_RANGES` are the two dataset-specific constants.

**4. Add derived ratios** in `RATIO_DEFINITIONS` in `src/dqd/features.py`. These carry the relational signal; for transactions, `amount / quantity` is the obvious one.

**5. Run `dqd report`** and read the per-family recall table. It tells you exactly which defect families your contract already covers and which ones need the model.

The residual encoder, rule engine, feature extractor, pipeline, metrics, CLI, and API need no changes — they all read the schema.

---

## Reproducibility

- **Every random source is seeded.** Corruption (`numpy.random.default_rng`), splitting, and every estimator take explicit seeds from the config.
- **`Date.now()`-style nondeterminism is absent** from the pipeline; the only timestamp is the `trained_at` field in the model metadata.
- **`dqd report` is reproducible.** Two runs on the same config produce byte-identical `strategy_metrics.csv`, `per_defect_recall.csv`, `model_comparison.csv` and `threshold_curve.csv`. `feature_importance.csv` keeps an identical *ranking* but its values differ in the last digit (max delta ~1e-16): that is float accumulation order inside the parallel random-forest predict path (`n_jobs=-1`), not a seeding gap.
- **Every figure and every number in this README** comes from `artifacts/` and `docs/images/`, both written by that one command. Documentation cannot drift from the code that produced it.
- **The model artifact carries its provenance**: `artifacts/metadata.json` records the estimator, the `dqd` version, the training timestamp, the row count, the positive rate, all 71 feature names in order, the threshold, and the full config used.

```bash
dqd report && cat artifacts/summary.json
```

---

## FAQ

<details>
<summary><b>Why not just use Great Expectations, Pandera, or Soda?</b></summary>

You should — for tier 1. Those tools are mature, well-documented schema validators, and the rule engine here is a small, dependency-free version of what they do. Swapping `dqd.rules` for Pandera would be a contained change.

The point of this repository is tier 2, and the measurement that shows tier 2 is necessary. A schema validator catches 65.5% of the defects in this experiment and is structurally incapable of catching the rest. That number is the argument.
</details>

<details>
<summary><b>Why is <code>n_rules_fired</code> a feature? Isn't that leakage?</b></summary>

No. It is computed from the record itself by a function that never sees a label — the same function that runs at serving time. It is exactly as available in production as `price` is.

It dominates the importance ranking because 54% of injected defects are hard ones, and the rules identify those perfectly. That is the model correctly learning to defer to a better detector where one exists. The interesting question — what does the model add? — is answered by the per-family recall table, not by importance ranks.
</details>

<details>
<summary><b>Why 15% defects? Real data isn't that dirty.</b></summary>

Real batches are often much dirtier at the file level and much cleaner at the row level. 15% is a compromise: high enough that per-family recall is measurable on 545 clean rows, low enough that the majority-class baseline is still embarrassing (84.7% accuracy).

Change `corruption.rate` and re-run. The relative ordering of the strategies is stable; the absolute numbers move as you would expect.
</details>

<details>
<summary><b>Why is the corruption synthetic instead of using a real dirty dataset?</b></summary>

Because per-family recall needs per-family ground truth. On a real dirty dataset you know some records are bad; you rarely know *which cell* went wrong and *why*, which means you cannot say "tier 1 catches 100% of type violations and 0% of unit-scale errors". That decomposition is the whole contribution.

The defect families are drawn from real data-entry and ETL failure modes. The mix is a modelling assumption, and it is a config field so you can change it.
</details>

<details>
<summary><b>Why random forest over gradient boosting?</b></summary>

It won, measured on identical inputs — see the [estimator comparison](#estimator-comparison). Higher recall (0.911 vs 0.810), higher F1 (0.879 vs 0.777), higher PR-AUC (0.938 vs 0.878).

`hist_gradient_boosting` is likely under-tuned; its default early stopping fires quickly on 2,392 rows. The comparison runs on every `dqd evaluate`, so if that changes you will see it.
</details>

<details>
<summary><b>Can I use this without training a model?</b></summary>

Yes. `POST /validate` and `RuleEngine` need no model at all. Tier 1 gives you precision 1.000 at recall 0.655 with zero training, zero artifacts, and full explainability. That is a genuinely useful system on its own — it is just not the whole system.
</details>

---

## Roadmap

| Item | Why |
|---|---|
| Conditional residual for `area` given `price` and `price_per_area` jointly | The most direct attack on the `digit_transposition` blind spot |
| Automatic invariant mining (functional dependencies, approximate constraints) | Strengthens tier 1 without hand-writing rules |
| Drift detection on the fitted reference statistics | The contract is static; the world is not |
| Cell-level attribution for tier 2 verdicts | Tier 1 already says *which cell*; tier 2 only says *which row* |
| Isolation-forest ensemble member for unsupervised anomaly coverage | Catches defect families absent from the training mix |
| Parquet and streaming input | 545 rows fit in memory; 545 million do not |

---

## License

[MIT](LICENSE).

Dataset: the [Housing Prices dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) from Kaggle, 545 records, redistributed here for reproducibility.
