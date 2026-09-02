# Methodology

The experimental design, choice by choice, and the threats to validity that remain.

For results see the [README](../README.md#results-in-full); for the audit of the previous approach see [FINDINGS.md](FINDINGS.md).

---

## 1. Problem statement

**Given a record from a tabular batch, decide whether it contains a data-quality defect.**

Row-level binary classification, evaluated at the row level. Cell-level attribution is available for free from tier 1 (the rule engine names the offending cell) but is not available from tier 2, and is not claimed.

## 2. Why supervised, and where the labels come from

Real dirty datasets rarely come with per-cell ground truth. You know some records are bad; you seldom know which cell went wrong or why. Without that decomposition you cannot answer the question this project exists to answer — *which detector catches which kind of defect* — so the defects are injected and the injector records everything it does.

The label is **the provenance of the injection**, not a proxy computed from the corrupted data. This is the single most consequential choice in the design. A proxy label such as `row has a null` is only correct for corruption families that produce nulls; for every other family it labels defective rows as clean and makes the task unlearnable.

```python
result = inject(clean, CorruptionConfig(rate=0.15, seed=42))
result.labels           # 1 iff a DefectRecord names this row
result.defect_frame()   # row, column, family, original value, corrupted value
```

## 3. Defect design

Nine families, chosen so that the split between "a schema can express this" and "a schema cannot" is exhaustive and testable.

The **hard/soft split is the experimental variable.** If a soft defect could trip a rule, the claim that tier 2 catches something tier 1 cannot would be false, so the split is enforced by a parametrised test rather than by assertion:

```python
def test_soft_defects_never_violate_the_contract(clean_frame, defect):
    result = inject(clean_frame, _only(defect))
    flags = RuleEngine(check_duplicates=False).evaluate(result.frame).rule_flags
    assert not flags.drop(columns=["duplicate"]).any(axis=1).any()
```

This test found two real bugs: `column_swap` and `plausible_outlier` could incidentally violate `bathrooms <= bedrooms` and silently reclassify themselves. Both injectors now check and roll back.

### Choosing the contract bounds

Bounds are **domain** bounds, deliberately wide, never fitted to the sample:

- Fitting bounds to the sample makes every legitimate held-out extreme a false positive.
- Fitting bounds to the *training* sample specifically would leak the training distribution into a component advertised as unfitted.
- Wide bounds are what a real data contract looks like. `price >= 1000` is defensible from first principles; `price >= 1750000` is an artifact of 545 rows.

The `price` lower bound of 1,000 is load-bearing: it keeps the `unit_scale` defect (price ÷ 1000 ≈ 4,340) inside the contract so that tier 2 has to earn it.

### Corruption rate

15% of rows, one defect family each. High enough to measure per-family recall on a 545-row dataset; low enough that the majority-class baseline is still embarrassing (84.7% accuracy, zero recall).

## 4. Splitting protocol

```
545 clean records
  └─ train_test_split(test_size=0.25, seed=7)  ──────────► 137 clean test rows
       └─ train_test_split(val_size/(1-test_size), seed=7)
            ├─ 299 clean train rows
            └─ 109 clean validation rows
```

Then, and only then, corruption is injected into each split independently with different seeds.

**Why split before corrupting.** If you corrupt first and split after, a clean row and its corrupted twin can land on opposite sides of the boundary. The model then sees the answer at training time. The original notebook went further and evaluated on a re-corruption of the *entire* dataset, 540 of whose 545 rows were training rows.

**Test contamination is asserted, not assumed:**

```python
def test_clean_rows_never_cross_the_split_boundary(clean_frame, fast_settings):
    ...
    assert not signatures["train"] & signatures["test"]
```

## 5. Replication

545 clean rows leave ~21 defective test records. Split nine ways, some families get two. Per-family recall on n=2 is not a measurement.

Each split is therefore corrupted **8 times with independent seeds**:

| Split | Clean rows | Replicas | Total rows | Defective |
|---|---:|---:|---:|---:|
| train | 299 | 8 | 2,392 | 360 (15.05%) |
| validation | 109 | 8 | 872 | 128 (14.68%) |
| test | 137 | 8 | 1,096 | 168 (15.33%) |

Seeds are `base + split_index*1000 + replica`, so train uses 42–49, validation 1042–1049, test 2042–2049.

**What replication does and does not buy.** It multiplies the number of *defect instances* observed, which is what per-family recall needs. It does **not** multiply the diversity of the underlying clean population — the same 137 clean test rows appear in all eight test replicas. Confidence intervals computed as if all 1,096 rows were independent would be too narrow. The metrics here should be read as point estimates over a modest clean population, not as tight population estimates.

Each replica is tagged with a batch id, and duplicate detection is scoped within a batch. Without that, the same clean row appearing in eight replicas would be flagged as a duplicate eight times over.

## 6. Fitting protocol

| Component | Fitted on | Notes |
|---|---|---|
| `FeatureStats` (medians, MADs) | train rows that pass tier 1 | Rule-clean filtering uses the contract, not labels |
| `ResidualEncoder` (6 regressors) | train rows that pass tier 1 | Same filter; retains soft-defect contamination |
| Estimator | full corrupted train split | `class_weight="balanced_subsample"` |
| Decision threshold | validation split | `argmax F1` by default |

**Why filter the reference set with tier 1.** Robust statistics tolerate contamination, but a `price` of −47,213 or the string `"###"` should not define "normal" at all. Tier 1 removes exactly the records that break the stated contract, using information available at deployment time. Labels are never used for fitting anything.

**What contamination remains.** Soft defects survive the filter — roughly 7% of the reference rows (46% of the 15% corruption rate). Median/MAD statistics are robust to that by construction. The residual regressors are not immune, but shallow trees (`max_leaf_nodes=15`, `min_samples_leaf=10`) limit how far a 7% minority can pull the fit.

## 7. Metrics

| Metric | Reported | Used for a decision |
|---|---|---|
| Precision, recall, F1 | yes | yes |
| Average precision (PR-AUC) | yes | yes — the ranking-quality summary |
| ROC-AUC | yes | no — optimistic under class imbalance |
| Balanced accuracy, MCC | yes | no |
| Accuracy | yes | **never** |
| Per-family recall | yes | yes — the primary result |

Accuracy is reported only so the reader can see what it is worth: on this test split, "flag nothing" scores 0.847.

Per-family recall is the primary result because an aggregate of 0.911 could describe a detector that is uniformly decent or one that is perfect on five families and blind to four. Only one of those is shippable, and the aggregate cannot tell them apart.

## 8. Baselines

Two, on every run:

- **`majority_class`** — flag nothing. The floor no accuracy claim may sit near.
- **`rules_only`** — the schema contract alone. The real competition. A learned system that does not beat a validator has not justified its existence.

And the shipped system is scored as **`rules_or_model`**, the union, because that is what actually runs.

## 9. Estimator selection

Three estimators, identical 71 features, identical splits, each with its own validation-chosen threshold, all scored on the same test split.

`random_forest` was selected on recall (0.911), F1 (0.879) and PR-AUC (0.938). `logistic_regression` reaches higher precision (0.909) at 14 points less recall and is one config line away for precision-critical deployments.

No hyperparameter search is run. The defaults in `model._DEFAULT_PARAMS` are conventional and were not tuned against the test split — tuning against test is what defect #7 in the audit was about, and a proper nested-CV search is [on the roadmap](../README.md#roadmap) rather than faked here.

## 10. Threats to validity

| Threat | Severity | Mitigation / status |
|---|---|---|
| **Synthetic defects may not match real ones** | High | Families are drawn from real data-entry and ETL failure modes; the mix is configurable. Unresolved by construction — real per-cell ground truth is what is missing. |
| **One dataset, 545 clean rows** | High | Replication expands defect count, not clean diversity. Metrics would shift on another domain. |
| **Replicas share clean rows** | Medium | Documented above; treat metrics as point estimates, not tight interval estimates. |
| **Residual models trained on partly contaminated data** | Low | ~7% soft-defect contamination; shallow trees limit the effect. |
| **`is_duplicate` is batch-dependent** | Low | Documented and tested; disabled for single-record scoring. |
| **Estimator defaults are not tuned** | Low | Deliberate: an untuned honest comparison beats a tuned dishonest one. |
| **The contract encodes one cross-field invariant** | Low | More invariants would strengthen tier 1 and shrink tier 2's measured contribution — which would be a correct result, not a problem. |

## 11. What would change the conclusion

The conclusion of this work is: *a schema contract catches roughly two thirds of realistic tabular defects at perfect precision, and reconstruction residuals close most of the remaining gap.*

It would be undermined by:

- A hard-defect mix above ~90%, which would make tier 2's contribution marginal.
- A dataset with weak inter-column structure, where reconstruction residuals carry no signal.
- Defect families that are neither schema-expressible nor row-detectable (e.g. a value that is wrong only relative to an external system of record) making up most of the mix.

Each of these is testable by changing `corruption.weights` and re-running `dqd evaluate`.
