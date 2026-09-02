# Findings

Two parts: a cell-by-cell audit of the original notebook, and an interpretation of what the rebuilt system actually shows.

---

## Part 1 — Audit of the original approach

The repository began as `bad_data.ipynb` (26 cells), `ANN.ipynb` (15 cells) and `camera.py`. All three remain in git history at commit `35a5ccd`; none is in the working tree.

### The core defect: a label that contradicted the data

```python
# original bad_data.ipynb, cell 10
y = (df_bad.isnull().sum(axis=1) > 0).astype(int)
X = preprocess_data(df_bad)
```

`introduce_errors` injected four families. Only one of them produces a null:

| Injected family | Produces a null? | Label assigned |
|---|---|---|
| Random `np.nan` | yes | **1** — correct |
| `"invalid"` in a numeric column | no | **0** — wrong |
| Negative value in `price`/`area`/… | no | **0** — wrong |
| `"random_value"` in a categorical column | no | **0** — wrong |

Three quarters of the injected defects were labelled clean. No estimator can recover from that; the target and the data disagree.

### The second defect: the signal was erased before training

`preprocess_data` ran `SimpleImputer(strategy="most_frequent")` over the whole frame, then `X` was built from the imputed result. The label was defined by missingness, and missingness had just been filled in.

The consequence is visible in the notebook's own output:

```text
Model Accuracy: 0.981651376146789

              precision    recall  f1-score   support
           0       0.98      1.00      0.99       107
           1       0.00      0.00      0.00         2
```

**Precision 0.00, recall 0.00, F1 0.00 on the positive class.** The model never predicted a single defect. The 98.17% is 107 ÷ 109 — the majority-class rate.

There is a third, quieter version of the same bug. `preprocess_data` began with:

```python
for col in categorical_cols:
    df[col] = df[col].astype(str)
```

which turns a categorical `NaN` into the literal string `"nan"`. `LabelEncoder` then encoded `"nan"` as a legitimate category, the imputer never saw it, and the row still carried label 1 from the null count. The same cell both created and destroyed the signal, in two different columns' worth of ways.

### The third defect: the held-out evaluation was not held out

```python
# original bad_data.ipynb, cell 12
df_test_bad = introduce_errors(df, num_missing=5, ...)   # `df` is the FULL dataset
y_pred_new = model.predict(df_test_clean)
print("New Test Data Accuracy:", test_accuracy)          # 0.9064220183486239
```

`df` is all 545 rows, including the 436 used for training. The "new corrupt data" was a re-corruption of the training set. 540 of its 545 rows had been seen during training.

The reported 90.6% is memorisation, and the classification report beneath it shows precision 0.02 on the positive class — two percent — which is the number that should have stopped the experiment.

### Full defect list

| # | Location | Defect |
|---|---|---|
| 1 | cell 10 | Label defined as a null-count proxy; 3 of 4 corruption families mislabelled |
| 2 | cell 6, 10 | Imputation applied before feature construction, erasing the labelled signal |
| 3 | cell 6 | `astype(str)` converts categorical `NaN` to the string `"nan"`, encoded as a valid category |
| 4 | cell 10 | Accuracy reported as the headline on a 1.8% positive class |
| 5 | cell 12 | "New unseen data" reused 540 of 545 training rows |
| 6 | cell 6, 10 | `LabelEncoder` and `SimpleImputer` fitted on the full dataset before splitting |
| 7 | cell 6 | `LabelEncoder` refitted per call, so category → integer mappings differ between train and test |
| 8 | cell 4, 17 | `np.random` used without a seed; results not reproducible |
| 9 | cell 4 | `np.random.randint` samples rows with replacement, so `num_missing=10` corrupts ≤ 10 distinct rows |
| 10 | cell 2 | Hardcoded absolute path `D:\Ck\Programming\github\BAD_DATA\Data\Housing.csv` |
| 11 | cell 7 | References `X` before it is defined (cell 10); output shows a stale, unencoded frame |
| 12 | cell 17 | `introduce_errors` redefined *after* training; the new version is never used |
| 13 | cell 19 | `feature_engineering` defined and never called |
| 14 | cell 21 | `RandomizedSearchCV` runs; `best_model` is never evaluated |
| 15 | cell 25 | Bar chart compares a test accuracy, a CV score, and another test accuracy on one axis |
| 16 | cell 4, 14 | `sns.barplot(x=…, y=…, palette=…)` without `hue` — deprecated |
| 17 | cell 4 | Assigning strings into numeric columns raises `FutureWarning` on every run |
| 18 | `requirements.txt` | A 156-package `pip freeze` including `digital-patient @ file:///C:/Users/chait/Downloads/…`, unresolvable for anyone else |
| 19 | `camera.py` | YOLOv5 webcam loop invoked at module import; unrelated to the project |
| 20 | `ANN.ipynb` | From-scratch network whose loss *rises* from 0.7242 to 0.7309 over 500 epochs; unrelated to the project |
| 21 | repo root | No tests, no packaging, no CI, no license, no `.gitignore` |

Defect #20 deserves a note since it was shipped as a working example: the backward pass applies `sigmoid_derivative(A2)` to `dA2 = A2 - y`, but `A2 - y` is *already* the combined gradient of binary cross-entropy through the sigmoid. Multiplying by the derivative a second time shrinks the gradient toward zero, and the loss climbs. Its 85.5% on `make_moons` is below what logistic regression achieves on the same data.

---

## Part 2 — What the rebuilt system shows

### The headline

| Strategy | Precision | Recall | F1 | Accuracy | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Flag nothing | 0.000 | 0.000 | 0.000 | 0.847 | – |
| Tier 1 rules only | 1.000 | 0.655 | 0.791 | 0.947 | 0.708 |
| Tier 1 + Tier 2 | 0.850 | 0.911 | 0.879 | 0.962 | 0.938 |

1,096 test records, 168 defective.

### Finding 1 — A schema contract is a strong baseline, and it is not enough

Tier 1 achieves **precision 1.000 and recall 0.655** with zero training, zero artifacts and complete explainability. That is a genuinely useful system. It is also the honest measure of how much of the "data quality ML" problem is not a machine-learning problem at all: two thirds of it is a validator someone did not write.

The remaining third is structural, not a tuning gap. `unit_scale`, `digit_transposition`, `column_swap` and `plausible_outlier` produce values that are the right type, inside range, and drawn from valid vocabularies. **No cell-level rule can reject them**, at any level of effort.

### Finding 2 — Reconstruction residuals are what close the gap

| Defect | Tier 1 | Tier 1 + Tier 2 |
|---|---:|---:|
| `unit_scale` | 0.000 | **1.000** |
| `plausible_outlier` | 0.000 | **1.000** |
| `column_swap` | 0.000 | **0.867** |
| `digit_transposition` | 0.000 | 0.071 |

The permutation-importance ranking says the same thing from the other direction. After `n_rules_fired` (which encodes tier 1), the top features are `stories__residual_z` and `bedrooms__residual_z` — the two halves of the `column_swap` signal — and `max_abs_robust_z`.

Before residual features were added, an earlier iteration of this system scored **0.000 on `unit_scale` and 0.000 on `column_swap`**. The rule flags and robust z-scores alone were not enough; asking "is this cell what the rest of the row predicts?" was.

### Finding 3 — F1 alone would have picked the wrong model

Both rows below are the full `rules_or_model` system, differing only in the tier 2 estimator:

| Estimator | Precision | Recall | F1 | `unit_scale` | `column_swap` | `plausible_outlier` |
|---|---:|---:|---:|---:|---:|---:|
| `random_forest` | 0.850 | **0.911** | **0.879** | **1.000** | **0.867** | **1.000** |
| `logistic_regression` | **0.913** | 0.810 | 0.858 | 0.737 | 0.400 | 0.600 |

The F1 gap is two points. The `column_swap` gap is forty-seven. On an earlier configuration of this experiment the F1 ordering actually reversed and favoured `logistic_regression`, which was blind to more than half of two soft families — a single aggregate number cannot express "is blind to an entire failure mode", which is precisely why per-family recall is the primary result here and F1 is a secondary one.

### Finding 4 — `digit_transposition` is mostly not detectable from the row

Recall of 0.071 is the system's clearest weakness, and about half of it is a property of the defect.

Enumerating all 1,308 possible adjacent-digit swaps on `area` across the 545 records:

| Resulting error | Share |
|---|---:|
| < 1% | 17.4% |
| < 2% | 26.5% |
| < 5% | 38.4% |
| < 10% | 50.4% |
| median | 9.4% |

**38% of transpositions change the floor area by under 5%.** A 3,185 sq ft house recorded as 3,158 sq ft is consistent with its own price, room counts and features. Detecting it requires an external source of truth, not a better model.

The other ~50% — swaps producing errors above 10% — *should* be catchable, and 0.071 says the current features do not extract all of that. The most promising next step is an `area` residual conditioned jointly on `price` and `price_per_area` rather than on the full feature set equally.

### Finding 5 — The false-positive cost is asymmetric and the threshold should reflect that

27 false positives out of 928 clean records (2.9%), against 15 missed defects out of 168 (8.9%). At `objective: f1` the system is roughly balanced. For a review queue that is usually the wrong balance — a false positive costs one analyst glance, a missed defect propagates into every downstream artifact — and `objective: recall_at_precision` exists for that.

The threshold sweep shows the shape of the trade explicitly, which is the point of publishing it rather than a single operating point.

### Finding 6 — Tests are the only thing that kept the design honest

Two invariant tests found real bugs that inspection had missed:

1. **`test_soft_defects_never_violate_the_contract`** caught `column_swap` and `plausible_outlier` incidentally violating `bathrooms <= bedrooms`. Left in place, a fraction of "soft" defects would have been silently rule-catchable, inflating tier 1's measured recall and understating tier 2's contribution.

2. **`test_digit_transposition_preserves_the_digit_multiset`** caught the injector turning `3000` into `300` — swapping the first two digits produces `"0300"`, and `int()` drops the leading zero. That is a 10× magnitude error masquerading as a subtle one, and it would have made `digit_transposition` look far more detectable than it is.

Both bugs would have made the headline result *better*. That is the direction bugs usually point, and it is the argument for asserting the invariants of an experimental design rather than only its outputs.

---

## Reproducing all of this

```bash
pip install -e ".[dev]"
dqd report                    # every number and figure above
cat artifacts/summary.json    # machine-readable
make cov                      # 154 tests, 96% coverage
```
