# Architecture

How the package is put together, what each boundary guarantees, and where to change things.

For results and the user-facing tour, see the [README](../README.md). For the experimental design, see [METHODOLOGY.md](METHODOLOGY.md).

---

## Dependency graph

Every module depends on `schema`; nothing depends on `cli`, `api` or `report`. There are no cycles.

```mermaid
flowchart BT
    schema["schema.py<br/><i>the contract</i>"]
    rules["rules.py"]
    corruption["corruption.py"]
    residuals["residuals.py"]
    features["features.py"]
    model["model.py"]
    evaluate["evaluate.py"]
    config["config.py"]
    pipeline["pipeline.py"]
    report["report.py"]
    cli["cli.py"]
    api["api.py"]

    rules --> schema
    corruption --> schema
    residuals --> schema
    residuals --> rules
    features --> schema
    features --> rules
    features --> residuals
    model --> schema
    model --> rules
    model --> features
    evaluate --> corruption
    config --> corruption
    pipeline --> config
    pipeline --> corruption
    pipeline --> evaluate
    pipeline --> features
    pipeline --> model
    pipeline --> rules
    report --> pipeline
    cli --> pipeline
    cli --> report
    api --> model
    api --> rules
```

`report`, `cli` and `api` are leaves: you can delete any of them without touching the core.

---

## Boundaries and what each one guarantees

### `schema.py` — the contract

Frozen dataclasses with validation in `__post_init__`. Constructing an invalid spec raises immediately.

**Guarantee:** every other module derives its column lists, dtypes, bounds and vocabularies from here. There is no second place where "the columns" are written down.

```python
HOUSING_SCHEMA.columns            # contract order, numeric first
HOUSING_SCHEMA.numeric_columns
HOUSING_SCHEMA.categorical_columns
HOUSING_SCHEMA.numeric_spec("price")
HOUSING_SCHEMA.missing_columns(list(frame.columns))
```

### `corruption.py` — labelled defect generation

**Guarantee:** `inject()` never mutates its argument, and every returned label traces to a `DefectRecord` naming the row, the column, the family, and the before/after values.

Each row receives **at most one** defect family, which is what makes per-family recall unambiguous. The injector loop draws a family, tries to apply it, and redraws up to three times when the family is inapplicable to that row (a digit transposition needs two differing adjacent digits; a column swap needs two differing values). Rows that survive three failed draws are left clean rather than being mislabelled.

Soft injectors call `_breaks_cross_field()` before committing and roll back if the change would trip tier 1. Without that guard a "soft" defect can silently become a hard one and invalidate the entire two-tier comparison.

### `rules.py` — tier 1

**Guarantee:** stateless. `RuleEngine` holds a schema and a boolean; it has no fitted parameters, so it cannot leak, cannot drift, and produces identical output for identical input forever.

`evaluate()` returns a `RuleReport` with three views of the same information at different granularities:

| Attribute | Shape | Use |
|---|---|---|
| `cell_flags` | `(n, ~40)` bool | Feature extraction; `{rule}__{column}` columns |
| `rule_flags` | `(n, 7)` bool | Per-rule row verdicts |
| `predictions` | `(n,)` int8 | The row-level answer |
| `violations()` | tidy frame | Human-readable audit trail |

The `batches` parameter scopes duplicate detection. Everything else is row-local.

### `features.py` + `residuals.py` — tier 2 inputs

**Guarantee:** `fit()` returns a *new* instance. The receiver is never mutated, so an unfitted extractor cannot be accidentally used as a fitted one, and a fitted one cannot be silently refitted on test data.

```python
extractor = FeatureExtractor()          # unfitted
fitted = extractor.fit(train_frame)     # new object
extractor.is_fitted                     # False
fitted.transform(test_frame)            # 71 columns
```

This deliberately breaks sklearn's `fit(self) -> self` convention. The convention makes leakage a one-character typo; immutability makes it a type error.

`ResidualEncoder` tracks fittedness with an explicit flag rather than "has models", because a column with too few usable rows is skipped and reports a residual of `0.0`. That is graceful degradation, not an unfitted encoder, and the two states must be distinguishable.

### `model.py` — the serving contract

**Guarantee:** `DetectionModel` bundles the fitted extractor, the fitted estimator, the validation-chosen threshold, and the metadata. `save()` persists all four together; `load()` restores all four. Persisting the estimator alone is how train/serve skew gets in.

`score()` reindexes the feature matrix onto `metadata.feature_names` before predicting, so column ordering at serving time cannot silently permute the inputs.

`detect()` is the public entry point and returns a per-record explanation:

| Column | Meaning |
|---|---|
| `rule_violation` | Tier 1 verdict |
| `rules_fired` | Comma-separated rule names |
| `defect_probability` | Tier 2 score |
| `model_violation` | Tier 2 verdict at the threshold |
| `is_defective` | The union |
| `verdict` | `clean` / `rule_violation` / `model_anomaly` |

### `pipeline.py` — the leakage-proof ordering

**Guarantee:** clean rows are split before any corruption exists, transformers see training data only, the threshold is chosen on validation only, and the test split is scored once.

`Split` carries `frame`, `labels`, `defect_types` and `batches` together so they cannot be reindexed apart.

### `config.py` — validated settings

**Guarantee:** every model is `extra="forbid"` and `frozen=True`. A typo'd key raises at load; a mutation attempt raises at runtime.

---

## Extension points

| I want to... | Change |
|---|---|
| Support a different dataset | `schema.py`: a new `TableSchema`. Pass it to `RuleEngine`, `FeatureExtractor`, `inject`, `run`. |
| Add a defect family | `corruption.py`: add to `DefectType`, write an `_inject_*` function, register it in `_SINGLE_ROW_INJECTORS`, add a weight. Classify it into `HARD_DEFECTS` or `SOFT_DEFECTS` — the parametrised tests pick it up automatically. |
| Add a validation rule | `rules.py`: add a name to `RULE_NAMES` and emit `cells[f"{rule}__{column}"]` in `evaluate()`. `rule_flags` aggregates by prefix, so nothing else changes. |
| Add a feature | `features.py`: add to the `features` dict in `transform()`. Retrain — `metadata.feature_names` pins the order. |
| Add derived ratios | `features.py`: append to `RATIO_DEFINITIONS`. Value, robust z-score, and inclusion in the aggregate statistics all follow automatically. |
| Add an estimator | `model.py`: write a builder, register it in `MODEL_BUILDERS`, add defaults to `_DEFAULT_PARAMS`, extend the `Literal` in `config.ModelSettings.name`. |
| Change the threshold policy | `evaluate.py`: extend `choose_threshold` and the `Literal` in `ThresholdSettings.objective`. |
| Add a figure | `report.py`: write a `_plot_*` function and add it to `generate_figures`. `tests/test_report.py::EXPECTED_FIGURES` will tell you to update the manifest. |

---

## Decision record

### Why not one sklearn `Pipeline`?

A `Pipeline` would make `fit_transform` on the wrong split a one-line mistake and would hide the fit/transform boundary inside a container. The explicit ordering in `pipeline.run()` is longer but auditable: you can read the four lines that fit things and confirm they only ever see `dataset.train`.

The estimators themselves *are* sklearn-compatible, and `logistic_regression` is a `Pipeline` internally, so nothing here prevents using sklearn tooling.

### Why argparse instead of typer or click?

Six runtime dependencies is a feature. argparse is stdlib and covers seven subcommands without adding one.

### Why `HistGradientBoostingRegressor` for residuals?

Native NaN handling. The residual models must consume records that contain nulls and uncastable junk — imputing those inputs would reintroduce the exact failure this project was rewritten to fix.

### Why is `is_duplicate` allowed to be transductive?

Because duplicate detection genuinely is. A record is a duplicate only relative to the batch it arrived in. The alternative — a global registry of seen records — is a different system with different operational properties. The batch-scoped version is honest about what it computes, is tested (`test_duplicate_feature_is_batch_scoped`), and degrades to `0.0` for single-record scoring.

### Why does the model get `n_rules_fired` as a feature?

It is computed from the record by a function that never sees a label, and it is exactly as available in production as any other column. Withholding it would mean training a model that has to rediscover the contract from data — strictly worse, and not more honest. The honesty comes from reporting `rules_only` as a baseline so the reader can see what the model adds beyond it.

### Why replicate the corruption instead of bootstrapping?

Bootstrapping resamples rows, which would put the same clean row in a split more than once and inflate the effective sample size without adding information. Replication re-corrupts the same rows with independent seeds: the clean population is unchanged, the defect population is genuinely new, and each replica is a separate batch for duplicate scoping.
