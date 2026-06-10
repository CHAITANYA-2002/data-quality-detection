# BAD_DATA

Machine learning workflow for detecting corrupted tabular records in a housing dataset. The notebook creates controlled data-quality issues, cleans and encodes the data, trains classifiers, and compares model behavior on generated bad-data samples.

## Why This Project Matters

Real datasets often contain missing values, invalid categories, outliers, and logical inconsistencies. This project treats those issues as a supervised detection problem so they can be flagged before downstream modeling or analytics.

## Core Workflow

1. Load the housing dataset.
2. Inject synthetic corruption into selected columns.
3. Preprocess categorical and numerical features.
4. Engineer additional signals such as price-per-area and transformed numerical features.
5. Train and compare tree-based classifiers.
6. Review confusion matrices, feature importance, and accuracy comparisons.

## Data Issues Simulated

| Issue Type | Examples |
|---|---|
| Missing values | Random blank values across selected features |
| Invalid values | Placeholder strings, malformed categories, impossible entries |
| Outliers | Unrealistic negative or extreme numerical values |
| Logical conflicts | Inconsistent categorical combinations |

## Repository Structure

```text
BAD_DATA/
|-- Data/
|-- bad_data.ipynb
|-- requirements.txt
|-- README.md
```

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | pandas, NumPy |
| Modeling | scikit-learn, XGBoost |
| Visualization | matplotlib, seaborn |
| Environment | Jupyter Notebook |

## Getting Started

```bash
git clone https://github.com/CHAITANYA-2002/BAD_DATA.git
cd BAD_DATA
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook bad_data.ipynb
```

## Review Checklist

- Open `bad_data.ipynb` for the full experiment.
- Review the corruption generation logic before model training.
- Compare model metrics and confusion matrices.
- Inspect feature importance to understand what the classifiers are learning.

## Future Improvements

- Add a lightweight `src/` pipeline so the notebook logic can be reused from the command line.
- Add tests for corruption generation and preprocessing.
- Add a small Streamlit or FastAPI demo for interactive bad-record detection.
