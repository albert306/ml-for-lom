# Machine Learning for Levels of Measurement
Automatic classification of the **level of measurement** of [UCI Machine Learning Repository](https://archive.ics.uci.edu/) attributes.

## Setup

Python 3.14. Install the pinned package versions:

```
pip install -r requirements.txt
```

This covers the full stack (`ucimlrepo`, `pandas`, `scikit-learn`, `scipy`, `sentence-transformers`, `optuna`, `seaborn`, `matplotlib`, `tqdm`, `openpyxl`). The notebooks are run using Jupyter.

All modules use relative imports (`framework/` is a package), but notebooks reference data via relative paths — **run Jupyter with the working directory `framework/`**.

## Reproduce the results

### 1. Create the attribute labeling sheet (corpus)

Run `scripts/create-labeling-sheet.ipynb`. It lists all available UCI datasets, fetches their variable metadata, and writes a labeling spreadsheet in Excel containing one row per attribute. Manually annotate the sheet and save it as `data/attribute-labeling.xlsx`. Add a `level_of_measurement` column with the level code for every attribute.

Or simply use the manually labeled spreadsheet already present (`data/attribute-labeling.xlsx`).

### 2. Build the feature matrix

In `framework/main.ipynb` (CWD = `framework/`):

```python
from framework import Dataset

dataset = Dataset(dataset_source="build")
dataset.save()
```

This fetches the labeled UCI repos via `ucimlrepo` (~45 min) and embeds each attribute name with `all-MiniLM-L6-v2`. It writes `data/dataset.csv` and `data/columns.json`. Afterwards load with `Dataset(dataset_source="load")`. Rebuild only after editing labels or feature code. 

### 3. Run experiments

Execute `framework/main.ipynb` top to bottom (CWD = `framework/`). It:

1. Loads the dataset and runs the default-parameter grid over all `Classifier × Imputation × FeatureSubset × Scaling` combinations (~60 min) and stores results via `ResultStore`.
2. Computes the baseline results
3. Displays figures for imputation, feature subset, and scaling strategy.
4. Runs Optuna hyperparameter tuning for all classifiers using a fixed preprocessing configuration (~300 min).
5. Displays figures for Optuna uplift, and per-class F1-scores.
6. Runs the ablation analysis (permutation importance, confusion matrices) for the top two pipelines and displays the results.
7. Computes the out-of-fold predictions of the top two pipelines.

The full design space is defined as Enums in `framework/options.py`. To add classifiers or preprocessing strategies edit `framework/options.py`. Additionally, edit `framework/models.py` (Optuna hyperparameter ranges and model initializations) and `framework/pipeline.py` (preprocessing implementation).