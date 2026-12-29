# PV fault detection - data-centric benchmark (RC version)

Machine-learning benchmark for classifying photovoltaic (PV) faults
(Open Circuit, Overheating, Short Circuit, Aging, Shading/Soiling) from
electrical and environmental measurements, with a data-centric analysis.

## Data

| File | Rows | Description |
|---|---|---|
| `fault_data.csv` | 700 | Original dataset (`;` separator, decimal comma) |
| `fault_data_higienizado.csv` | 656 | Preprocessed: 28 duplicate rows and 16 invalid rows removed |

The 16 invalid rows are Open Circuit samples whose open-circuit voltage (Voc)
stays at 19.016 V at every temperature, which is physically implausible.

## Pipeline

Run the scripts in this order. Each one reads the outputs of the previous ones.

| Script | Question | Results folder |
|---|---|---|
| `stage1_original_vs_preprocessed.py` | Does training on the preprocessed data change the results? | `stage1_results/` |
| `stage2_tuning.py` | Which model is best after hyperparameter tuning? Feature correlation and importance | `stage2_results/` |
| `stage3_data_centric.py` | How do changes to the data (balancing, missing values, sensor loss, physics features, wrong labels) affect fixed models? | `stage3_results/` |

Each script has its settings at the top (file names, `QUICK_TEST`, ...).
Set `QUICK_TEST = True` in stages 2 and 3 to run only 3 splits as a check.

## Methodology

- **Same 50 splits everywhere**: stratified 5-fold cross-validation repeated
  10 times (fixed seed), created in stage 1 and saved in `stage1_results/splits.csv`.
- **No duplicate leakage**: every unique sample has an ID; copies of a test
  sample are never used for training.
- **Tuning without touching the test sets**: grid search with an inner 5-fold
  CV inside each training set (nested cross-validation).
- **Statistics**: paired comparisons over the splits with the corrected
  resampled t-test (Nadeau & Bengio, 2003).
- **Models**: Logistic Regression, KNN, Random Forest, Gaussian Naive Bayes
  (written by hand in stage 1) and a neural network (MLP).

## Known limitations

- The data consists of fine irradiance and temperature sweeps, so most test
  samples have a near-identical training sample. Absolute scores are therefore
  optimistic; comparisons between methods remain valid (same splits).
- Fill factor is computed from the other measurements (Vmp·Imp / Voc·Isc).
- The configuration N string = 1 appears only in Short Circuit samples.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1          (Windows; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```
