# =============================================================================
# STAGE 1 - Original vs preprocessed dataset
# =============================================================================
# Question: does training on the PREPROCESSED dataset (duplicates and invalid
# rows removed) change the results compared with the ORIGINAL dataset?
#
# Idea: for each of the 5 models, train it twice in every split:
#   Model A -> trained on the ORIGINAL training rows
#   Model B -> trained on the PREPROCESSED training rows
# and test BOTH on exactly the same test samples. Repeat for 50 splits
# (stratified 5-fold cross-validation, repeated 10 times).
#
# Run:  python stage1_original_vs_preprocessed.py
# Needs: numpy, pandas, scipy, scikit-learn, matplotlib
# =============================================================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")  # hide convergence warnings from the neural network


# -----------------------------------------------------------------------------
# 0. Settings
# -----------------------------------------------------------------------------
FOLDER = Path(__file__).resolve().parent          # folder where this script is
ORIGINAL_FILE = FOLDER / "fault_data.csv"
PREPROCESSED_FILE = FOLDER / "fault_data_higienizado.csv"
RESULTS_FOLDER = FOLDER / "stage1_results"
RESULTS_FOLDER.mkdir(exist_ok=True)

N_FOLDS = 5
N_REPEATS = 10             # 10 repeats x 5 folds = 50 splits
RANDOM_STATE = 42          # fixed seed -> the same splits every time

FEATURES = ["Irradiance", "Temperature", "Voc", "Isc", "Vmp", "Imp",
            "Fill factor", "N modules", "N string", "N parallel"]
TARGET = "Fault"
CLASSES = {1: "Open Circuit", 2: "Overheating", 3: "Short Circuit",
           4: "Aging", 5: "Shading/Soiling"}


# -----------------------------------------------------------------------------
# 1. Load the two datasets
# -----------------------------------------------------------------------------
# The original file uses ";" as separator and "," as decimal mark.
original = pd.read_csv(ORIGINAL_FILE, sep=";", decimal=",")
preprocessed = pd.read_csv(PREPROCESSED_FILE)

# Give both files the same short column names
original.columns = FEATURES + [TARGET]
preprocessed.columns = FEATURES + [TARGET]

print(f"Original dataset:     {len(original)} rows")
print(f"Preprocessed dataset: {len(preprocessed)} rows")


# -----------------------------------------------------------------------------
# 2. Give every unique sample an ID
# -----------------------------------------------------------------------------
# Identical rows (duplicates) get the SAME ID. Later, when a sample is in the
# test set, every row with its ID is removed from training, so no copy of a
# test sample can ever be used for training.

# Turn each row into a text "key", e.g. "450|25|42.304|...|5"
original_keys = original.round(6).astype(str).agg("|".join, axis=1)
preprocessed_keys = preprocessed.round(6).astype(str).agg("|".join, axis=1)

# Number the unique keys: first unique row -> 0, second -> 1, ...
key_to_id = {key: i for i, key in enumerate(original_keys.unique())}

original["sample_id"] = original_keys.map(key_to_id)
preprocessed["sample_id"] = preprocessed_keys.map(key_to_id)

# Safety checks: preprocessing should only REMOVE rows
assert preprocessed["sample_id"].notna().all(), "A preprocessed row is not in the original data"
assert preprocessed["sample_id"].is_unique, "The preprocessed data still has duplicates"

print(f"Unique samples in the original dataset: {original['sample_id'].nunique()}")


# -----------------------------------------------------------------------------
# 3. Create the 50 train/test splits and save them
# -----------------------------------------------------------------------------
# The splits are made on the preprocessed rows (all unique). "Stratified" means
# every test set keeps the class proportions of the full dataset.
splitter = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS,
                                   random_state=RANDOM_STATE)

split_rows = []
for split_number, (train_index, test_index) in enumerate(
        splitter.split(preprocessed[FEATURES], preprocessed[TARGET]), start=1):
    for sample_id in preprocessed["sample_id"].iloc[test_index]:
        split_rows.append({
            "split": split_number,
            "repeat": (split_number - 1) // N_FOLDS + 1,
            "fold": (split_number - 1) % N_FOLDS + 1,
            "sample_id": sample_id,
        })

splits = pd.DataFrame(split_rows)
splits.to_csv(RESULTS_FOLDER / "splits.csv", index=False)
n_splits = splits["split"].nunique()
print(f"Created {n_splits} splits (saved in splits.csv: test samples of every split)")


# -----------------------------------------------------------------------------
# 4. The five models (default hyperparameters)
# -----------------------------------------------------------------------------
# Models that use distances or gradients get a StandardScaler first.
# Gaussian Naive Bayes is not in this dictionary: it is written by hand in
# step 5, directly from the formula.
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=2000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "Neural Network (MLP)": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000,
                      random_state=RANDOM_STATE)),
}
model_names = ["Logistic Regression", "KNN", "Random Forest",
               "Gaussian Naive Bayes", "Neural Network (MLP)"]


# -----------------------------------------------------------------------------
# 5. Train and test: every split x every model x both datasets
# -----------------------------------------------------------------------------
results = []

for split_number in range(1, n_splits + 1):
    test_ids = splits.loc[splits["split"] == split_number, "sample_id"]

    # Same test set for Model A and Model B (preprocessed rows with test IDs)
    test = preprocessed[preprocessed["sample_id"].isin(test_ids)]

    # Training sets: everything whose ID is NOT in the test set
    train_original = original[~original["sample_id"].isin(test_ids)]          # Model A
    train_preprocessed = preprocessed[~preprocessed["sample_id"].isin(test_ids)]  # Model B

    for model_name in model_names:
        for dataset_name, train in [("original", train_original),
                                    ("preprocessed", train_preprocessed)]:

            if model_name == "Gaussian Naive Bayes":
                # --- Gaussian Naive Bayes by hand ---------------------------
                X_train = train[FEATURES].values
                y_train = train[TARGET].values
                classes = np.unique(y_train)

                # Distribution of each feature in each class + prior of each class
                epsilon = 1e-9 * X_train.var(axis=0).max()  # some features are constant in a class
                means, stds, priors = {}, {}, {}
                for c in classes:
                    X_c = X_train[y_train == c]
                    means[c] = X_c.mean(axis=0)
                    stds[c] = np.sqrt(X_c.var(axis=0) + epsilon)
                    priors[c] = len(X_c) / len(X_train)

                # log(prior) + sum of the log-likelihoods; pick the biggest
                predictions = []
                for x in test[FEATURES].values:
                    posterior = {}
                    for c in classes:
                        log_likelihoods = stats.norm.logpdf(x, means[c], stds[c])
                        posterior[c] = np.log(priors[c]) + np.sum(log_likelihoods)
                    predictions.append(max(posterior, key=posterior.get))
                predictions = np.array(predictions)
            else:
                # --- scikit-learn models -------------------------------------
                model = models[model_name]
                model.fit(train[FEATURES], train[TARGET])
                predictions = model.predict(test[FEATURES])

            true_labels = test[TARGET]

            row = {
                "split": split_number,
                "model": model_name,
                "dataset": dataset_name,
                "n_train": len(train),
                "n_test": len(test),
                "accuracy": accuracy_score(true_labels, predictions),
                "balanced_accuracy": balanced_accuracy_score(true_labels, predictions),
                "macro_f1": f1_score(true_labels, predictions, average="macro"),
            }
            # Recall of each fault type
            recalls = recall_score(true_labels, predictions, labels=list(CLASSES),
                                   average=None, zero_division=0)
            for class_name, recall in zip(CLASSES.values(), recalls):
                row[f"recall {class_name}"] = recall
            results.append(row)

    print(f"  split {split_number}/{n_splits} done")

results = pd.DataFrame(results)
results.to_csv(RESULTS_FOLDER / "per_split_results.csv", index=False)


# -----------------------------------------------------------------------------
# 6. Summary and significance test (corrected resampled t-test)
# -----------------------------------------------------------------------------
# For each model: difference = preprocessed - original, one value per split.
# The corrected t-test (Nadeau & Bengio, 2003) accounts for the fact that the
# splits share training data, so it does not exaggerate significance.
n_train = results.loc[results["dataset"] == "preprocessed", "n_train"].mean()
n_test = results["n_test"].mean()

summary = []
for model_name in model_names:
    model_results = results[results["model"] == model_name]
    a = model_results[model_results["dataset"] == "original"].sort_values("split")
    b = model_results[model_results["dataset"] == "preprocessed"].sort_values("split")

    difference = b["balanced_accuracy"].values - a["balanced_accuracy"].values

    corrected_se = np.sqrt((1 / n_splits + n_test / n_train) * np.var(difference, ddof=1))
    t = difference.mean() / corrected_se if corrected_se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=n_splits - 1)

    summary.append({
        "model": model_name,
        "bal_acc_original_mean": a["balanced_accuracy"].mean(),
        "bal_acc_original_sd": a["balanced_accuracy"].std(),
        "bal_acc_preprocessed_mean": b["balanced_accuracy"].mean(),
        "bal_acc_preprocessed_sd": b["balanced_accuracy"].std(),
        "difference_mean": difference.mean(),
        "difference_sd": difference.std(ddof=1),
        "t": t,
        "p_value": p,
        "shading_recall_original": a["recall Shading/Soiling"].mean(),
        "shading_recall_preprocessed": b["recall Shading/Soiling"].mean(),
    })

summary = pd.DataFrame(summary)
summary.to_csv(RESULTS_FOLDER / "summary.csv", index=False)


# -----------------------------------------------------------------------------
# 7. Readable report (printed and saved as report.txt)
# -----------------------------------------------------------------------------
lines = [
    "STAGE 1 - ORIGINAL vs PREPROCESSED DATASET (default hyperparameters)",
    "=" * 78,
    f"{n_splits} splits ({N_REPEATS} repeats x {N_FOLDS} folds), "
    f"~{n_test:.0f} test samples per split, same test set for both datasets",
    "",
    "Balanced accuracy (%), mean +/- SD over splits",
    f"{'Model':<22}{'Original':>15}{'Preprocessed':>15}{'Difference':>12}{'p-value':>10}",
]
for _, s in summary.iterrows():
    lines.append(
        f"{s['model']:<22}"
        f"{100 * s['bal_acc_original_mean']:8.1f} +/- {100 * s['bal_acc_original_sd']:3.1f}"
        f"{100 * s['bal_acc_preprocessed_mean']:8.1f} +/- {100 * s['bal_acc_preprocessed_sd']:3.1f}"
        f"{100 * s['difference_mean']:+12.2f}"
        f"{s['p_value']:10.3f}"
    )
lines += [
    "",
    "Shading/Soiling recall (%), mean over splits",
    f"{'Model':<22}{'Original':>15}{'Preprocessed':>15}",
]
for _, s in summary.iterrows():
    lines.append(f"{s['model']:<22}{100 * s['shading_recall_original']:15.1f}"
                 f"{100 * s['shading_recall_preprocessed']:15.1f}")
lines += [
    "",
    "Difference = preprocessed - original. p-value from the corrected resampled",
    "t-test (Nadeau & Bengio, 2003); p < 0.05 means a significant difference.",
]
report = "\n".join(lines)
print("\n" + report)
(RESULTS_FOLDER / "report.txt").write_text(report + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# 8. Figures
# -----------------------------------------------------------------------------
COLOR_ORIGINAL = "#f47230"
COLOR_PREPROCESSED = "#257de0"
model_names = summary["model"].tolist()
y = np.arange(len(model_names))

# Figure 1 - balanced accuracy, original vs preprocessed (mean +/- SD)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.errorbar(100 * summary["bal_acc_original_mean"], y + 0.12,
            xerr=100 * summary["bal_acc_original_sd"], fmt="o", markersize=8,
            color=COLOR_ORIGINAL, label="Original")
ax.errorbar(100 * summary["bal_acc_preprocessed_mean"], y - 0.12,
            xerr=100 * summary["bal_acc_preprocessed_sd"], fmt="o", markersize=8,
            color=COLOR_PREPROCESSED, label="Preprocessed")
ax.set_yticks(y)
ax.set_yticklabels(model_names)
ax.invert_yaxis()
ax.set_xlabel("Balanced accuracy (%) - mean ± SD over splits")
ax.set_title("Original vs preprocessed training data (same test sets)", loc="left")
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_balanced_accuracy.png", dpi=200)
plt.close(fig)

# Figure 2 - difference per split (one dot per split; black line = mean)
fig, ax = plt.subplots(figsize=(9, 4.5))
for i, model_name in enumerate(model_names):
    model_results = results[results["model"] == model_name]
    a = model_results[model_results["dataset"] == "original"].sort_values("split")
    b = model_results[model_results["dataset"] == "preprocessed"].sort_values("split")
    difference = 100 * (b["balanced_accuracy"].values - a["balanced_accuracy"].values)
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(difference))
    ax.scatter(difference, i + jitter, s=15, alpha=0.5, color=COLOR_PREPROCESSED)
    ax.plot([difference.mean()] * 2, [i - 0.3, i + 0.3], color="black", linewidth=2)
ax.axvline(0, color="gray", linewidth=1)
ax.set_yticks(y)
ax.set_yticklabels(model_names)
ax.invert_yaxis()
ax.set_xlabel("Balanced accuracy difference, preprocessed − original (points)")
ax.set_title("Difference per split (right of 0 = preprocessed better)", loc="left")
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_difference_per_split.png", dpi=200)
plt.close(fig)

# Figure 3 - Shading/Soiling recall
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(y - 0.2, 100 * summary["shading_recall_original"], width=0.4,
       color=COLOR_ORIGINAL, label="Original")
ax.bar(y + 0.2, 100 * summary["shading_recall_preprocessed"], width=0.4,
       color=COLOR_PREPROCESSED, label="Preprocessed")
ax.set_xticks(y)
ax.set_xticklabels([name.replace(" ", "\n", 1) for name in model_names])  # long names on 2 lines
ax.set_ylim(0, 105)
ax.set_ylabel("Recall (%) - mean over splits")
ax.set_title("Shading/Soiling recall (same test sets)", loc="left")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_shading_recall.png", dpi=200)
plt.close(fig)

print(f"\nAll results saved in: {RESULTS_FOLDER}")