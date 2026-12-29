# =============================================================================
# STAGE 2 - Hyperparameter tuning, feature correlation and feature importance
# =============================================================================
# Uses only the PREPROCESSED dataset and the SAME splits as stage 1
# (stage1_results/splits.csv), so all results are directly comparable.
#
# In every split, for every model:
#   1. Default model -> trained on the training set, scored on the test set
#   2. Tuned model   -> a grid search with 5-fold CV INSIDE the training set
#                       picks the hyperparameters; the best setting is retrained
#                       on the whole training set and scored on the test set.
#                       The test set is never used to choose anything.
#
# Extra analyses:
#   - Feature correlation (which measurements carry the same information)
#   - Near-duplicate check (how close each test sample is to the training data)
#   - Feature importance in three ways (Random Forest impurity importance, and
#     permutation importance on the test sets for Random Forest and
#     Logistic Regression)
#
# Run stage 1 first (it creates splits.csv). Then:  python stage2_tuning.py
# Needs: numpy, pandas, scipy, scikit-learn, matplotlib
# =============================================================================

import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")  # hide convergence warnings from the neural network


# -----------------------------------------------------------------------------
# 0. Settings
# -----------------------------------------------------------------------------
FOLDER = Path(__file__).resolve().parent
ORIGINAL_FILE = FOLDER / "fault_data.csv"              # only used to recover the sample IDs
PREPROCESSED_FILE = FOLDER / "fault_data_higienizado.csv"
SPLITS_FILE = FOLDER / "stage1_results" / "splits.csv"
RESULTS_FOLDER = FOLDER / "stage2_results"
RESULTS_FOLDER.mkdir(exist_ok=True)

QUICK_TEST = False         # True = run only the first 3 splits, to check everything works
INNER_FOLDS = 5            # folds of the inner CV used for tuning
RANDOM_STATE = 42
N_JOBS = -1                # CPU cores for the grid search (-1 = all)

FEATURES = ["Irradiance", "Temperature", "Voc", "Isc", "Vmp", "Imp",
            "Fill factor", "N modules", "N string", "N parallel"]
TARGET = "Fault"
CLASSES = {1: "Open Circuit", 2: "Overheating", 3: "Short Circuit",
           4: "Aging", 5: "Shading/Soiling"}


# -----------------------------------------------------------------------------
# 1. Load the preprocessed dataset and recover the sample IDs from stage 1
# -----------------------------------------------------------------------------
original = pd.read_csv(ORIGINAL_FILE, sep=";", decimal=",")
data = pd.read_csv(PREPROCESSED_FILE)
original.columns = FEATURES + [TARGET]
data.columns = FEATURES + [TARGET]

# Same ID rule as stage 1: number the unique rows of the original dataset
original_keys = original.round(6).astype(str).agg("|".join, axis=1)
data_keys = data.round(6).astype(str).agg("|".join, axis=1)
key_to_id = {key: i for i, key in enumerate(original_keys.unique())}
data["sample_id"] = data_keys.map(key_to_id)

print(f"Preprocessed dataset: {len(data)} rows")


# -----------------------------------------------------------------------------
# 2. Feature correlation
# -----------------------------------------------------------------------------
# Pearson correlation between every pair of features (on the whole dataset:
# this only describes the data, no model is trained here).
correlation = data[FEATURES].corr()
correlation.to_csv(RESULTS_FOLDER / "feature_correlation.csv")

strong_pairs = []
for i, feature_1 in enumerate(FEATURES):
    for feature_2 in FEATURES[i + 1:]:
        r = correlation.loc[feature_1, feature_2]
        if abs(r) >= 0.8:
            strong_pairs.append((feature_1, feature_2, r))
strong_pairs.sort(key=lambda pair: -abs(pair[2]))


# -----------------------------------------------------------------------------
# 3. Load the stage 1 splits
# -----------------------------------------------------------------------------
splits = pd.read_csv(SPLITS_FILE)
split_numbers = sorted(splits["split"].unique())
if QUICK_TEST:
    split_numbers = split_numbers[:3]
n_splits = len(split_numbers)
print(f"Using {n_splits} splits from {SPLITS_FILE.name}")


# -----------------------------------------------------------------------------
# 4. Models and the hyperparameters to try (grid)
# -----------------------------------------------------------------------------
# Every model is a Pipeline whose last step is called "model", so all grid
# parameters start with "model__". Class weighting is NOT tuned here: balancing
# the classes is one of the data-centric interventions of stage 3.
models = {
    "Logistic Regression": (
        Pipeline([("scaler", StandardScaler()),
                  ("model", LogisticRegression(max_iter=5000))]),
        # Two penalties, each with every C (a list of two grids):
        #   L2 (l1_ratio = 0): shrinks all coefficients towards zero
        #   L1 (l1_ratio = 1): can set unimportant features' coefficients to exactly zero
        #   (the "saga" solver is needed for L1)
        [{"model__solver": ["lbfgs"], "model__l1_ratio": [0],
          "model__C": [0.01, 0.1, 1, 10, 100, 1000, 10000]},
         {"model__solver": ["saga"], "model__l1_ratio": [1],
          "model__C": [0.01, 0.1, 1, 10, 100, 1000, 10000]}],
    ),
    "KNN": (
        Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
        {"model__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21],
         "model__weights": ["uniform", "distance"],
         "model__p": [1, 2]},
    ),
    "Random Forest": (
        Pipeline([("model", RandomForestClassifier(random_state=RANDOM_STATE))]),
        # The default model keeps scikit-learn's 100 trees (same as stage 1);
        # the tuned model always uses 300 trees, for more stable results.
        {"model__n_estimators": [300],
         "model__max_depth": [None, 10],
         "model__min_samples_leaf": [1, 3],
         "model__max_features": ["sqrt", 0.5, None]},
    ),
    "Gaussian Naive Bayes": (
        # scikit-learn's version gives exactly the same predictions as the
        # hand-written one in stage 1, and works directly with GridSearchCV
        Pipeline([("model", GaussianNB())]),
        {"model__var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7,
                                  1e-6, 1e-5, 1e-4, 1e-3, 1e-2]},
    ),
    "Neural Network (MLP)": (
        Pipeline([("scaler", StandardScaler()),
                  ("model", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000,
                                          random_state=RANDOM_STATE))]),
        {"model__hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
         "model__alpha": [1e-4, 1e-2, 1.0],
         "model__learning_rate_init": [0.001, 0.01]},
    ),
}
# "KNN (k >= 3)" is not a separate grid search: it is the best KNN setting
# with k >= 3, taken from the same KNN grid search. It shows how much KNN
# depends on copying the single closest training sample (k = 1).
model_names = ["Logistic Regression", "KNN", "KNN (k >= 3)", "Random Forest",
               "Gaussian Naive Bayes", "Neural Network (MLP)"]

# Models whose feature importance is computed (permutation importance)
IMPORTANCE_MODELS = ["Random Forest", "Logistic Regression"]


# -----------------------------------------------------------------------------
# 5. Train, tune and test: every split x every model
# -----------------------------------------------------------------------------
results = []            # one row per split x model x setting (default / tuned)
chosen_params = []      # hyperparameters picked by the grid search in every split
importances = []        # feature importance per split
near_distance = []      # near-duplicate check

for n, split_number in enumerate(split_numbers, start=1):
    test_ids = splits.loc[splits["split"] == split_number, "sample_id"]
    is_test = data["sample_id"].isin(test_ids)
    X_train, y_train = data.loc[~is_test, FEATURES], data.loc[~is_test, TARGET]
    X_test, y_test = data.loc[is_test, FEATURES], data.loc[is_test, TARGET]

    # --- Near-duplicate check: distance from each test sample to the closest
    #     training sample, relative to the typical distance between samples
    scaler = StandardScaler().fit(X_train)
    train_scaled, test_scaled = scaler.transform(X_train), scaler.transform(X_test)
    closest, _ = NearestNeighbors(n_neighbors=1).fit(train_scaled).kneighbors(test_scaled)
    rng = np.random.default_rng(split_number)
    a = rng.integers(0, len(train_scaled), 2000)
    b = rng.integers(0, len(train_scaled), 2000)
    typical = np.median(np.linalg.norm(train_scaled[a] - train_scaled[b], axis=1))
    near_distance.extend(closest[:, 0] / typical)

    for model_name in models:
        pipeline, grid = models[model_name]

        # 1) Default hyperparameters
        pipeline.fit(X_train, y_train)
        default_predictions = pipeline.predict(X_test)

        # 2) Tuned: grid search with inner CV on the training set only
        inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True,
                                   random_state=RANDOM_STATE + split_number)
        search = GridSearchCV(pipeline, grid, cv=inner_cv,
                              scoring="balanced_accuracy", n_jobs=N_JOBS)
        search.fit(X_train, y_train)
        tuned_predictions = search.predict(X_test)

        # (name, tuned predictions, chosen hyperparameters, inner CV score)
        tuned_versions = [(model_name, tuned_predictions,
                           search.best_params_, search.best_score_)]

        # For KNN: also take the best setting with k >= 3 from the SAME grid search
        if model_name == "KNN":
            grid_results = pd.DataFrame(search.cv_results_)
            grid_results = grid_results[grid_results["param_model__n_neighbors"] != 1]
            best_row = grid_results.loc[grid_results["mean_test_score"].idxmax()]
            knn_k3 = clone(pipeline).set_params(**best_row["params"])
            knn_k3.fit(X_train, y_train)
            tuned_versions.append(("KNN (k >= 3)", knn_k3.predict(X_test),
                                   best_row["params"], best_row["mean_test_score"]))

        for name, tuned_preds, best_params, inner_score in tuned_versions:
            for setting, predictions in [("default", default_predictions),
                                         ("tuned", tuned_preds)]:
                row = {
                    "split": split_number,
                    "model": name,
                    "setting": setting,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "accuracy": accuracy_score(y_test, predictions),
                    "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                    "macro_f1": f1_score(y_test, predictions, average="macro"),
                }
                recalls = recall_score(y_test, predictions, labels=list(CLASSES),
                                       average=None, zero_division=0)
                for class_name, recall in zip(CLASSES.values(), recalls):
                    row[f"recall {class_name}"] = recall
                results.append(row)

            # Hyperparameters chosen in this split (without the "model__" prefix)
            params = {k.replace("model__", ""): v for k, v in best_params.items()}
            chosen_params.append({"split": split_number, "model": name,
                                  "params": str(params),
                                  "inner_cv_balanced_accuracy": inner_score})

        # --- Feature importance of the tuned model
        if model_name in IMPORTANCE_MODELS:
            # Permutation importance: shuffle one feature in the TEST set and
            # measure how much balanced accuracy drops (bigger drop = more important)
            perm = permutation_importance(search.best_estimator_, X_test, y_test,
                                          scoring="balanced_accuracy", n_repeats=5,
                                          random_state=RANDOM_STATE)
            for feature, value in zip(FEATURES, perm.importances_mean):
                importances.append({"split": split_number, "model": model_name,
                                    "method": "permutation", "feature": feature,
                                    "importance": value})
        if model_name == "Random Forest":
            # Impurity importance: how much each feature improves the tree splits
            forest = search.best_estimator_.named_steps["model"]
            for feature, value in zip(FEATURES, forest.feature_importances_):
                importances.append({"split": split_number, "model": model_name,
                                    "method": "impurity", "feature": feature,
                                    "importance": value})

    print(f"  split {n}/{n_splits} done")

results = pd.DataFrame(results)
chosen_params = pd.DataFrame(chosen_params)
importances = pd.DataFrame(importances)
near_distance = np.array(near_distance)

results.to_csv(RESULTS_FOLDER / "per_split_results.csv", index=False)
chosen_params.to_csv(RESULTS_FOLDER / "chosen_hyperparameters.csv", index=False)
importances.to_csv(RESULTS_FOLDER / "feature_importance_per_split.csv", index=False)


# -----------------------------------------------------------------------------
# 6. Summary: default vs tuned, and the corrected t-test
# -----------------------------------------------------------------------------
n_train = results["n_train"].mean()
n_test = results["n_test"].mean()

summary = []
for model_name in model_names:
    model_results = results[results["model"] == model_name]
    default = model_results[model_results["setting"] == "default"].sort_values("split")
    tuned = model_results[model_results["setting"] == "tuned"].sort_values("split")

    difference = tuned["balanced_accuracy"].values - default["balanced_accuracy"].values
    variance = np.var(difference, ddof=1) if n_splits > 1 else 0.0
    corrected_se = np.sqrt((1 / n_splits + n_test / n_train) * variance)
    t = difference.mean() / corrected_se if corrected_se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=max(n_splits - 1, 1))

    # Most frequently chosen hyperparameters
    counts = Counter(chosen_params.loc[chosen_params["model"] == model_name, "params"])
    best_params, times_chosen = counts.most_common(1)[0]

    row = {
        "model": model_name,
        "default_mean": default["balanced_accuracy"].mean(),
        "default_sd": default["balanced_accuracy"].std(),
        "tuned_mean": tuned["balanced_accuracy"].mean(),
        "tuned_sd": tuned["balanced_accuracy"].std(),
        "difference_mean": difference.mean(),
        "p_value": p,
        "final_params": best_params,
        "chosen_in_splits": f"{times_chosen}/{n_splits}",
    }
    for class_name in CLASSES.values():
        row[f"tuned recall {class_name}"] = tuned[f"recall {class_name}"].mean()
    summary.append(row)

summary = pd.DataFrame(summary).sort_values("tuned_mean", ascending=False)
summary.to_csv(RESULTS_FOLDER / "summary.csv", index=False)

# Compare the best tuned model with every other tuned model
best_model = summary.iloc[0]["model"]
best = results[(results["model"] == best_model) & (results["setting"] == "tuned")].sort_values("split")
comparisons = []
for model_name in summary["model"][1:]:
    other = results[(results["model"] == model_name) & (results["setting"] == "tuned")].sort_values("split")
    difference = best["balanced_accuracy"].values - other["balanced_accuracy"].values
    variance = np.var(difference, ddof=1) if n_splits > 1 else 0.0
    corrected_se = np.sqrt((1 / n_splits + n_test / n_train) * variance)
    t = difference.mean() / corrected_se if corrected_se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=max(n_splits - 1, 1))
    comparisons.append((model_name, difference.mean(), p))

# Average feature importance over the splits
mean_importance = (importances.groupby(["model", "method", "feature"])["importance"]
                   .agg(["mean", "std"]).reset_index())
mean_importance.to_csv(RESULTS_FOLDER / "feature_importance_summary.csv", index=False)


# -----------------------------------------------------------------------------
# 7. Readable report (printed and saved as report.txt)
# -----------------------------------------------------------------------------
lines = [
    "STAGE 2 - HYPERPARAMETER TUNING ON THE PREPROCESSED DATASET",
    "=" * 84,
    f"{n_splits} splits (same as stage 1), inner {INNER_FOLDS}-fold grid search scored by "
    "balanced accuracy",
    "",
    "Balanced accuracy on the test sets (%), mean +/- SD over splits, best first",
    f"{'Model':<22}{'Default':>15}{'Tuned':>15}{'Tuned-default':>15}{'p-value':>9}",
]
for _, s in summary.iterrows():
    lines.append(f"{s['model']:<22}"
                 f"{100 * s['default_mean']:8.1f} +/- {100 * s['default_sd']:3.1f}"
                 f"{100 * s['tuned_mean']:8.1f} +/- {100 * s['tuned_sd']:3.1f}"
                 f"{100 * s['difference_mean']:+15.2f}{s['p_value']:9.3f}")

lines += ["", f"Best tuned model: {best_model}. Difference to the other tuned models:",
          f"{'Other model':<22}{'Difference':>12}{'p-value':>9}"]
for model_name, difference, p in comparisons:
    lines.append(f"{model_name:<22}{100 * difference:+12.2f}{p:9.3f}")

lines += ["", "Recall per fault type, tuned models (%)",
          f"{'Model':<22}" + "".join(f"{name.split('/')[0]:>15}" for name in CLASSES.values())]
for _, s in summary.iterrows():
    lines.append(f"{s['model']:<22}" + "".join(
        f"{100 * s[f'tuned recall {name}']:15.1f}" for name in CLASSES.values()))

lines += ["", "Final hyperparameters (most frequently chosen across splits)"]
for _, s in summary.iterrows():
    lines.append(f"{s['model']:<22}{s['final_params']}  [chosen in {s['chosen_in_splits']} splits]")

lines += ["", "Near-duplicate check (standardised features)",
          f"Closest training sample to a test sample: median {100 * np.median(near_distance):.1f}% "
          "of the typical distance between two samples",
          f"Test samples with a training sample closer than 5% of that distance: "
          f"{100 * np.mean(near_distance < 0.05):.0f}%"]

lines += ["", "Strongly correlated feature pairs (|r| >= 0.8)"]
for feature_1, feature_2, r in strong_pairs:
    lines.append(f"  {feature_1:<14}{feature_2:<14}r = {r:+.2f}")

lines += ["", "Feature importance (mean over splits)",
          f"{'Feature':<14}{'RF impurity':>13}{'RF permutation':>16}{'LR permutation':>16}"]
pivot = mean_importance.pivot_table(index="feature", columns=["model", "method"], values="mean")
pivot = pivot.sort_values(("Random Forest", "permutation"), ascending=False)
for feature, row in pivot.iterrows():
    lines.append(f"{feature:<14}{row[('Random Forest', 'impurity')]:13.3f}"
                 f"{100 * row[('Random Forest', 'permutation')]:15.2f}%"
                 f"{100 * row[('Logistic Regression', 'permutation')]:15.2f}%")

lines += ["",
          "Notes: p-values from the corrected resampled t-test (Nadeau & Bengio, 2003).",
          "Permutation importance = drop in balanced accuracy when the feature is shuffled",
          "in the test set. Correlated features share their importance: shuffling one",
          "barely hurts if a correlated feature still carries the same information."]

report = "\n".join(lines)
print("\n" + report)
(RESULTS_FOLDER / "report.txt").write_text(report + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# 8. Figures
# -----------------------------------------------------------------------------
COLOR_DEFAULT = "#f47230"
COLOR_TUNED = "#257de0"
names = summary["model"].tolist()
y = np.arange(len(names))

# Figure 1 - feature correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6.5))
image = ax.imshow(correlation.values, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        value = correlation.values[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.6 else "black")
ax.set_xticks(range(len(FEATURES)))
ax.set_xticklabels(FEATURES, rotation=45, ha="right")
ax.set_yticks(range(len(FEATURES)))
ax.set_yticklabels(FEATURES)
fig.colorbar(image, ax=ax, label="Pearson correlation")
ax.set_title("Feature correlation (preprocessed dataset)", loc="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_feature_correlation.png", dpi=200)
plt.close(fig)

# Figure 2 - default vs tuned (mean +/- SD)
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.errorbar(100 * summary["default_mean"], y + 0.12, xerr=100 * summary["default_sd"],
            fmt="o", markersize=8, color=COLOR_DEFAULT, label="Default")
ax.errorbar(100 * summary["tuned_mean"], y - 0.12, xerr=100 * summary["tuned_sd"],
            fmt="o", markersize=8, color=COLOR_TUNED, label="Tuned (nested CV)")
ax.set_yticks(y)
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlabel("Balanced accuracy (%) on the test sets - mean ± SD over splits")
ax.set_title("Default vs tuned hyperparameters (preprocessed data)", loc="left")
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_tuned_vs_default.png", dpi=200)
plt.close(fig)

# Figure 3 - tuned models compared on every split (one dot per split; line = mean)
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, model_name in enumerate(names):
    scores = 100 * results[(results["model"] == model_name) &
                           (results["setting"] == "tuned")]["balanced_accuracy"].values
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(scores))
    ax.scatter(scores, i + jitter, s=15, alpha=0.5, color=COLOR_TUNED)
    ax.plot([scores.mean()] * 2, [i - 0.3, i + 0.3], color="black", linewidth=2)
ax.set_yticks(y)
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlabel("Balanced accuracy (%) of the tuned model on each test split")
ax.set_title("Tuned models on the same test splits (black line = mean)", loc="left")
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_model_comparison.png", dpi=200)
plt.close(fig)

# Figure 4 - recall per fault type of the tuned models
recall_table = 100 * summary[[f"tuned recall {name}" for name in CLASSES.values()]].values
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.imshow(recall_table, cmap="Blues", vmin=50, vmax=100, aspect="auto")
for i in range(recall_table.shape[0]):
    for j in range(recall_table.shape[1]):
        ax.text(j, i, f"{recall_table[i, j]:.1f}", ha="center", va="center", fontsize=9,
                color="white" if recall_table[i, j] > 90 else "black")
ax.set_xticks(range(len(CLASSES)))
ax.set_xticklabels(CLASSES.values())
ax.set_yticks(y)
ax.set_yticklabels(names)
ax.set_title("Recall per fault type, tuned models (%, mean over splits)", loc="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_per_class_recall.png", dpi=200)
plt.close(fig)

# Figure 5 - feature importance in three ways (features sorted by RF permutation)
order = pivot.index.tolist()[::-1]          # most important at the top
panels = [("Random Forest", "impurity", "RF - impurity importance", 1),
          ("Random Forest", "permutation", "RF - permutation importance (%)", 100),
          ("Logistic Regression", "permutation", "LR - permutation importance (%)", 100)]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
for ax, (model_name, method, title, scale) in zip(axes, panels):
    values = (mean_importance[(mean_importance["model"] == model_name) &
                              (mean_importance["method"] == method)]
              .set_index("feature").loc[order])
    ax.barh(order, scale * values["mean"], xerr=scale * values["std"],
            color=COLOR_TUNED, error_kw={"elinewidth": 0.8})
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Feature importance of the tuned models (mean ± SD over splits)",
             x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_feature_importance.png", dpi=200)
plt.close(fig)

print(f"\nAll results saved in: {RESULTS_FOLDER}")