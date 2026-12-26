# =============================================================================
# STAGE 3 - Data-centric experiments
# =============================================================================
# The MODELS stay fixed (tuned Random Forest and tuned Logistic Regression from
# stage 2) and only the DATA changes. Same 50 splits as stages 1 and 2.
#
#   Experiment 1 - Class imbalance: class weights, random oversampling, SMOTE,
#                  noise augmentation (help the rare Shading/Soiling class?)
#   Experiment 2 - Missing data: cells removed at random, then filled with
#                  zero, mean, KNN or MICE imputation (and RF's own NaN handling)
#   Experiment 3 - Sensor failure: one feature (or a correlated pair) lost,
#                  either only at test time or removed and the model retrained
#   Experiment 4 - Physics-informed features: power and voltage/current ratios
#   Experiment 5 - Data quality: wrong labels added to the training data, and
#                  three automatic ways of finding bad samples (label
#                  disagreement, outlier detection, a physics check)
#
# Golden rule: every change is made using the TRAINING data only. Synthetic or
# modified samples never enter the test set (except where the experiment is
# exactly about damaged test data: missing cells and failed sensors).
#
# Run stages 1 and 2 first. Then:  python stage3_data_centric.py
# Needs: numpy, pandas, scipy, scikit-learn, matplotlib
# =============================================================================

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (needed for IterativeImputer)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# 0. Settings
# -----------------------------------------------------------------------------
FOLDER = Path(__file__).resolve().parent
ORIGINAL_FILE = FOLDER / "fault_data.csv"
PREPROCESSED_FILE = FOLDER / "fault_data_higienizado.csv"
SPLITS_FILE = FOLDER / "stage1_results" / "splits.csv"
STAGE2_SUMMARY = FOLDER / "stage2_results" / "summary.csv"
RESULTS_FOLDER = FOLDER / "stage3_results"
RESULTS_FOLDER.mkdir(exist_ok=True)

QUICK_TEST = False          # True = run only the first 3 splits, to check everything works
RANDOM_STATE = 42
MODEL_NAMES = ["Random Forest", "Logistic Regression"]

NOISE_LEVEL = 0.05                       # exp. 1: augmentation noise = 5% of each feature's SD
MISSING_RATES = [0.05, 0.10, 0.20, 0.30] # exp. 2: share of cells removed
LABEL_NOISE_RATES = [0.05, 0.10, 0.20]   # exp. 5: share of training labels made wrong

FEATURES = ["Irradiance", "Temperature", "Voc", "Isc", "Vmp", "Imp",
            "Fill factor", "N modules", "N string", "N parallel"]
MEASUREMENTS = ["Irradiance", "Temperature", "Voc", "Isc", "Vmp", "Imp", "Fill factor"]
TARGET = "Fault"
CLASSES = {1: "Open Circuit", 2: "Overheating", 3: "Short Circuit",
           4: "Aging", 5: "Shading/Soiling"}


# -----------------------------------------------------------------------------
# Three small helpers (used by every experiment, so written only once)
# -----------------------------------------------------------------------------
def new_model(model_name, class_weight=None):
    """A fresh, untrained copy of a tuned model (scaler + classifier)."""
    params = dict(TUNED_PARAMS[model_name])
    if model_name == "Random Forest":
        classifier = RandomForestClassifier(**params, class_weight=class_weight,
                                            random_state=RANDOM_STATE, n_jobs=-1)
    else:
        classifier = LogisticRegression(**params, class_weight=class_weight, max_iter=5000)
    return make_pipeline(StandardScaler(), classifier)


def scores(y_true, y_pred):
    """Metrics for one test set."""
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro")}
    recalls = recall_score(y_true, y_pred, labels=list(CLASSES), average=None, zero_division=0)
    for class_name, recall in zip(CLASSES.values(), recalls):
        out[f"recall {class_name}"] = recall
    return out


def corrected_p_value(differences, n_train, n_test):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for paired differences."""
    j = len(differences)
    variance = np.var(differences, ddof=1) if j > 1 else 0.0
    se = np.sqrt((1 / j + n_test / n_train) * variance)
    if se == 0:
        return 1.0 if np.mean(differences) == 0 else 0.0
    t = np.mean(differences) / se
    return 2 * stats.t.sf(abs(t), df=j - 1)


# -----------------------------------------------------------------------------
# 1. Load the data, the sample IDs, the splits and the tuned hyperparameters
# -----------------------------------------------------------------------------
original = pd.read_csv(ORIGINAL_FILE, sep=";", decimal=",")
data = pd.read_csv(PREPROCESSED_FILE)
original.columns = FEATURES + [TARGET]
data.columns = FEATURES + [TARGET]

original_keys = original.round(6).astype(str).agg("|".join, axis=1)
data_keys = data.round(6).astype(str).agg("|".join, axis=1)
key_to_id = {key: i for i, key in enumerate(original_keys.unique())}
original["sample_id"] = original_keys.map(key_to_id)
data["sample_id"] = data_keys.map(key_to_id)

splits = pd.read_csv(SPLITS_FILE)
split_numbers = sorted(splits["split"].unique())
if QUICK_TEST:
    split_numbers = split_numbers[:3]
n_splits = len(split_numbers)

# Most frequently chosen hyperparameters in stage 2 (column "final_params")
stage2 = pd.read_csv(STAGE2_SUMMARY).set_index("model")
TUNED_PARAMS = {name: ast.literal_eval(stage2.loc[name, "final_params"]) for name in MODEL_NAMES}

print(f"Preprocessed dataset: {len(data)} rows | splits: {n_splits}")
for name in MODEL_NAMES:
    print(f"  {name}: {TUNED_PARAMS[name]}")


# -----------------------------------------------------------------------------
# 2. Physics-informed features (experiment 4)
# -----------------------------------------------------------------------------
# Calculated row by row from each sample's own values (nothing is learned from
# other samples), so they can be added to the whole dataset without leakage.
# The ratios cancel out the system size: Vmp and Voc both grow with the modules
# in series, Imp and Isc both grow with the strings in parallel.
data["Pmp"] = data["Vmp"] * data["Imp"]                                    # maximum power (W)
data["Vmp/Voc"] = data["Vmp"] / data["Voc"]
data["Imp/Isc"] = data["Imp"] / data["Isc"]
data["Power per module"] = data["Pmp"] / (data["Irradiance"] * data["N modules"])  # performance ratio proxy

PHYSICS = ["Pmp", "Vmp/Voc", "Imp/Isc", "Power per module"]
FEATURE_SETS = {
    "Raw + physics features": FEATURES + PHYSICS,
    "Configuration-free features": ["Irradiance", "Temperature", "Fill factor",
                                    "Vmp/Voc", "Imp/Isc", "Power per module"],
}

# Feature groups for experiment 3 (single features + strongly correlated pairs)
FEATURE_GROUPS = [[f] for f in FEATURES] + [["Isc", "Imp"], ["Voc", "Vmp"],
                                             ["N modules", "N string"]]


# -----------------------------------------------------------------------------
# 3. Run all experiments on every split
# -----------------------------------------------------------------------------
results = []

def save(split_number, model_name, experiment, variant, level, y_true, y_pred):
    results.append({"split": split_number, "model": model_name, "experiment": experiment,
                    "variant": variant, "level": level, **scores(y_true, y_pred)})

for n, split_number in enumerate(split_numbers, start=1):
    test_ids = splits.loc[splits["split"] == split_number, "sample_id"]
    is_test = data["sample_id"].isin(test_ids)
    train, test = data[~is_test], data[is_test]
    X_train, y_train = train[FEATURES].values, train[TARGET].values
    X_test, y_test = test[FEATURES].values, test[TARGET].values
    rng = np.random.default_rng(RANDOM_STATE + split_number)   # all random choices of this split

    for model_name in MODEL_NAMES:

        # --- Baseline: clean data, raw features --------------------------------
        baseline = new_model(model_name).fit(X_train, y_train)
        save(split_number, model_name, "Baseline", "Clean data", 0, y_test, baseline.predict(X_test))

        # --- Experiment 1: class imbalance -------------------------------------
        # a) Class weights: no new data, errors on rare classes cost more
        model = new_model(model_name, class_weight="balanced").fit(X_train, y_train)
        save(split_number, model_name, "1 Class imbalance", "Class weights", 0,
             y_test, model.predict(X_test))

        # b-d) Add samples to every class until it is as big as the largest class
        largest = np.bincount(y_train).max()
        scaler = StandardScaler().fit(X_train)          # for SMOTE's neighbour search
        noise_sd = NOISE_LEVEL * X_train.std(axis=0)
        noise_sd[[FEATURES.index(f) for f in FEATURES if f not in MEASUREMENTS]] = 0  # no noise on N modules etc.

        for method in ["Random oversampling", "SMOTE", "Noise augmentation"]:
            X_new, y_new = [X_train], [y_train]
            for c in CLASSES:
                X_c = X_train[y_train == c]
                need = largest - len(X_c)
                if need <= 0:
                    continue
                pick = rng.integers(0, len(X_c), size=need)        # random samples of class c
                if method == "Random oversampling":
                    extra = X_c[pick]                               # exact copies
                elif method == "Noise augmentation":
                    extra = X_c[pick] + rng.normal(0, 1, (need, len(FEATURES))) * noise_sd
                else:
                    # SMOTE: a random point on the line between a sample and one of
                    # its 5 nearest neighbours of the same class
                    k = min(5, len(X_c) - 1)
                    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(scaler.transform(X_c))
                    _, idx = neighbours.kneighbors(scaler.transform(X_c))
                    partner = idx[pick, rng.integers(1, k + 1, size=need)]
                    gap = rng.random((need, 1))
                    extra = X_c[pick] + gap * (X_c[partner] - X_c[pick])
                X_new.append(extra)
                y_new.append(np.full(need, c))
            model = new_model(model_name).fit(np.vstack(X_new), np.concatenate(y_new))
            save(split_number, model_name, "1 Class imbalance", method, 0,
                 y_test, model.predict(X_test))

        # --- Experiment 2: missing data ----------------------------------------
        # Cells are removed at random in BOTH training and test data; the
        # imputer learns only from the (incomplete) training data.
        for rate in MISSING_RATES:
            X_train_missing = np.where(rng.random(X_train.shape) < rate, np.nan, X_train)
            X_test_missing = np.where(rng.random(X_test.shape) < rate, np.nan, X_test)
            classifier = new_model(model_name).steps[-1][1]   # the tuned classifier alone

            imputers = {
                # zero in the ORIGINAL units (naive approach), then scaling
                "Zero": make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                                      StandardScaler(), classifier),
                "Mean": make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), classifier),
                # KNN and MICE work on scaled features (the scaler ignores missing cells)
                "KNN imputation": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=5),
                                                classifier),
                "MICE": make_pipeline(StandardScaler(),
                                      IterativeImputer(random_state=RANDOM_STATE), classifier),
            }
            if model_name == "Random Forest":
                imputers["RF native (no imputation)"] = make_pipeline(StandardScaler(), classifier)

            for imputer_name, pipeline in imputers.items():
                pipeline.fit(X_train_missing, y_train)
                save(split_number, model_name, "2 Missing data", imputer_name, rate,
                     y_test, pipeline.predict(X_test_missing))

        # --- Experiment 3: sensor failure (feature ablation) ------------------
        training_means = X_train.mean(axis=0)
        for group in FEATURE_GROUPS:
            columns = [FEATURES.index(f) for f in group]
            group_name = " + ".join(group)

            # a) Sensor fails in operation: the trained baseline model receives
            #    the training average instead of the real value
            X_test_failed = X_test.copy()
            X_test_failed[:, columns] = training_means[columns]
            save(split_number, model_name, "3 Sensor failure", "Lost at test time", group_name,
                 y_test, baseline.predict(X_test_failed))

            # b) Sensor never existed: the model is retrained without it
            keep = [i for i in range(len(FEATURES)) if i not in columns]
            model = new_model(model_name).fit(X_train[:, keep], y_train)
            save(split_number, model_name, "3 Sensor failure", "Removed and retrained", group_name,
                 y_test, model.predict(X_test[:, keep]))

        # --- Experiment 4: physics-informed features ---------------------------
        for set_name, columns in FEATURE_SETS.items():
            model = new_model(model_name).fit(train[columns].values, y_train)
            save(split_number, model_name, "4 Physics features", set_name, 0,
                 y_test, model.predict(test[columns].values))

        # --- Experiment 5a: wrong labels in the training data -----------------
        for rate in LABEL_NOISE_RATES:
            y_noisy = y_train.copy()
            flip = rng.random(len(y_noisy)) < rate
            for i in np.where(flip)[0]:
                y_noisy[i] = rng.choice([c for c in CLASSES if c != y_noisy[i]])
            model = new_model(model_name).fit(X_train, y_noisy)
            save(split_number, model_name, "5 Label noise", "Wrong training labels", rate,
                 y_test, model.predict(X_test))

    print(f"  split {n}/{n_splits} done")

results = pd.DataFrame(results)
results.to_csv(RESULTS_FOLDER / "per_split_results.csv", index=False)


# -----------------------------------------------------------------------------
# 4. Experiment 5b: can bad samples be found automatically?
# -----------------------------------------------------------------------------
# Three detectors, applied to the ORIGINAL dataset. We know 16 rows there are
# invalid (removed by preprocessing), so we can check which detector finds them.
X_all, y_all = original[FEATURES].values, original[TARGET].values
removed = ~original["sample_id"].isin(data["sample_id"])        # the 16 invalid rows

# a) Label disagreement: every sample is predicted by a Random Forest that did
#    not see it (5-fold CV, duplicates kept in the same fold). A sample is
#    flagged when the prediction contradicts its label (possible label error).
out_of_fold = np.zeros(len(original), dtype=int)
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for train_index, test_index in folds.split(X_all, y_all, groups=original["sample_id"]):
    model = new_model("Random Forest").fit(X_all[train_index], y_all[train_index])
    out_of_fold[test_index] = model.predict(X_all[test_index])
flag_label = out_of_fold != y_all

# b) Outliers: Isolation Forest inside each class flags its 5% most unusual samples
flag_outlier = np.zeros(len(original), dtype=bool)
for c in CLASSES:
    rows = (y_all == c)
    X_c = StandardScaler().fit_transform(X_all[rows])
    detector = IsolationForest(contamination=0.05, random_state=RANDOM_STATE).fit(X_c)
    flag_outlier[rows] = detector.predict(X_c) == -1

# c) Physics check: in a temperature sweep (same fault, same system, same
#    irradiance, several temperatures), Voc must DECREASE as temperature rises,
#    by roughly 0.3-0.5% per degree for silicon modules. A sweep where Voc falls
#    by less than 0.1% per degree (or rises) is physically implausible.
flag_physics = np.zeros(len(original), dtype=bool)
sweep_columns = [TARGET, "N modules", "N string", "N parallel", "Irradiance"]
for _, sweep in original.groupby(sweep_columns):
    if sweep["Temperature"].nunique() >= 3:
        slope = np.polyfit(sweep["Temperature"], sweep["Voc"], 1)[0]    # volts per degree
        relative_slope = 100 * slope / sweep["Voc"].mean()               # % per degree
        if relative_slope > -0.1:
            flag_physics[sweep.index] = True

detectors = {"Label disagreement (out-of-fold)": flag_label,
             "Outliers (Isolation Forest per class)": flag_outlier,
             "Physics check (Voc vs temperature)": flag_physics}

flagged = original[FEATURES + [TARGET]].copy()
flagged.insert(0, "csv line", flagged.index + 2)                  # line in fault_data.csv
flagged["out-of-fold prediction"] = out_of_fold
for name, flags in detectors.items():
    flagged[name] = flags
flagged["removed by preprocessing"] = removed.values
flagged = flagged[flag_label | flag_outlier | flag_physics]
flagged.to_csv(RESULTS_FOLDER / "suspicious_samples.csv", index=False)


# -----------------------------------------------------------------------------
# 5. Summary: every variant compared with the baseline (paired, corrected t-test)
# -----------------------------------------------------------------------------
n_test = splits.groupby("split").size().mean()
n_train = len(data) - n_test

baseline_scores = results[results["experiment"] == "Baseline"]
summary = []
for (experiment, variant, level, model_name), group in results.groupby(
        ["experiment", "variant", "level", "model"], sort=False):
    base = baseline_scores[baseline_scores["model"] == model_name].set_index("split")
    group = group.set_index("split").loc[base.index]
    difference = group["balanced_accuracy"] - base["balanced_accuracy"]
    summary.append({
        "experiment": experiment, "variant": variant, "level": level, "model": model_name,
        "balanced_accuracy": group["balanced_accuracy"].mean(),
        "balanced_accuracy_sd": group["balanced_accuracy"].std(),
        "difference_vs_baseline": difference.mean(),
        "p_value": corrected_p_value(difference.values, n_train, n_test)
                   if experiment != "Baseline" else np.nan,
        "shading_recall": group["recall Shading/Soiling"].mean(),
        "shading_recall_difference": (group["recall Shading/Soiling"]
                                      - base["recall Shading/Soiling"]).mean(),
    })
summary = pd.DataFrame(summary)
summary.to_csv(RESULTS_FOLDER / "summary.csv", index=False)


# -----------------------------------------------------------------------------
# 6. Readable report (printed and saved as report.txt)
# -----------------------------------------------------------------------------
def table(rows, label_column, label_width=34):
    out = [f"  {'':<{label_width}}" + "".join(f"{m:>30}" for m in MODEL_NAMES),
           f"  {'':<{label_width}}" + "".join(f"{'bal.acc  (diff, p)  shading':>30}" for _ in MODEL_NAMES)]
    for label in rows[label_column].unique():
        line = f"  {str(label):<{label_width}}"
        for model_name in MODEL_NAMES:
            r = rows[(rows[label_column] == label) & (rows["model"] == model_name)]
            if r.empty:
                line += f"{'-':>30}"
                continue
            r = r.iloc[0]
            p = "" if np.isnan(r["p_value"]) else f"{r['p_value']:.3f}"
            line += (f"{100 * r['balanced_accuracy']:>9.1f} ({100 * r['difference_vs_baseline']:+5.1f}, "
                     f"{p:>5}) {100 * r['shading_recall']:5.1f}")
        out.append(line)
    return out

lines = ["STAGE 3 - DATA-CENTRIC EXPERIMENTS", "=" * 96,
         f"{n_splits} splits (same as stages 1 and 2). Models fixed with the stage 2 hyperparameters.",
         "Each cell: balanced accuracy %, (difference to baseline in points, corrected p-value),",
         "Shading/Soiling recall %. p < 0.05 = significant difference from the baseline.", ""]

base_rows = summary[summary["experiment"] == "Baseline"]
lines += ["BASELINE (clean data, raw features)"] + table(base_rows, "variant") + [""]

lines += ["EXPERIMENT 1 - CLASS IMBALANCE"]
lines += table(summary[summary["experiment"] == "1 Class imbalance"], "variant") + [""]

lines += ["EXPERIMENT 2 - MISSING DATA (cells removed in training and test data)"]
missing = summary[summary["experiment"] == "2 Missing data"].copy()
missing["label"] = missing["variant"] + " @ " + (100 * missing["level"].astype(float)).round().astype(int).astype(str) + "%"
lines += table(missing, "label") + [""]

lines += ["EXPERIMENT 3 - SENSOR FAILURE"]
for version in ["Lost at test time", "Removed and retrained"]:
    lines += [f" {version}"]
    rows = summary[(summary["experiment"] == "3 Sensor failure") & (summary["variant"] == version)]
    lines += table(rows, "level")
lines += [""]

lines += ["EXPERIMENT 4 - PHYSICS-INFORMED FEATURES"]
lines += table(summary[summary["experiment"] == "4 Physics features"], "variant") + [""]

lines += ["EXPERIMENT 5a - WRONG LABELS IN THE TRAINING DATA"]
noise = summary[summary["experiment"] == "5 Label noise"].copy()
noise["label"] = (100 * noise["level"].astype(float)).round().astype(int).astype(str) + "% wrong labels"
lines += table(noise, "label") + [""]

lines += ["EXPERIMENT 5b - FINDING BAD SAMPLES AUTOMATICALLY (original dataset)",
          f"  The original dataset has {removed.sum()} rows known to be invalid "
          "(removed by preprocessing)",
          f"  {'Detector':<40}{'flagged':>9}{'invalid rows found':>20}"]
for name, flags in detectors.items():
    lines.append(f"  {name:<40}{flags.sum():>9}{(flags & removed.values).sum():>14} of {removed.sum()}")
lines += ["  Full list in suspicious_samples.csv", ""]

report = "\n".join(lines)
print("\n" + report)
(RESULTS_FOLDER / "report.txt").write_text(report + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# 7. Figures
# -----------------------------------------------------------------------------
COLORS = {"Random Forest": "#257de0", "Logistic Regression": "#f47230"}
base_bal = {m: base_rows[base_rows["model"] == m]["balanced_accuracy"].iloc[0] for m in MODEL_NAMES}
base_shade = {m: base_rows[base_rows["model"] == m]["shading_recall"].iloc[0] for m in MODEL_NAMES}

# Figure 1 - class imbalance: balanced accuracy and Shading/Soiling recall
rows = pd.concat([base_rows.assign(variant="Baseline"),
                  summary[summary["experiment"] == "1 Class imbalance"]])
methods = rows["variant"].unique().tolist()
x = np.arange(len(methods))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, column, title in [(axes[0], "balanced_accuracy", "Balanced accuracy (%)"),
                          (axes[1], "shading_recall", "Shading/Soiling recall (%)")]:
    for i, model_name in enumerate(MODEL_NAMES):
        values = [100 * rows[(rows["variant"] == m) & (rows["model"] == model_name)][column].iloc[0]
                  for m in methods]
        ax.bar(x + (i - 0.5) * 0.38, values, width=0.38, color=COLORS[model_name], label=model_name)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" ", "\n", 1) for m in methods], fontsize=9)
    ax.set_title(title, loc="left")
    ax.set_ylim(40, 102)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.suptitle("Experiment 1 - class imbalance (mean over splits)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_exp1_class_imbalance.png", dpi=200)
plt.close(fig)

# Figure 2 - missing data: balanced accuracy vs share of missing cells
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, model_name in zip(axes, MODEL_NAMES):
    rows = summary[(summary["experiment"] == "2 Missing data") & (summary["model"] == model_name)]
    for imputer_name in rows["variant"].unique():
        r = rows[rows["variant"] == imputer_name].sort_values("level")
        ax.plot([0] + list(100 * r["level"].astype(float)),
                [100 * base_bal[model_name]] + list(100 * r["balanced_accuracy"]),
                marker="o", label=imputer_name)
    ax.set_title(model_name, loc="left")
    ax.set_xlabel("Cells removed (%)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Balanced accuracy (%)")
handles, labels = axes[0].get_legend_handles_labels()   # the RF panel has every method
axes[1].legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.suptitle("Experiment 2 - missing data, filled by each method (mean over splits)",
             x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_exp2_missing_data.png", dpi=200)
plt.close(fig)

# Figure 3 - sensor failure: drop in balanced accuracy per feature (group)
group_names = [" + ".join(g) for g in FEATURE_GROUPS]
y = np.arange(len(group_names))
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, model_name in zip(axes, MODEL_NAMES):
    for i, (version, color) in enumerate([("Lost at test time", "#c0392b"),
                                          ("Removed and retrained", "#7f8c8d")]):
        rows = summary[(summary["experiment"] == "3 Sensor failure") &
                       (summary["variant"] == version) & (summary["model"] == model_name)]
        values = [100 * rows[rows["level"] == g]["difference_vs_baseline"].iloc[0] for g in group_names]
        ax.barh(y + (i - 0.5) * 0.38, values, height=0.38, color=color, label=version)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(group_names)
    ax.set_title(model_name, loc="left")
    ax.set_xlabel("Change in balanced accuracy vs baseline (points)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].invert_yaxis()            # first feature at the top (the panels share this axis)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.suptitle("Experiment 3 - sensor failure (mean over splits)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_exp3_sensor_failure.png", dpi=200)
plt.close(fig)

# Figure 4 - physics-informed features
rows = pd.concat([base_rows.assign(variant="Raw (baseline)"),
                  summary[summary["experiment"] == "4 Physics features"]])
sets = rows["variant"].unique().tolist()
x = np.arange(len(sets))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, column, title in [(axes[0], "balanced_accuracy", "Balanced accuracy (%)"),
                          (axes[1], "shading_recall", "Shading/Soiling recall (%)")]:
    for i, model_name in enumerate(MODEL_NAMES):
        values = [100 * rows[(rows["variant"] == s) & (rows["model"] == model_name)][column].iloc[0]
                  for s in sets]
        ax.bar(x + (i - 0.5) * 0.38, values, width=0.38, color=COLORS[model_name], label=model_name)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" features", "\nfeatures") for s in sets], fontsize=9)
    ax.set_title(title, loc="left")
    ax.set_ylim(40, 102)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.suptitle("Experiment 4 - physics-informed features (mean over splits)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_exp4_physics_features.png", dpi=200)
plt.close(fig)

# Figure 5 - wrong labels in the training data
fig, ax = plt.subplots(figsize=(8, 4.6))
for model_name in MODEL_NAMES:
    r = summary[(summary["experiment"] == "5 Label noise") &
                (summary["model"] == model_name)].sort_values("level")
    ax.plot([0] + list(100 * r["level"].astype(float)),
            [100 * base_bal[model_name]] + list(100 * r["balanced_accuracy"]),
            marker="o", color=COLORS[model_name], label=model_name)
ax.set_xticks([0] + [100 * r for r in LABEL_NOISE_RATES])
ax.set_xlabel("Training labels made wrong (%)")
ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("Experiment 5 - wrong labels in the training data", loc="left")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(RESULTS_FOLDER / "fig_exp5_label_noise.png", dpi=200)
plt.close(fig)

print(f"\nAll results saved in: {RESULTS_FOLDER}")
