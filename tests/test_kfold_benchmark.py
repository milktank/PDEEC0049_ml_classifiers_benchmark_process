"""Testes do ciclo comum e das técnicas. Executar: pytest -q tests"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kfold_classifiers_benchmark as kb  # noqa: E402

X, Y = kb.load_dataset()
DATASET = kb.prepare_dataset((X, Y))
SPLITS = kb.repeated_kfold(DATASET, n_repeats=1)


def _first_split():
    return next(iter(kb._iterate_splits(DATASET, SPLITS)))[1:]


def test_cleaning_reproduces_the_preprocessed_file():
    clean = kb.clean_dataset(kb.load_original_dataset())
    assert kb._row_keys(clean[kb.FEATURES], clean[kb.TARGET]) == kb._row_keys(X, Y)


def test_original_dataset_never_contains_test_samples():
    X_train, X_test, y_train, y_test = _first_split()
    X_new, y_new = kb.original_dataset_expansion(X_train, y_train)
    keys = kb._row_keys(X_new, y_new)
    assert set(kb._row_keys(X_train, y_train)) <= set(keys)
    assert not set(kb._row_keys(X_test, y_test)) & set(keys)
    assert len(X_train) < len(X_new) <= len(X_train) + 44


@pytest.mark.parametrize("expansion", [
    kb.gaussian_noise_expansion, kb.smote_expansion,
    kb.random_oversampling_expansion,
])
def test_balancing_expansions_equalize_classes(expansion):
    X_train, _, y_train, _ = _first_split()
    _, y_new = expansion(X_train, y_train, random_state=1)
    assert len(set(np.unique(y_new, return_counts=True)[1])) == 1


def test_label_noise_changes_only_labels():
    X_train, _, y_train, _ = _first_split()
    X_new, y_new = kb.label_noise_expansion(X_train, y_train, rate=0.2)
    assert np.array_equal(X_new, X_train)
    assert 0.12 < np.mean(y_new != y_train) < 0.28


def test_perturbations():
    X_train, X_test, _, _ = _first_split()
    a, b = kb.missing_data(X_train, X_test, rate=0.2)
    assert 0.17 < a.isna().to_numpy().mean() < 0.23
    assert b.isna().to_numpy().any() and not X_test.isna().to_numpy().any()
    a, b = kb.sensor_failure(X_train, X_test, feature="Voc")
    assert a is X_train
    assert np.allclose(b["Voc"], X_train["Voc"].mean())
    assert b.drop(columns="Voc").equals(X_test.drop(columns="Voc"))


def test_holm_and_corrected_ttest():
    assert np.allclose(kb.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert kb.corrected_resampled_ttest(np.zeros(50), 525, 131) == 1.0
    noise = np.random.default_rng(0).normal(0.1, 0.01, 50)
    assert kb.corrected_resampled_ttest(noise, 525, 131) < 0.001


def test_run_experiment_compares_with_first_scenario():
    experiment = {
        "title": "test",
        "scenarios": {
            "Reference": {"model_names": ("Gaussian Naive Bayes",)},
            "No Voc": {
                "model_names": ("Gaussian Naive Bayes",),
                "perturbation": partial(kb.sensor_failure, feature="Voc"),
            },
        },
    }
    text, _, results = kb.run_experiment(experiment, DATASET, SPLITS, n_repeats=1)
    assert len(results) == 10 and "No Voc" in text
    summary = kb.compare_scenarios(results, "Reference")
    assert pd.isna(summary.loc[0, "Balanced Accuracy pH"])
    assert 0 <= summary.loc[1, "Balanced Accuracy pH"] <= 1


def test_every_experiment_starts_with_a_reference():
    names = {"dataset", "tuning", "augmentation_default", "augmentation_tuned",
             "missing_data", "sensor_failure", "data_quality"}
    assert set(kb.experiments(DATASET)) == names
