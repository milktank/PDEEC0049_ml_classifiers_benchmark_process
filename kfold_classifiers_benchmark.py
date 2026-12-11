"""Benchmark de métodos de classificação de falhas fotovoltaicas: K-Fold.

Mantém os classificadores e métricas do Preliminary.py original.
Usa o dataset higienizado (656 amostras), que já não contém duplicações.

Execução:
    python kfold_classifiers_benchmark.py

Funções públicas:
    kfold(dataset, stratified=True, k=5)
    compare_classifiers(dataset, stratified=True, test_size=0.20, k=5)

O argumento dataset é a tupla (X, y), em que X pode ser um DataFrame
pandas ou uma matriz NumPy, e y é uma Series ou vetor de classes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

RANDOM_STATE = 42
DATASET_PATH = Path(__file__).with_name("fault_data_higienizado.csv")
OUTPUT_PATH = Path(__file__).with_name("kfold_results.txt")


def _get_xy(dataset):
    """Valida e extrai (X, y), sem modificar os dados fornecidos."""
    if not isinstance(dataset, (tuple, list)) or len(dataset) != 2:
        raise ValueError("dataset deve ser uma tupla (X, y).")
    X, y = dataset
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y deve ser um vetor unidimensional.")
    if len(X) != len(y):
        raise ValueError("X e y precisam ter a mesma quantidade de amostras.")
    if len(y) < 2:
        raise ValueError("O dataset precisa de pelo menos duas observações.")
    return X, y


def _rows(X, index):
    """Seleciona linhas por posição, em DataFrame ou ndarray."""
    if hasattr(X, "iloc"):
        return X.iloc[index]
    return np.asarray(X)[index]

def kfold(dataset, stratified=True, k=5):
    """Retorna uma lista com k pares (train_idx, validation_idx)."""
    X, y = _get_xy(dataset)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError("k deve ser um inteiro >= 2.")
    if k > len(y):
        raise ValueError("k não pode exceder a quantidade de observações.")

    if stratified:
        _, counts = np.unique(y, return_counts=True)
        if k > counts.min():
            raise ValueError(
                f"k={k} excede as {counts.min()} observações "
                "da classe minoritária."
            )
        splitter = StratifiedKFold(
            n_splits=k, shuffle=True, random_state=RANDOM_STATE
        )
        return list(splitter.split(X, y))

    splitter = KFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(X))


# ---------------------------------------------------------
# Configuração individual de cada classificador
# ---------------------------------------------------------

class LogisticRegressionModel:
    """Configura Logistic Regression, incluindo a normalização dos dados."""

    @staticmethod
    def build(max_iter=2000):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=max_iter),
        )


class RandomForestModel:
    """Configura o classificador Random Forest."""

    @staticmethod
    def build(random_state=RANDOM_STATE):
        return RandomForestClassifier(random_state=random_state)


class KNNModel:
    """Configura kNN, incluindo a normalização dos dados."""

    @staticmethod
    def build(n_neighbors=5):
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=n_neighbors),
        )


class GaussianNBModel:
    """Configura o classificador Gaussian Naive Bayes."""

    @staticmethod
    def build():
        return GaussianNB()


def _modelos():
    """Reúne os quatro classificadores para a avaliação comparativa."""
    return {
        "Logistic Regression": LogisticRegressionModel.build(),
        "Random Forest": RandomForestModel.build(),
        "KNN": KNNModel.build(),
        "Gaussian Naive Bayes": GaussianNBModel.build(),
    }


def _metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro F1-score": f1_score(y_true, y_pred, average="macro"),
        "Macro Recall": recall_score(y_true, y_pred, average="macro"),
    }


def compare_classifiers(dataset, stratified=True, test_size=0.20, k=5):
    """Retorna texto de resultados de K-Fold, sem imprimir.

    As métricas K-Fold são a média e o desvio-padrão amostral dos folds.
    O classification_report e a confusion_matrix de K-Fold reúnem
    previsões out-of-fold (uma previsão para cada observação).
    """
    X, y = _get_xy(dataset)
    labels = np.unique(y)

    partitions = {
        "K-Fold": kfold(dataset, stratified=stratified, k=k),
    }

    lines = [
        "PHOTOVOLTAIC FAULT DETECTION - MODEL ASSESSMENT",
        "=" * 52,
        f"Total samples: {len(y)}",
        f"Number of classes: {len(labels)}",
        f"Stratified: {stratified}",
        f"K-Fold k: {k}",
        f"Random state: {RANDOM_STATE}",
        f"Class labels (confusion matrix order): {labels.tolist()}",
    ]

    for procedure, splits in partitions.items():
        lines.extend(["", "#" * 52, f"VALIDATION METHOD: {procedure}", "#" * 52])

        for name, prototype in _modelos().items():
            values = {
                key: [] for key in (
                    "Accuracy", "Balanced Accuracy", "Macro F1-score", "Macro Recall"
                )
            }
            all_true, all_pred = [], []
            fold_sizes = []

            for train_idx, val_idx in splits:
                X_train, X_val = _rows(X, train_idx), _rows(X, val_idx)
                y_train, y_val = y[train_idx], y[val_idx]

                # O clone evita carregar parâmetros aprendidos de folds anteriores;
                # StandardScaler dentro do Pipeline só aprende no treino.
                model = clone(prototype)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                for key, value in _metrics(y_val, y_pred).items():
                    values[key].append(value)
                all_true.extend(y_val)
                all_pred.extend(y_pred)
                fold_sizes.append((len(train_idx), len(val_idx)))

            lines.extend(["", " " + "=" * 40, name, "=" * 40])
            lines.append(f"Folds: {len(splits)}")
            lines.append(
                "Training/validation samples per fold: "
                + ", ".join(f"{a}/{b}" for a, b in fold_sizes)
            )
            for key, series in values.items():
                lines.append(
                    f"{key} (mean ± std): "
                    f"{np.mean(series):.6f} ± {np.std(series, ddof=1):.6f}"
                )

            lines.append(
                "\nClassification Report (pooled out-of-fold predictions):"
            )

            lines.append(
                classification_report(
                    all_true, all_pred, labels=labels, zero_division=0
                ).rstrip()
            )
            lines.append("\nConfusion Matrix:")
            lines.append(
                np.array2string(
                    confusion_matrix(all_true, all_pred, labels=labels)
                )
            )

    return "\n".join(lines) + "\n"


def main():
    # O CSV já foi higienizado: não reaplicar filtros em cada fold.
    df = pd.read_csv(DATASET_PATH)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    report = compare_classifiers(
        (X, y), stratified=True, test_size=0.20, k=5
    )
    print(report, end="")
    OUTPUT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
