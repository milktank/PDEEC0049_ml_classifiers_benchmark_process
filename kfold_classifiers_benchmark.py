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
from datetime import *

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
OUTPUT_PATH_ORIGINAL = Path(__file__).with_name("kfold_results_original.txt").with_name(f"kfold_results_original{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_ZEROOUT = Path(__file__).with_name("kfold_results_zeroout.txt").with_name(f"kfold_results_zeroout{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")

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

def prepare_dataset(dataset, stratified=True, k=5):
    """
    Prepara o dataset para o benchmark, persistindo
    a segmentação produzida pelo K-Fold.

    Retorna:
        (X_prepared, y)
    """
    X, y = _get_xy(dataset)

    X_prepared = pd.DataFrame(X).copy().reset_index(drop=True)

    # Utiliza a mesma segmentação do benchmark anterior.
    splits = kfold(dataset, stratified=stratified, k=k)

    # Identificador único de cada observação.
    X_prepared["source_id"] = np.arange(len(y))

    # Inicialização do identificador do fold.
    X_prepared["fold_id"] = -1

    # Persiste a segmentação produzida pela biblioteca.
    for fold_id, (_, val_idx) in enumerate(splits, start=1):

        X_prepared.loc[val_idx, "fold_id"] = fold_id

    return X_prepared, y.copy()



def zeroout_expansion(dataset, replication_factor=2,
                      random_state=RANDOM_STATE):
    """
    Expande o dataset utilizando Zero-out Noise.

    Cada réplica:
        - Preserva a classe original;
        - Preserva source_id e fold_id;
        - Recebe um replica_id;
        - Tem uma feature substituída por zero.

    Retorna:
        (X_expanded, y_expanded)
    """
    X, y = _get_xy(dataset)

    X = X.copy().reset_index(drop=True)

    if not {"source_id", "fold_id"}.issubset(X.columns):
        raise ValueError("Execute prepare_dataset() primeiro.")

    if "replica_id" in X.columns:
        raise ValueError("O dataset já passou pela expansão.")

    if (
        isinstance(replication_factor, bool)
        or not isinstance(replication_factor, (int, np.integer))
        or replication_factor < 0
    ):
        raise ValueError("replication_factor deve ser inteiro >= 0.")

    rng = np.random.default_rng(random_state)

    # Identifica exclusivamente as features do modelo.
    feature_columns = [
        col for col in X.columns
        if col not in ["source_id", "fold_id"]
    ]

    # Identifica as observações originais.
    X["replica_id"] = 0

    X_expanded = [X]
    y_expanded = [y.copy()]

    # Seleciona features distintas e originalmente
    # diferentes de zero para cada observação.
    selected_features = []

    for _, row in X.iterrows():

        eligible = [
            col for col in feature_columns
            if pd.notna(row[col]) and row[col] != 0
        ]

        if len(eligible) < replication_factor:
            raise ValueError(
                f"Features elegíveis insuficientes para "
                f"source_id={row['source_id']}."
            )

        selected_features.append(
            rng.choice(
                eligible,
                size=replication_factor,
                replace=False
            )
        )

    # Geração das réplicas.
    for replica_id in range(1, replication_factor + 1):

        X_replica = X.copy()

        X_replica["replica_id"] = replica_id

        for idx, features in enumerate(selected_features):

            feature = features[replica_id - 1]

            X_replica.at[idx, feature] = 0

        X_expanded.append(X_replica)
        y_expanded.append(y.copy())

    return (
        pd.concat(X_expanded, ignore_index=True),
        np.concatenate(y_expanded)
    )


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


def compare_classifiers(dataset, stratified=True, test_size=0.20, k=5, original=True):
    """Retorna texto de resultados de K-Fold, sem imprimir.

    As métricas K-Fold são a média e o desvio-padrão amostral dos folds.
    O classification_report e a confusion_matrix de K-Fold reúnem
    previsões out-of-fold (uma previsão para cada observação).
    Com original=False, espera dados expandidos e avalia apenas os originais.
    """
    
    X, y = _get_xy(dataset)
    labels = np.unique(y)

    splits = []

    for fold_id in range(1, k + 1):

        # Treino: observações originais e réplicas.
        train_idx = np.flatnonzero(
            X["fold_id"] != fold_id
        )

        if original:
            val_idx = np.flatnonzero(
                (X["fold_id"] == fold_id)
            )
        else:
            # Validação: exclusivamente observações originais.
            val_idx = np.flatnonzero(
                (X["fold_id"] == fold_id) &
                (X["replica_id"] == 0) #quando assumir posição de validação, desconsiderará as réplicas
            )

        # Verificação de data leakage entre originais e réplicas.
        assert set(X.iloc[train_idx]["source_id"]).isdisjoint(
            X.iloc[val_idx]["source_id"]
        )

        splits.append((train_idx, val_idx))

    partitions = {
        "K-Fold": splits,
    }
    validation_samples = sum(len(val_idx) for _, val_idx in splits)

    # Remove os metadados antes do treinamento.
    if original:
        X = X.drop(columns=[
            "source_id",
            "fold_id"
        ])
    else :
        X = X.drop(columns=[
            "source_id",
            "fold_id",
            "replica_id"
        ])

    lines = [
        "PHOTOVOLTAIC FAULT DETECTION - MODEL ASSESSMENT",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "=" * 52,
        f"Input samples (including replicas): {len(y)}",
        f"Out-of-fold validation samples: {validation_samples}",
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

    df = pd.read_csv(DATASET_PATH)

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Preparação e persistência da segmentação.
    dataset = prepare_dataset(
        (X, y),
        stratified=True,
        k=5
    )

    # Execução do benchmark.
    report = compare_classifiers(
        dataset,
        stratified=True,
        k=5,
        original=True
    )
    OUTPUT_PATH_ORIGINAL.write_text(report, encoding="utf-8")

    # Expansão com Zero-out Noise.
    dataset = zeroout_expansion(
        dataset,
        replication_factor=2 #duas copias zeroout para cada amostra original
    )

    # Execução do benchmark com zero-out noise.
    report_zeroout = compare_classifiers(
        dataset,
        stratified=True,
        k=5,
        original=False
    )

    print(report_zeroout, end="")

    OUTPUT_PATH_ZEROOUT.write_text(report_zeroout, encoding="utf-8")

if __name__ == "__main__":
    main()
