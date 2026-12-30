"""Benchmark de métodos de classificação de falhas fotovoltaicas: K-Fold.

Um único programa corre todas as experiências do artigo, pela mesma ordem e
com os mesmos 50 splits (5 folds x 10 repetições). Cada técnica é uma função
que entra no mesmo ciclo: transformar o treino, treinar, testar, comparar.

Execução:
    python kfold_classifiers_benchmark.py                 # todas as experiências
    python kfold_classifiers_benchmark.py --list          # nomes disponíveis
    python kfold_classifiers_benchmark.py --only augmentation_default
    python kfold_classifiers_benchmark.py --quick         # 1 repetição (5 splits)

Organização do ficheiro:
    1. Dados e splits         clean_dataset, prepare_dataset, repeated_kfold
    2. Técnicas de treino     *_expansion (só alteram o treino de cada split)
    3. Dados degradados       missing_data, sensor_failure (treino e/ou teste)
    4. Classificadores        *Model.build / .default / .search
    5. Avaliação              compare_classifiers (o ciclo comum)
    6. Estatística            corrected_resampled_ttest, holm, compare_scenarios
    7. Análises à parte       importância, quase duplicados, linhas implausíveis
    8. Experiências e main    experiments, run_experiment

O argumento dataset é a tupla (X, y), em que X é um DataFrame pandas e y é uma
Series ou vetor de classes.
"""

import argparse
import os
import warnings
from functools import partial
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
from datetime import *
from scipy import stats

from sklearn.base import clone
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

RANDOM_STATE = 42
N_FOLDS = 5
N_REPEATS = 10
N_INNER_FOLDS = 5
SIGNIFICANCE_LEVEL = 0.05
GAUSSIAN_NOISE_LEVEL = 0.05
CONTINUOUS_FEATURE_COUNT = 7
LABEL_NOISE_RATES = (0.05, 0.10, 0.20)
MISSING_RATES = (0.05, 0.10, 0.20, 0.30)
MIN_VOC_DROP_PER_DEGREE = 0.1  # % por grau; no silício o Voc desce 0,3-0,5 %

FEATURES = [
    "Irradiance", "Temperature", "Voc", "Isc", "Vmp", "Imp", "Fill factor",
    "N modules", "N string", "N parallel",
]
TARGET = "Fault"
CLASS_NAMES = {
    1: "Open Circuit", 2: "Overheating", 3: "Short Circuit",
    4: "Aging", 5: "Shading/Soiling",
}
METADATA = ("source_id", "fold_id", "replica_id")
SHADING = "Recall Shading/Soiling"
TUNED_PAIR = ("Random Forest", "Logistic Regression")

ExpansionFunction = Callable[..., Tuple[pd.DataFrame, np.ndarray]]
PerturbationFunction = Callable[..., Tuple[pd.DataFrame, pd.DataFrame]]

FOLDER = Path(__file__).resolve().parent
DATASET_PATH = FOLDER / "fault_data_higienizado.csv"
ORIGINAL_DATASET_PATH = FOLDER / "fault_data.csv"


# =========================================================
# 1. Dados e splits
# =========================================================

def load_dataset(path=DATASET_PATH):
    """Lê o dataset higienizado e devolve (X, y) com nomes curtos de features."""
    df = pd.read_csv(path)
    df.columns = FEATURES + [TARGET]
    return df[FEATURES], df[TARGET]


def load_original_dataset(path=ORIGINAL_DATASET_PATH):
    """Lê as 700 observações originais (separador ';' e vírgula decimal)."""
    df = pd.read_csv(path, sep=";", decimal=",")
    df.columns = FEATURES + [TARGET]
    return df


def implausible_voc_rows(df):
    """Assinala varrimentos de temperatura em que o Voc não desce.

    Com a mesma falha, sistema e irradiância, o Voc de um módulo de silício
    desce quando a temperatura sobe. Um varrimento em que desce menos de
    0,1 % por grau é fisicamente implausível.
    """
    flags = np.zeros(len(df), dtype=bool)
    df = df.reset_index(drop=True)
    sweep_columns = [TARGET, "N modules", "N string", "N parallel", "Irradiance"]
    for _, sweep in df.groupby(sweep_columns):
        if sweep["Temperature"].nunique() < 3:
            continue
        slope = np.polyfit(sweep["Temperature"], sweep["Voc"], 1)[0]
        if 100 * slope / sweep["Voc"].mean() > -MIN_VOC_DROP_PER_DEGREE:
            flags[sweep.index] = True
    return flags


def clean_dataset(original):
    """Remove os duplicados e as linhas com Voc implausível (700 -> 656)."""
    keep = ~original.round(6).duplicated().to_numpy()
    keep &= ~implausible_voc_rows(original)
    return original[keep].reset_index(drop=True)


def _row_keys(X, y):
    """Identifica cada observação pelos seus valores."""
    values = np.column_stack([np.asarray(X, dtype=float), np.asarray(y)])
    return [tuple(row) for row in values.round(6)]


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
    Prepara o dataset e atribui source_id e metadado fold_id legado.

    As repetições usadas pelo benchmark são guardadas separadamente por
    repeated_kfold() em metadados split_id/repeat_id/fold_id/source_id.
    """
    X, y = _get_xy(dataset)

    X_prepared = pd.DataFrame(X).copy().reset_index(drop=True)

    # Utiliza a mesma segmentação do benchmark anterior.
    splits = kfold(dataset, stratified=stratified, k=k)

    # Identificador único de cada observação.
    X_prepared["source_id"] = np.arange(len(y))

    # Mantido para compatibilidade com datasets expandidos anteriormente.
    X_prepared["fold_id"] = -1

    # Guarda a primeira partição no metadado legado.
    for fold_id, (_, val_idx) in enumerate(splits, start=1):

        X_prepared.loc[val_idx, "fold_id"] = fold_id

    return X_prepared, y.copy()



# =========================================================
# 2. Técnicas aplicadas só ao treino de cada split
# =========================================================

def zeroout_train_expansion(
    X_train,
    y_train,
    random_state=RANDOM_STATE,
    replication_factor=2,
):
    """Cria réplicas Zero-out exclusivamente a partir do treino de um fold."""
    X = pd.DataFrame(X_train).copy().reset_index(drop=True)
    y = np.asarray(y_train)

    if len(X) != len(y):
        raise ValueError("X_train e y_train precisam ter a mesma quantidade de amostras.")

    if (
        isinstance(replication_factor, bool)
        or not isinstance(replication_factor, (int, np.integer))
        or replication_factor < 0
    ):
        raise ValueError("replication_factor deve ser inteiro >= 0.")

    rng = np.random.default_rng(random_state)
    X_expanded = [X]
    y_expanded = [y.copy()]
    selected_features = []

    for _, row in X.iterrows():
        eligible = [
            col for col in X.columns
            if pd.notna(row[col]) and row[col] != 0
        ]
        if len(eligible) < replication_factor:
            raise ValueError(
                f"Features elegíveis insuficientes para a amostra "
                f"de treino na posição {len(selected_features)}."
            )
        selected_features.append(
            rng.choice(eligible, size=replication_factor, replace=False)
        )

    for replica_id in range(1, replication_factor + 1):
        X_replica = X.copy()
        for idx, features in enumerate(selected_features):
            X_replica.at[idx, features[replica_id - 1]] = 0
        X_expanded.append(X_replica)
        y_expanded.append(y.copy())

    return pd.concat(X_expanded, ignore_index=True), np.concatenate(y_expanded)


def gaussian_noise_expansion(X_train, y_train, random_state=RANDOM_STATE):
    """Balance classes with 5% Gaussian noise on the seven measured features."""
    X = pd.DataFrame(X_train).copy().reset_index(drop=True)
    y = np.asarray(y_train)

    if len(X) != len(y):
        raise ValueError("X_train e y_train precisam ter a mesma quantidade de amostras.")
    if X.shape[1] != 10:
        raise ValueError("Gaussian noise requer as 10 features na ordem do dataset RC.")

    X_values = X.to_numpy(dtype=float)
    largest = np.unique(y, return_counts=True)[1].max()
    noise_sd = GAUSSIAN_NOISE_LEVEL * X_values.std(axis=0)
    noise_sd[CONTINUOUS_FEATURE_COUNT:] = 0
    rng = np.random.default_rng(random_state)
    X_expanded, y_expanded = [X_values], [y.copy()]

    for label in np.unique(y):
        X_class = X_values[y == label]
        needed = largest - len(X_class)
        if needed <= 0:
            continue

        selected = rng.integers(0, len(X_class), size=needed)
        noise = rng.normal(0, 1, (needed, X.shape[1])) * noise_sd
        X_expanded.append(X_class[selected] + noise)
        y_expanded.append(np.full(needed, label, dtype=y.dtype))

    expanded_X = np.vstack(X_expanded)
    return pd.DataFrame(expanded_X, columns=X.columns), np.concatenate(y_expanded)


def smote_expansion(X_train, y_train, random_state=RANDOM_STATE):
    """Balance classes with the RC's SMOTE interpolation and scaled neighbors."""
    X = pd.DataFrame(X_train).copy().reset_index(drop=True)
    y = np.asarray(y_train)

    if len(X) != len(y):
        raise ValueError("X_train e y_train precisam ter a mesma quantidade de amostras.")

    X_values = X.to_numpy(dtype=float)
    largest = np.unique(y, return_counts=True)[1].max()
    scaler = StandardScaler().fit(X_values)
    X_scaled = scaler.transform(X_values)
    rng = np.random.default_rng(random_state)
    X_expanded, y_expanded = [X_values], [y.copy()]

    for label in np.unique(y):
        X_class = X_values[y == label]
        X_class_scaled = X_scaled[y == label]
        needed = largest - len(X_class)
        if needed <= 0:
            continue

        k_neighbors = min(5, len(X_class) - 1)
        if k_neighbors < 1:
            raise ValueError(
                f"SMOTE requer ao menos duas amostras na classe {label} do treino."
            )

        neighbors = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(
            X_class_scaled
        )
        neighbor_indices = neighbors.kneighbors(
            X_class_scaled, return_distance=False
        )
        selected = rng.integers(0, len(X_class), size=needed)
        partner_indices = neighbor_indices[
            selected,
            rng.integers(1, k_neighbors + 1, size=needed),
        ]
        gaps = rng.random((needed, 1))
        synthetic = X_class[selected] + gaps * (
            X_class[partner_indices] - X_class[selected]
        )
        X_expanded.append(synthetic)
        y_expanded.append(np.full(needed, label, dtype=y.dtype))

    expanded_X = np.vstack(X_expanded)
    return pd.DataFrame(expanded_X, columns=X.columns), np.concatenate(y_expanded)


def random_oversampling_expansion(X_train, y_train, random_state=RANDOM_STATE):
    """Equilibra as classes com cópias exatas de amostras do treino."""
    X = pd.DataFrame(X_train).reset_index(drop=True)
    y = np.asarray(y_train)
    rng = np.random.default_rng(random_state)
    labels, counts = np.unique(y, return_counts=True)
    selected = [np.arange(len(y))]
    for label, count in zip(labels, counts):
        selected.append(
            rng.choice(np.flatnonzero(y == label), size=counts.max() - count)
        )
    selected = np.concatenate(selected)
    return X.iloc[selected].reset_index(drop=True), y[selected]


def label_noise_expansion(X_train, y_train, random_state=RANDOM_STATE, rate=0.20):
    """Troca a etiqueta de uma fração do treino por outra classe ao acaso."""
    y = np.asarray(y_train).copy()
    labels = np.unique(y)
    rng = np.random.default_rng(random_state)
    for idx in np.flatnonzero(rng.random(len(y)) < rate):
        y[idx] = rng.choice(labels[labels != y[idx]])
    return pd.DataFrame(X_train).copy(), y


def original_dataset_expansion(X_train, y_train, random_state=RANDOM_STATE):
    """Devolve ao treino as linhas que a limpeza removeu do dataset original.

    Os duplicados só voltam se a sua cópia estiver no treino, por isso nenhuma
    cópia de uma amostra de teste é usada. random_state não é usado.
    """
    original = load_original_dataset()
    preprocessed = set(_row_keys(*load_dataset()))
    training = set(_row_keys(X_train, y_train))
    keep = [
        key in training or key not in preprocessed
        for key in _row_keys(original[FEATURES], original[TARGET])
    ]
    train = original[keep].reset_index(drop=True)
    return train[FEATURES], train[TARGET].to_numpy()


def zeroout_expansion(dataset, replication_factor=2,
                      random_state=RANDOM_STATE):
    """Expande um dataset preparado, preservando metadados para compatibilidade."""
    X, y = _get_xy(dataset)

    X = X.copy().reset_index(drop=True)

    if not {"source_id", "fold_id"}.issubset(X.columns):
        raise ValueError("Execute prepare_dataset() primeiro.")

    if "replica_id" in X.columns:
        raise ValueError("O dataset já passou pela expansão.")

    feature_columns = [
        col for col in X.columns
        if col not in ["source_id", "fold_id"]
    ]
    X_features, y_expanded = zeroout_train_expansion(
        X[feature_columns],
        y,
        random_state=random_state,
        replication_factor=replication_factor,
    )
    metadata = pd.concat(
        [
            X[["source_id", "fold_id"]].assign(replica_id=replica_id)
            for replica_id in range(replication_factor + 1)
        ],
        ignore_index=True,
    )
    return (
        pd.concat([X_features.reset_index(drop=True), metadata], axis=1),
        y_expanded,
    )


def physics_features(dataset):
    """Acrescenta potência máxima, Vmp/Voc, Imp/Isc e potência por módulo.

    Cada valor depende só da própria linha, por isso não há data leakage.
    """
    X, y = _get_xy(dataset)
    power = X["Vmp"] * X["Imp"]
    return X.assign(**{
        "Pmp": power,
        "Vmp/Voc": X["Vmp"] / X["Voc"],
        "Imp/Isc": X["Imp"] / X["Isc"],
        "Power per module": power / (X["Irradiance"] * X["N modules"]),
    }), y


def without_feature(dataset, feature):
    """Remove uma feature, como se o sensor nunca tivesse existido."""
    X, y = _get_xy(dataset)
    return X.drop(columns=feature), y


# =========================================================
# 3. Dados degradados (também alteram o teste)
# =========================================================

def missing_data(X_train, X_test, random_state=RANDOM_STATE, rate=0.05):
    """Apaga células ao acaso no treino e no teste."""
    rng = np.random.default_rng(random_state)
    return tuple(
        X.mask(rng.random(X.shape) < rate) for X in (X_train, X_test)
    )


def sensor_failure(X_train, X_test, random_state=RANDOM_STATE, feature=None):
    """Substitui uma feature do teste pela sua média no treino."""
    X_failed = X_test.copy()
    X_failed[feature] = X_train[feature].mean()
    return X_train, X_failed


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


def repeated_kfold(dataset, stratified=True, k=5, n_repeats=N_REPEATS):
    """Cria metadados de validação repetida, compatíveis com o protocolo RC."""
    X, y = _get_xy(dataset)
    if not isinstance(X, pd.DataFrame) or "source_id" not in X.columns:
        raise ValueError("Execute prepare_dataset() antes de criar repeated K-Fold.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError("k deve ser um inteiro >= 2.")
    if (
        isinstance(n_repeats, bool)
        or not isinstance(n_repeats, (int, np.integer))
        or n_repeats < 1
    ):
        raise ValueError("n_repeats deve ser um inteiro >= 1.")

    X = X.reset_index(drop=True)
    original_rows = (
        X["replica_id"].eq(0).to_numpy()
        if "replica_id" in X.columns
        else np.ones(len(X), dtype=bool)
    )
    base = X.loc[original_rows].copy()
    base["target"] = y[original_rows]
    inconsistent_targets = base.groupby("source_id")["target"].nunique()
    if (inconsistent_targets > 1).any():
        raise ValueError("Cada source_id deve corresponder a uma única classe.")
    base = base.drop_duplicates("source_id", keep="first")
    base_indices = base.index.to_numpy()
    base_source_ids = base["source_id"].to_numpy()
    feature_columns = [
        column for column in X.columns
        if column not in {"source_id", "fold_id", "replica_id"}
    ]
    base_X = X.loc[base_indices, feature_columns]
    base_y = y[base_indices]

    if k > len(base_y):
        raise ValueError("k não pode exceder a quantidade de observações originais.")
    if stratified:
        _, counts = np.unique(base_y, return_counts=True)
        if k > counts.min():
            raise ValueError(
                f"k={k} excede as {counts.min()} observações "
                "da classe minoritária."
            )
        splitter = RepeatedStratifiedKFold(
            n_splits=k,
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
        )
        index_splits = splitter.split(base_X, base_y)
    else:
        splitter = RepeatedKFold(
            n_splits=k,
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
        )
        index_splits = splitter.split(base_X)

    split_rows = []
    for split_id, (_, val_idx) in enumerate(index_splits, start=1):
        repeat_id = (split_id - 1) // k + 1
        fold_id = (split_id - 1) % k + 1
        split_rows.extend(
            {
                "split_id": split_id,
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "source_id": source_id,
            }
            for source_id in base_source_ids[val_idx]
        )
    return pd.DataFrame(
        split_rows,
        columns=["split_id", "repeat_id", "fold_id", "source_id"],
    )


# =========================================================
# 4. Classificadores
# =========================================================
# Cada classe tem três configurações:
#   build()    hiperparâmetros otimizados (os mais escolhidos em .search())
#   default()  hiperparâmetros por omissão do scikit-learn
#   search()   procura em grelha com validação cruzada interna (nested CV)

def _grid_search(pipeline, grid):
    """A semente dos folds internos é definida em cada split pelo ciclo comum."""
    return GridSearchCV(
        pipeline, grid, scoring="balanced_accuracy", n_jobs=-1,
        cv=StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    )


class LogisticRegressionModel:
    """Configura Logistic Regression, incluindo a normalização dos dados."""

    @staticmethod
    def build(max_iter=5000, class_weight=None):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=100,
                l1_ratio=0,
                solver="lbfgs",
                max_iter=max_iter,
                class_weight=class_weight,
            ),
        )

    @staticmethod
    def default(class_weight=None):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight=class_weight),
        )

    @staticmethod
    def search():
        C = [0.01, 0.1, 1, 10, 100, 1000, 10000]
        step = "logisticregression__"
        return _grid_search(
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
            ),
            [
                {step + "solver": ["lbfgs"], step + "l1_ratio": [0], step + "C": C},
                {step + "solver": ["saga"], step + "l1_ratio": [1], step + "C": C},
            ],
        )


class RandomForestModel:
    """Configura o classificador Random Forest."""

    @staticmethod
    def build(random_state=RANDOM_STATE, class_weight=None):
        return make_pipeline(
            StandardScaler(),
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                max_features="sqrt",
                min_samples_leaf=1,
                random_state=random_state,
                class_weight=class_weight,
                n_jobs=-1,
            ),
        )

    @staticmethod
    def default(random_state=RANDOM_STATE, class_weight=None):
        return RandomForestClassifier(
            random_state=random_state, class_weight=class_weight, n_jobs=-1
        )

    @staticmethod
    def search(random_state=RANDOM_STATE):
        return _grid_search(
            RandomForestClassifier(n_estimators=300, random_state=random_state),
            {
                "max_depth": [None, 10],
                "min_samples_leaf": [1, 3],
                "max_features": ["sqrt", 0.5, None],
            },
        )


class KNNModel:
    """Configura kNN, incluindo a normalização dos dados."""

    @staticmethod
    def build(n_neighbors=1):
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=n_neighbors,
                p=1,
                weights="uniform",
            ),
        )

    @staticmethod
    def default():
        return make_pipeline(StandardScaler(), KNeighborsClassifier())

    @staticmethod
    def search(neighbors=(1, 3, 5, 7, 9, 11, 15, 21)):
        return _grid_search(
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {
                "kneighborsclassifier__n_neighbors": list(neighbors),
                "kneighborsclassifier__weights": ["uniform", "distance"],
                "kneighborsclassifier__p": [1, 2],
            },
        )


class GaussianNBModel:
    """Configura o classificador Gaussian Naive Bayes."""

    @staticmethod
    def build():
        return GaussianNB(var_smoothing=1e-8)

    @staticmethod
    def default():
        return GaussianNB()

    @staticmethod
    def search():
        return _grid_search(
            GaussianNB(),
            {"var_smoothing": [10.0 ** e for e in range(-12, -1)]},
        )


class MLPModel:
    """Configura o MLP, incluindo a normalização dos dados."""

    @staticmethod
    def build():
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32,),
                alpha=0.0001,
                learning_rate_init=0.01,
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        )

    @staticmethod
    def default():
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        )

    @staticmethod
    def search():
        step = "mlpclassifier__"
        return _grid_search(
            MLPModel.default(),
            {
                step + "hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
                step + "alpha": [1e-4, 1e-2, 1.0],
                step + "learning_rate_init": [0.001, 0.01],
            },
        )


def _modelos(class_weight=None, hyperparameters="tuned"):
    """Reúne os classificadores; class_weight aplica-se a LR e Random Forest.

    hyperparameters: "tuned" (otimizados e fixos), "default" ou "search"
    (otimização por nested cross-validation dentro de cada split).
    """
    classes = {
        "Logistic Regression": LogisticRegressionModel,
        "Random Forest": RandomForestModel,
        "KNN": KNNModel,
        "Gaussian Naive Bayes": GaussianNBModel,
        "Neural Network (MLP)": MLPModel,
    }
    if hyperparameters == "search":
        if class_weight is not None:
            raise ValueError("class_weight não é usado com hyperparameters='search'.")
        models = {name: cls.search() for name, cls in classes.items()}
        # Mostra quanto o kNN depende de copiar o vizinho mais próximo (k = 1).
        models["KNN (k >= 3)"] = KNNModel.search((3, 5, 7, 9, 11, 15, 21))
        return models
    if hyperparameters not in ("tuned", "default"):
        raise ValueError("hyperparameters deve ser 'tuned', 'default' ou 'search'.")
    method = "build" if hyperparameters == "tuned" else "default"
    return {
        name: getattr(cls, method)(
            **({"class_weight": class_weight} if name in TUNED_PAIR else {})
        )
        for name, cls in classes.items()
    }


def imputation_models(method):
    """LR e Random Forest otimizados, com a imputação antes do classificador.

    Zero e média preenchem os valores físicos; kNN e MICE usam features
    normalizadas. A imputação aprende só com o treino de cada split.
    """
    imputers = {
        "Zero": SimpleImputer(strategy="constant", fill_value=0),
        "Mean": SimpleImputer(strategy="mean"),
        "KNN imputation": KNNImputer(n_neighbors=5),
        "MICE": IterativeImputer(random_state=RANDOM_STATE),
    }
    imputer = imputers[method]
    tuned = _modelos()
    models = {}
    for name in TUNED_PAIR:
        scaler, classifier = [step for _, step in tuned[name].steps]
        steps = (
            (imputer, scaler) if method in ("Zero", "Mean") else (scaler, imputer)
        )
        models[name] = make_pipeline(*steps, classifier)
    return models


# =========================================================
# 5. Avaliação: o ciclo comum a todas as experiências
# =========================================================

def _metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro F1-score": f1_score(y_true, y_pred, average="macro"),
        "Macro Recall": recall_score(y_true, y_pred, average="macro"),
    }


def _function_name(function):
    """Nome de uma função, com os argumentos fixados por partial()."""
    if isinstance(function, partial):
        arguments = ", ".join(f"{k}={v}" for k, v in function.keywords.items())
        return f"{function.func.__name__}({arguments})"
    return getattr(function, "__name__", type(function).__name__)


def compare_classifiers(
    dataset,
    stratified=True,
    k=5,
    original=True,
    class_weight=None,
    expansion: Optional[ExpansionFunction] = None,
    n_repeats=N_REPEATS,
    split_metadata: Optional[pd.DataFrame] = None,
    model_names: Optional[Tuple[str, ...]] = None,
    hyperparameters="tuned",
    models=None,
    perturbation: Optional[PerturbationFunction] = None,
    return_results=False,
):
    """Retorna texto de resultados de repeated K-Fold, sem imprimir.

    As métricas são a média e o desvio-padrão amostral dos splits.
    split_metadata tem uma linha por amostra de validação e as colunas
    split_id, repeat_id, fold_id e source_id.
    Com original=False, espera dados expandidos e avalia apenas os originais.
    class_weight é encaminhado para Logistic Regression e Random Forest;
    KNN, Gaussian Naive Bayes e MLP não suportam esse parâmetro.
    expansion, quando fornecida, é aplicada apenas ao treino de cada split.
    model_names permite avaliar um subconjunto dos classificadores.
    hyperparameters escolhe a configuração: "tuned", "default" ou "search".
    models substitui os classificadores por um dicionário {nome: modelo}.
    perturbation recebe (X_train, X_test) e simula dados degradados.
    Com return_results=True devolve (texto, DataFrame com uma linha por split).
    """
    
    X, y = _get_xy(dataset)
    labels = np.unique(y)

    if expansion is not None and not callable(expansion):
        raise TypeError("expansion deve ser uma função ou None.")
    if perturbation is not None and not callable(perturbation):
        raise TypeError("perturbation deve ser uma função ou None.")
    model_prototypes = models or _modelos(
        class_weight=class_weight, hyperparameters=hyperparameters
    )
    if model_names is not None:
        if not model_names or len(set(model_names)) != len(model_names):
            raise ValueError("model_names deve conter nomes únicos de classificadores.")
        unknown_models = set(model_names) - set(model_prototypes)
        if unknown_models:
            raise ValueError(
                f"Classificadores desconhecidos: {sorted(unknown_models)}."
            )
        model_prototypes = {
            name: model_prototypes[name] for name in model_names
        }
    if expansion is not None and not original:
        raise ValueError(
            "Passe o dataset preparado e use original=True ao fornecer expansion."
        )
    if expansion is not None and "replica_id" in X.columns:
        raise ValueError(
            "Não aplique expansion a um dataset já expandido; use o dataset preparado."
        )
    if "source_id" not in X.columns:
        raise ValueError("Execute prepare_dataset() antes de comparar classificadores.")
    if original and "replica_id" in X.columns:
        raise ValueError("Use original=False para um dataset já expandido.")
    if not original and "replica_id" not in X.columns:
        raise ValueError("original=False requer um dataset com replica_id.")

    if split_metadata is None:
        split_metadata = repeated_kfold(
            dataset,
            stratified=stratified,
            k=k,
            n_repeats=n_repeats,
        )
    if not isinstance(split_metadata, pd.DataFrame):
        raise TypeError("split_metadata deve ser um pandas DataFrame.")
    required_metadata = {"split_id", "repeat_id", "fold_id", "source_id"}
    if not required_metadata.issubset(split_metadata.columns):
        raise ValueError(
            "split_metadata deve conter split_id, repeat_id, fold_id e source_id."
        )
    if split_metadata["split_id"].nunique() != k * n_repeats:
        raise ValueError(
            f"split_metadata deve conter {k * n_repeats} splits "
            f"({k} folds x {n_repeats} repetições)."
        )
    expected_split_ids = set(range(1, k * n_repeats + 1))
    if set(split_metadata["split_id"].unique()) != expected_split_ids:
        raise ValueError("split_id deve estar numerado de 1 até k * n_repeats.")
    if split_metadata[list(required_metadata)].isna().any().any():
        raise ValueError("split_metadata não pode conter metadados nulos.")

    original_mask = (
        X["replica_id"].eq(0)
        if "replica_id" in X.columns
        else pd.Series(True, index=X.index)
    )
    all_source_ids = X.loc[original_mask, "source_id"].drop_duplicates().to_numpy()
    all_source_id_set = set(all_source_ids.tolist())
    source_ids = X["source_id"].to_numpy()
    splits = []

    for split_id, split_rows in split_metadata.groupby("split_id", sort=True):
        expected_repeat_id = (int(split_id) - 1) // k + 1
        expected_fold_id = (int(split_id) - 1) % k + 1
        if (
            split_rows["repeat_id"].nunique() != 1
            or split_rows["repeat_id"].iloc[0] != expected_repeat_id
            or split_rows["fold_id"].nunique() != 1
            or split_rows["fold_id"].iloc[0] != expected_fold_id
        ):
            raise ValueError(
                f"repeat_id/fold_id inconsistentes no split {split_id}."
            )
        validation_source_ids = split_rows["source_id"].to_numpy()
        validation_source_id_set = set(validation_source_ids.tolist())
        if len(validation_source_id_set) != len(validation_source_ids):
            raise ValueError(f"source_id duplicado na validação do split {split_id}.")
        if not validation_source_id_set.issubset(all_source_id_set):
            raise ValueError(f"split {split_id} contém source_id desconhecido.")

        training_source_ids = all_source_id_set - validation_source_id_set
        train_idx = np.flatnonzero(np.isin(source_ids, list(training_source_ids)))
        val_mask = np.isin(source_ids, validation_source_ids)
        if "replica_id" in X.columns:
            val_mask &= X["replica_id"].eq(0).to_numpy()
        val_idx = np.flatnonzero(val_mask)

        assert set(X.iloc[train_idx]["source_id"]).isdisjoint(
            X.iloc[val_idx]["source_id"]
        )
        splits.append((int(split_id), train_idx, val_idx))

    partitions = {
        "Repeated Stratified K-Fold" if stratified else "Repeated K-Fold": splits,
    }
    validation_samples = sum(len(val_idx) for _, _, val_idx in splits)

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

    fold_datasets = []
    for split_id, train_idx, val_idx in splits:
        X_train, X_val = _rows(X, train_idx), _rows(X, val_idx)
        y_train, y_val = y[train_idx], y[val_idx]

        if expansion is not None:
            X_train, y_train = expansion(
                X_train,
                y_train,
                random_state=RANDOM_STATE + split_id,
            )
            X_train, y_train = _get_xy((X_train, y_train))
        if perturbation is not None:
            X_train, X_val = perturbation(
                X_train, X_val, random_state=RANDOM_STATE + split_id
            )

        fold_datasets.append((split_id, X_train, X_val, y_train, y_val))

    expansion_name = (
        _function_name(expansion)
        if expansion is not None
        else ("pre-expanded dataset" if not original else "None")
    )
    expansion_title = {
        "zeroout_train_expansion": "ZEROOUT",
        "gaussian_noise_expansion": "GAUSSIAN",
        "smote_expansion": "SMOTE",
    }.get(expansion_name, expansion_name.upper())
    report_title = "PHOTOVOLTAIC FAULT DETECTION - MODEL ASSESSMENT"
    if expansion is not None:
        report_title += f" - {expansion_title}"
    elif class_weight is not None:
        report_title += " - CLASS WEIGHTS"
    lines = [
        report_title,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "=" * 52,
        f"Input samples in provided dataset: {len(y)}",
        f"Expansion: {expansion_name}",
        f"Out-of-fold validation samples: {validation_samples}",
        f"Number of classes: {len(labels)}",
        f"Stratified: {stratified}",
        f"K-Fold k: {k}",
        f"Repeated splits: {len(splits)} ({k} folds x {n_repeats} repeats)",
        f"Random state: {RANDOM_STATE}",
        f"Class weight: {class_weight}",
        "Hyperparameters: "
        + ("custom models" if models else hyperparameters),
        "Perturbation: "
        + (_function_name(perturbation) if perturbation else "None"),
        f"Class labels (confusion matrix order): {labels.tolist()}",
    ]

    rows = []
    for procedure, splits in partitions.items():
        lines.extend(["", "#" * 52, f"VALIDATION METHOD: {procedure}", "#" * 52])

        for name, prototype in model_prototypes.items():
            values = {
                key: [] for key in (
                    "Accuracy", "Balanced Accuracy", "Macro F1-score", "Macro Recall"
                )
            }
            all_true, all_pred = [], []
            fold_sizes = []

            for split_id, X_train, X_val, y_train, y_val in fold_datasets:
                # O clone evita carregar parâmetros aprendidos de folds anteriores;
                # StandardScaler dentro do Pipeline só aprende no treino.
                model = clone(prototype)
                if isinstance(model, GridSearchCV):
                    model.cv.random_state = RANDOM_STATE + split_id
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                scores = _metrics(y_val, y_pred)
                for key, value in scores.items():
                    values[key].append(value)
                recalls = recall_score(
                    y_val, y_pred, labels=labels, average=None, zero_division=0
                )
                rows.append({
                    "split_id": split_id,
                    "Classifier": name,
                    **scores,
                    **{
                        f"Recall {CLASS_NAMES.get(label, label)}": recall
                        for label, recall in zip(labels, recalls)
                    },
                    "Train size": len(y_train),
                    "Test size": len(y_val),
                    "Best parameters": (
                        str(model.best_params_)
                        if isinstance(model, GridSearchCV) else ""
                    ),
                })
                all_true.extend(y_val)
                all_pred.extend(y_pred)
                fold_sizes.append((len(X_train), len(X_val)))

            lines.extend(["", " " + "=" * 40, name, "=" * 40])
            if class_weight is not None and name in {
                "KNN",
                "Gaussian Naive Bayes",
                "Neural Network (MLP)",
            }:
                lines.append("Class weight: not supported by this classifier")
            lines.append(f"Splits: {len(splits)}")
            train_sizes = [size[0] for size in fold_sizes]
            validation_sizes = [size[1] for size in fold_sizes]
            lines.append(
                "Training/validation samples per split (min-max): "
                f"{min(train_sizes)}-{max(train_sizes)}/"
                f"{min(validation_sizes)}-{max(validation_sizes)}"
            )
            for key, series in values.items():
                lines.append(
                    f"{key} (mean ± std): "
                    f"{np.mean(series):.6f} ± {np.std(series, ddof=1):.6f}"
                )

            lines.append(
                "\nClassification Report (pooled out-of-fold predictions across splits):"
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

    text = "\n".join(lines) + "\n"
    return (text, pd.DataFrame(rows)) if return_results else text


# =========================================================
# 6. Estatística
# =========================================================

def corrected_resampled_ttest(differences, n_train, n_test):
    """Teste t corrigido para splits sobrepostos (Nadeau & Bengio, 2003)."""
    differences = np.asarray(differences, dtype=float)
    n = len(differences)
    variance = np.var(differences, ddof=1)
    if variance == 0:
        return 1.0 if differences.mean() == 0 else 0.0
    t = differences.mean() / np.sqrt((1 / n + n_test / n_train) * variance)
    return 2 * stats.t.sf(abs(t), df=n - 1)


def holm(pvalues):
    """Ajuste de Holm para várias comparações da mesma família."""
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, idx in enumerate(np.argsort(pvalues)):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def _paired_pvalue(a, b, metric):
    """p-valor da diferença a - b, emparelhada pelos splits."""
    a, b = a.set_index("split_id"), b.set_index("split_id")
    n_test = b["Test size"].mean()
    # Tamanho do treino do protocolo, antes de qualquer expansão.
    n_train = n_test * (b["fold_count"].iloc[0] - 1)
    return corrected_resampled_ttest(a[metric] - b[metric], n_train, n_test)


def compare_scenarios(results, reference, holm_by="Classifier"):
    """Resume cada cenário e compara-o com a referência, split a split.

    holm_by="Classifier": uma família de comparações por classificador (vários
    cenários contra a mesma referência). holm_by="Scenario": uma família por
    cenário (o mesmo cenário em vários classificadores).
    """
    metrics = ("Balanced Accuracy", SHADING)
    rows = []
    for (scenario, name), group in results.groupby(
        ["Scenario", "Classifier"], sort=False
    ):
        base = results[
            (results["Scenario"] == reference) & (results["Classifier"] == name)
        ]
        row = {"Scenario": scenario, "Classifier": name}
        for metric in metrics:
            row[metric] = 100 * group[metric].mean()
            row[f"{metric} SD"] = 100 * group[metric].std(ddof=1)
            row[f"{metric} diff"] = row[f"{metric} p"] = np.nan
            if scenario != reference and len(base):
                row[f"{metric} diff"] = row[metric] - 100 * base[metric].mean()
                row[f"{metric} p"] = _paired_pvalue(group, base, metric)
        rows.append(row)
    summary = pd.DataFrame(rows)
    for metric in metrics:
        summary[f"{metric} pH"] = np.nan
        tested = summary[summary[f"{metric} p"].notna()]
        for _, family in tested.groupby(holm_by):
            summary.loc[family.index, f"{metric} pH"] = holm(family[f"{metric} p"])
    return summary


def compare_with_best(results, scenario):
    """Compara o melhor classificador de um cenário com todos os outros."""
    results = results[results["Scenario"] == scenario]
    metric = "Balanced Accuracy"
    means = results.groupby("Classifier")[metric].mean().sort_values(ascending=False)
    best = results[results["Classifier"] == means.index[0]]
    others = means.index[1:]
    pvalues = [
        _paired_pvalue(best, results[results["Classifier"] == name], metric)
        for name in others
    ]
    return pd.DataFrame({
        "Best": means.index[0],
        "Classifier": others,
        "Balanced Accuracy diff": 100 * (means.iloc[0] - means.iloc[1:].to_numpy()),
        "pH": holm(pvalues),
    })


def format_summary(summary):
    """Tabela legível: balanced accuracy e recall de Shading/Soiling, em %."""
    def cell(row, metric):
        star = "*" if row[f"{metric} pH"] < SIGNIFICANCE_LEVEL else " "
        p = row[f"{metric} pH"]
        p = f"pH={p:.3f}" if pd.notna(p) else ""
        return f"{row[metric]:6.1f} ± {row[f'{metric} SD']:4.1f}{star} {p:<9}"

    width = summary["Scenario"].str.len().max() + 2
    lines = [
        f"{'Classifier':<22}{'Scenario':<{width}}{'Balanced accuracy':<26}"
        f"{'Shading/Soiling recall'}"
    ]
    for name, group in summary.groupby("Classifier", sort=False):
        for _, row in group.iterrows():
            lines.append(
                f"{name:<22}{row['Scenario']:<{width}}"
                f"{cell(row, 'Balanced Accuracy'):<26}{cell(row, SHADING)}"
            )
    lines.append(
        f"* pH < {SIGNIFICANCE_LEVEL}: teste t corrigido (Nadeau & Bengio) com "
        "ajuste de Holm, face à referência."
    )
    return "\n".join(lines) + "\n"


# =========================================================
# 7. Análises à parte
# =========================================================

def _iterate_splits(dataset, split_metadata):
    """Percorre os mesmos splits, só com as features do modelo."""
    X, y = _get_xy(dataset)
    source_ids = X["source_id"].to_numpy()
    X = X.drop(columns=[c for c in METADATA if c in X.columns])
    for split_id, rows in split_metadata.groupby("split_id", sort=True):
        test = np.isin(source_ids, rows["source_id"])
        yield split_id, X[~test], X[test], y[~test], y[test]


def feature_importance(dataset, split_metadata):
    """Perda de balanced accuracy ao baralhar cada feature no teste."""
    models = _modelos()
    rows = []
    for split_id, X_train, X_test, y_train, y_test in _iterate_splits(
        dataset, split_metadata
    ):
        for name in TUNED_PAIR:
            model = clone(models[name]).fit(X_train, y_train)
            if name == "Random Forest":
                # São muitas previsões curtas: sem threads é mais rápido.
                model[-1].n_jobs = 1
            importance = permutation_importance(
                model, X_test, y_test, scoring="balanced_accuracy",
                n_repeats=5, random_state=RANDOM_STATE,
            )
            rows += [
                {"split_id": split_id, "Classifier": name, "Feature": feature,
                 "Importance": 100 * value}
                for feature, value in zip(X_test.columns, importance.importances_mean)
            ]
    return pd.DataFrame(rows).pivot_table(
        index="Feature", columns="Classifier", values="Importance"
    ).sort_values("Random Forest", ascending=False)


def near_duplicates(dataset, split_metadata, threshold=0.05):
    """Fração do teste com uma amostra de treino quase idêntica.

    A distância ao vizinho mais próximo é dividida pela distância mediana
    entre pares de amostras do treino, com as features normalizadas.
    """
    distances = []
    for split_id, X_train, X_test, _, _ in _iterate_splits(dataset, split_metadata):
        scaler = StandardScaler().fit(X_train)
        train, test = scaler.transform(X_train), scaler.transform(X_test)
        closest, _ = NearestNeighbors(n_neighbors=1).fit(train).kneighbors(test)
        rng = np.random.default_rng(split_id)
        a, b = rng.integers(0, len(train), (2, 2000))
        typical = np.median(np.linalg.norm(train[a] - train[b], axis=1))
        distances.extend(closest[:, 0] / typical)
    return float(np.mean(np.asarray(distances) < threshold))


def detect_implausible_rows():
    """Compara três formas de encontrar as linhas inválidas do dataset original."""
    original = load_original_dataset()
    X, y = original[FEATURES], original[TARGET].to_numpy()
    keys = _row_keys(X, y)
    preprocessed = set(_row_keys(*load_dataset()))
    invalid = np.array([key not in preprocessed for key in keys])

    # a) Etiqueta diferente da prevista por um modelo que não viu a amostra.
    groups = pd.factorize(pd.Series(keys))[0]
    predicted = np.zeros(len(y), dtype=int)
    folds = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    for train, test in folds.split(X, y, groups=groups):
        model = RandomForestModel.build().fit(X.iloc[train], y[train])
        predicted[test] = model.predict(X.iloc[test])

    # b) Amostras invulgares dentro de cada classe.
    outlier = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        X_class = StandardScaler().fit_transform(X[y == label])
        detector = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
        outlier[y == label] = detector.fit_predict(X_class) == -1

    detectors = {
        "Label disagreement (out-of-fold)": predicted != y,
        "Isolation Forest (per class)": outlier,
        "Physics check (Voc vs temperature)": implausible_voc_rows(original),
    }
    return pd.DataFrame([
        {"Detector": name, "Flagged": int(flags.sum()),
         "Invalid rows found": int((flags & invalid).sum()),
         "Invalid rows": int(invalid.sum())}
        for name, flags in detectors.items()
    ])


# =========================================================
# 8. Experiências, pela ordem do artigo
# =========================================================

def experiments(dataset):
    """Define as experiências: cada cenário são argumentos do ciclo comum.

    O primeiro cenário de cada experiência é a referência da comparação.
    """
    def balancing(**common):
        """As mesmas técnicas de augmentation, com qualquer configuração."""
        return {
            "None (baseline)": common,
            "Class weights": {
                **common, "class_weight": "balanced", "model_names": TUNED_PAIR,
            },
            "Zero-out noise": {**common, "expansion": zeroout_train_expansion},
            "Gaussian noise": {**common, "expansion": gaussian_noise_expansion},
            "SMOTE": {**common, "expansion": smote_expansion},
        }

    pair = {"model_names": TUNED_PAIR}
    return {
        "dataset": {
            "title": "IV-A, Table II - Original vs. preprocessed dataset",
            "holm_by": "Scenario",
            "scenarios": {
                "Preprocessed": {"hyperparameters": "default"},
                "Original": {
                    "hyperparameters": "default",
                    "expansion": original_dataset_expansion,
                },
            },
        },
        "tuning": {
            "title": "IV-B, Table II - Default vs. tuned (nested cross-validation)",
            "holm_by": "Scenario",
            "scenarios": {
                "Default": {"hyperparameters": "default"},
                "Tuned": {"hyperparameters": "search"},
            },
        },
        "augmentation_default": {
            "title": "IV-C1, Table III - Augmentation with default hyperparameters",
            "scenarios": balancing(hyperparameters="default"),
        },
        "augmentation_tuned": {
            "title": "IV-C1 - Augmentation with tuned hyperparameters",
            "scenarios": {
                **balancing(),
                "Random oversampling": {
                    **pair, "expansion": random_oversampling_expansion,
                },
            },
        },
        "missing_data": {
            "title": "IV-C2, Fig. 3 - Missing data",
            "scenarios": {
                "Clean data": pair,
                **{
                    f"{method} @ {rate:.0%}": {
                        "models": imputation_models(method),
                        "perturbation": partial(missing_data, rate=rate),
                    }
                    for rate in MISSING_RATES
                    for method in ("Zero", "Mean", "KNN imputation", "MICE")
                },
            },
        },
        "sensor_failure": {
            "title": "IV-C2 - Sensor failure",
            "scenarios": {
                "All sensors": pair,
                **{
                    f"{feature} lost at test time": {
                        **pair,
                        "perturbation": partial(sensor_failure, feature=feature),
                    }
                    for feature in FEATURES
                },
                **{
                    f"{feature} removed, retrained": {
                        **pair, "dataset": without_feature(dataset, feature),
                    }
                    for feature in FEATURES
                },
            },
        },
        "data_quality": {
            "title": "IV-C3 - Physics-informed features and label noise",
            "scenarios": {
                "Clean data": pair,
                "Physics features": {**pair, "dataset": physics_features(dataset)},
                **{
                    f"{rate:.0%} wrong labels": {
                        **pair,
                        "expansion": partial(label_noise_expansion, rate=rate),
                    }
                    for rate in LABEL_NOISE_RATES
                },
            },
        },
    }


def run_experiment(experiment, dataset, split_metadata, n_repeats=N_REPEATS):
    """Corre todos os cenários com os mesmos splits e compara-os.

    Devolve (resumo em texto, relatórios completos, resultados por split).
    """
    reports, results = [], []
    for scenario, arguments in experiment["scenarios"].items():
        print(f"  {scenario}", flush=True)
        arguments = {"dataset": dataset, **arguments}
        report, rows = compare_classifiers(
            k=N_FOLDS,
            n_repeats=n_repeats,
            split_metadata=split_metadata,
            return_results=True,
            **arguments,
        )
        reports.append(f"\nSCENARIO: {scenario}\n{report}")
        rows.insert(0, "Scenario", scenario)
        results.append(rows)

    results = pd.concat(results, ignore_index=True)
    results["fold_count"] = N_FOLDS
    reference = next(iter(experiment["scenarios"]))
    summary = compare_scenarios(
        results, reference, experiment.get("holm_by", "Classifier")
    )
    text = f"{experiment['title']}\n{'=' * 72}\n{format_summary(summary)}"

    searched = results[results["Best parameters"] != ""]
    for scenario in searched["Scenario"].unique():
        text += (
            "\nBest classifier vs. the others (Holm)\n"
            + compare_with_best(results, scenario).round(3).to_string(index=False)
            + "\n\nMost frequently selected hyperparameters\n"
        )
        for name, group in searched.groupby("Classifier", sort=False):
            counts = group["Best parameters"].value_counts()
            text += f"{name}: {counts.index[0]} ({counts.iloc[0]}/{len(group)} splits)\n"
    return text, "\n".join(reports), results


def run_analyses(dataset, split_metadata):
    """Análises que não comparam classificadores (IV-B e IV-C3)."""
    return "\n".join([
        "IV-B, IV-C3 - Complementary analyses",
        "=" * 72,
        "Permutation importance, tuned models (points of balanced accuracy)",
        feature_importance(dataset, split_metadata).round(2).to_string(),
        "",
        "Test samples with a near-identical training sample: "
        f"{near_duplicates(dataset, split_metadata):.0%}",
        "",
        "Finding the implausible rows of the original dataset",
        detect_implausible_rows().to_string(index=False),
    ]) + "\n"


def _quiet_known_warnings():
    """Esconde avisos conhecidos do scikit-learn, também nos processos do grid.

    O 1.10 anuncia a troca de C por alpha na Logistic Regression, e a procura
    em grelha inclui combinações que não convergem.
    """
    messages = ("'C' was deprecated", "The max_iter was reached",
                "Stochastic Optimizer")
    for message in messages:
        warnings.filterwarnings("ignore", message=message)
    os.environ["PYTHONWARNINGS"] = ",".join(f"ignore:{m}" for m in messages)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="corre só estas experiências")
    parser.add_argument("--quick", action="store_true",
                        help="uma repetição (5 splits), para verificar o código")
    parser.add_argument("--list", action="store_true",
                        help="mostra os nomes das experiências")
    args = parser.parse_args(argv)
    n_repeats = 1 if args.quick else N_REPEATS
    _quiet_known_warnings()

    # Preparação e criação única dos metadados para os mesmos splits.
    dataset = prepare_dataset(load_dataset(), stratified=True, k=N_FOLDS)
    available = experiments(dataset)
    names = [*available, "analyses"]
    if args.list:
        print("\n".join(names))
        return
    selected = args.only or names
    unknown = set(selected) - set(names)
    if unknown:
        parser.error(f"experiências desconhecidas: {sorted(unknown)}")

    stamp = datetime.now().strftime("_%Y%m%d_%H%M%S")
    split_metadata = repeated_kfold(
        dataset, stratified=True, k=N_FOLDS, n_repeats=n_repeats
    )
    split_metadata.to_csv(FOLDER / f"kfold_splits{stamp}.csv", index=False)

    summaries = []
    for name in (n for n in names if n in selected):
        print(f"[{name}]", flush=True)
        output = FOLDER / f"kfold_results_{name}{stamp}"
        if name == "analyses":
            summary = report = run_analyses(dataset, split_metadata)
        else:
            summary, details, results = run_experiment(
                available[name], dataset, split_metadata, n_repeats
            )
            report = summary + details
            results.to_csv(output.with_suffix(".csv"), index=False)
        output.with_suffix(".txt").write_text(report, encoding="utf-8")
        summaries.append(summary)
        print("\n" + summary, flush=True)

    # Resumo de todas as experiências, pela ordem do artigo.
    (FOLDER / f"kfold_results_whole{stamp}.txt").write_text(
        "\n\n".join(summaries), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
