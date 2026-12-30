"""Benchmark de métodos de classificação de falhas fotovoltaicas: K-Fold.

Mantém os classificadores e métricas do Preliminary.py original.
Usa o dataset higienizado (656 amostras), que já não contém duplicações.

Execução:
    python kfold_classifiers_benchmark.py

Funções públicas:
    kfold(dataset, stratified=True, k=5)
    repeated_kfold(dataset, stratified=True, k=5, n_repeats=10)
    compare_classifiers(dataset, stratified=True, test_size=0.20, k=5,
                        class_weight=None, expansion=None,
                        hyperparameters="tuned", degradation=None)
    zeroout_train_expansion(X_train, y_train, random_state=RANDOM_STATE)
    gaussian_noise_expansion(X_train, y_train, random_state=RANDOM_STATE)
    smote_expansion(X_train, y_train, random_state=RANDOM_STATE)
    original_dataset_expansion(X_train, y_train, random_state=RANDOM_STATE)
    label_noise_expansion(X_train, y_train, random_state=RANDOM_STATE)
    missing_data(X_train, X_val, random_state=RANDOM_STATE)
    sensor_failure(X_train, X_val, random_state=RANDOM_STATE)
    physics_features(dataset)

O argumento dataset é a tupla (X, y), em que X pode ser um DataFrame
pandas ou uma matriz NumPy, e y é uma Series ou vetor de classes.
class_weight é usado por Logistic Regression e Random Forest.
expansion é uma função aplicada ao treino de cada fold.
degradation é uma função aplicada ao treino e à validação de cada fold.
"""

from functools import partial
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
from datetime import *

from sklearn.base import clone
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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
GAUSSIAN_NOISE_LEVEL = 0.05
CONTINUOUS_FEATURE_COUNT = 7
MISSING_RATES = (0.05, 0.10, 0.20, 0.30)
IMPUTATION_METHODS = ("Zero", "Mean", "KNN", "MICE")
LABEL_NOISE_RATES = (0.05, 0.10, 0.20)
SHADING_CLASS = 5
ExpansionFunction = Callable[
    [pd.DataFrame, np.ndarray, int],
    Tuple[pd.DataFrame, np.ndarray],
]
DATASET_PATH = Path(__file__).with_name("fault_data_higienizado.csv")
ORIGINAL_DATASET_PATH = Path(__file__).with_name("fault_data.csv")
OUTPUT_PATH_ORIGINAL = Path(__file__).with_name("kfold_results_original.txt").with_name(f"kfold_results_original{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_ZEROOUT = Path(__file__).with_name(f"kfold_results_zeroout{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_GAUSSIAN = Path(__file__).with_name(f"kfold_results_gaussian{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_SMOTE = Path(__file__).with_name(f"kfold_results_smote{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_CLASS_WEIGHTS = Path(__file__).with_name(f"kfold_results_class_weights{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_DEFAULT = Path(__file__).with_name(f"kfold_results_default{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_SEARCH = Path(__file__).with_name(f"kfold_results_search{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_MISSING = Path(__file__).with_name(f"kfold_results_missing_data{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_SENSOR = Path(__file__).with_name(f"kfold_results_sensor_failure{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_PHYSICS = Path(__file__).with_name(f"kfold_results_physics_features{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_LABEL_NOISE = Path(__file__).with_name(f"kfold_results_label_noise{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_WHOLE = Path(__file__).with_name(f"kfold_results_whole{datetime.now().strftime('_%Y%m%d_%H%M%S')}.txt")
OUTPUT_PATH_SPLITS = Path(__file__).with_name("kfold_splits.txt").with_name(f"kfold_splits{datetime.now().strftime('_%Y%m%d_%H%M%S')}.csv")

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


def original_dataset_expansion(X_train, y_train, random_state=RANDOM_STATE):
    """Devolve ao treino as linhas do dataset original retiradas na limpeza.

    Um duplicado só volta se a sua cópia estiver no treino, por isso nenhuma
    cópia de uma amostra de validação é usada. random_state não é usado.
    """
    X = pd.DataFrame(X_train)
    original = pd.read_csv(ORIGINAL_DATASET_PATH, sep=";", decimal=",").to_numpy(float)
    clean = pd.read_csv(DATASET_PATH).to_numpy(float)
    train = np.column_stack([X.to_numpy(float), y_train])

    clean_rows = set(map(tuple, clean.round(6)))
    train_rows = set(map(tuple, train.round(6)))
    keep = [
        row in train_rows or row not in clean_rows
        for row in map(tuple, original.round(6))
    ]
    expanded = original[keep]
    return (
        pd.DataFrame(expanded[:, :-1], columns=X.columns),
        expanded[:, -1].astype(np.asarray(y_train).dtype),
    )


def label_noise_expansion(X_train, y_train, random_state=RANDOM_STATE, rate=0.20):
    """Troca a etiqueta de uma fração do treino por outra classe ao acaso."""
    y = np.asarray(y_train).copy()
    labels = np.unique(y)
    rng = np.random.default_rng(random_state)
    for idx in np.flatnonzero(rng.random(len(y)) < rate):
        y[idx] = rng.choice(labels[labels != y[idx]])
    return pd.DataFrame(X_train).copy(), y


def missing_data(X_train, X_val, random_state=RANDOM_STATE, rate=0.05,
                 method="Mean"):
    """Apaga células ao acaso no treino e na validação e preenche-as.

    A imputação aprende só com o treino. KNN e MICE usam features normalizadas.
    """
    imputer = {
        "Zero": SimpleImputer(strategy="constant", fill_value=0),
        "Mean": SimpleImputer(strategy="mean"),
        "KNN": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=5)),
        "MICE": make_pipeline(
            StandardScaler(), IterativeImputer(random_state=RANDOM_STATE)
        ),
    }[method]
    rng = np.random.default_rng(random_state)
    X_train = X_train.mask(rng.random(X_train.shape) < rate)
    X_val = X_val.mask(rng.random(X_val.shape) < rate)
    return (
        pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns),
        pd.DataFrame(imputer.transform(X_val), columns=X_val.columns),
    )


def sensor_failure(X_train, X_val, random_state=RANDOM_STATE, feature=None):
    """Substitui uma feature da validação pela sua média no treino."""
    X_val = X_val.copy()
    X_val[feature] = X_train[feature].mean()
    return X_train, X_val


def physics_features(dataset):
    """Acrescenta potência máxima, Vmp/Voc, Imp/Isc e potência por módulo.

    Cada valor depende só da própria linha, por isso não há data leakage.
    """
    X, y = _get_xy(dataset)
    irradiance, _, voc, isc, vmp, imp, _, n_modules = (
        X.iloc[:, i] for i in range(8)
    )
    return X.assign(**{
        "Pmp": vmp * imp,
        "Vmp/Voc": vmp / voc,
        "Imp/Isc": imp / isc,
        "Power per module": vmp * imp / (irradiance * n_modules),
    }), y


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


# ---------------------------------------------------------
# Configuração individual de cada classificador
# ---------------------------------------------------------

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


class GaussianNBModel:
    """Configura o classificador Gaussian Naive Bayes."""

    @staticmethod
    def build():
        return GaussianNB(var_smoothing=1e-8)


class MLPModel:
    """Configura o MLP com os parâmetros ajustados no RC."""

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


def _modelos(class_weight=None):
    """Reúne os classificadores; class_weight aplica-se a LR e Random Forest."""
    return {
        "Logistic Regression": LogisticRegressionModel.build(
            class_weight=class_weight
        ),
        "Random Forest": RandomForestModel.build(class_weight=class_weight),
        "KNN": KNNModel.build(),
        "Gaussian Naive Bayes": GaussianNBModel.build(),
        "Neural Network (MLP)": MLPModel.build(),
    }


def _modelos_default(class_weight=None):
    """Os mesmos classificadores com os hiperparâmetros por omissão."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight=class_weight),
        ),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight=class_weight, n_jobs=-1
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "Gaussian Naive Bayes": GaussianNB(),
        "Neural Network (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def _modelos_search():
    """Procura os hiperparâmetros dentro do treino de cada split (nested CV).

    Os valores fixos em _modelos() são os mais escolhidos nesta procura.
    """
    C = [0.01, 0.1, 1, 10, 100, 1000, 10000]
    grids = {
        "Logistic Regression": [
            {
                "logisticregression__solver": [solver],
                "logisticregression__l1_ratio": [l1_ratio],
                "logisticregression__C": C,
                "logisticregression__max_iter": [5000],
            }
            for solver, l1_ratio in (("lbfgs", 0), ("saga", 1))
        ],
        "Random Forest": {
            "n_estimators": [300],
            "max_depth": [None, 10],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", 0.5, None],
        },
        "KNN": {
            "kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21],
            "kneighborsclassifier__weights": ["uniform", "distance"],
            "kneighborsclassifier__p": [1, 2],
        },
        "Gaussian Naive Bayes": {
            "var_smoothing": [10.0 ** e for e in range(-12, -1)],
        },
        "Neural Network (MLP)": {
            "mlpclassifier__hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
            "mlpclassifier__alpha": [1e-4, 1e-2, 1.0],
            "mlpclassifier__learning_rate_init": [0.001, 0.01],
        },
    }
    return {
        name: GridSearchCV(
            model,
            grids[name],
            scoring="balanced_accuracy",
            cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            n_jobs=-1,
        )
        for name, model in _modelos_default().items()
    }


def _metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro F1-score": f1_score(y_true, y_pred, average="macro"),
        "Macro Recall": recall_score(y_true, y_pred, average="macro"),
        "Shading/Soiling Recall": recall_score(
            y_true, y_pred, labels=[SHADING_CLASS], average="macro",
            zero_division=0,
        ),
    }


def compare_classifiers(
    dataset,
    stratified=True,
    test_size=0.20,
    k=5,
    original=True,
    class_weight=None,
    expansion: Optional[ExpansionFunction] = None,
    n_repeats=N_REPEATS,
    split_metadata: Optional[pd.DataFrame] = None,
    model_names: Optional[Tuple[str, ...]] = None,
    hyperparameters="tuned",
    degradation: Optional[Callable] = None,
    scenario="",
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
    hyperparameters: "tuned" (fixos), "default" ou "search" (nested CV).
    degradation, quando fornecida, recebe o treino e a validação de cada split.
    scenario é um texto livre acrescentado ao título do relatório.
    """
    
    X, y = _get_xy(dataset)
    labels = np.unique(y)

    if expansion is not None and not callable(expansion):
        raise TypeError("expansion deve ser uma função ou None.")
    if hyperparameters == "tuned":
        model_prototypes = _modelos(class_weight=class_weight)
    elif hyperparameters == "default":
        model_prototypes = _modelos_default(class_weight=class_weight)
    elif hyperparameters == "search" and class_weight is None:
        model_prototypes = _modelos_search()
    else:
        raise ValueError(
            "hyperparameters deve ser 'tuned', 'default' ou 'search' "
            "('search' não aceita class_weight)."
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
        if degradation is not None:
            X_train, X_val = degradation(
                X_train,
                X_val,
                random_state=RANDOM_STATE + split_id,
            )

        fold_datasets.append((split_id, X_train, X_val, y_train, y_val))

    # Uma expansion criada com partial() tem o nome da função em .func.
    expansion_function = getattr(expansion, "func", expansion)
    expansion_name = (
        getattr(expansion_function, "__name__", type(expansion).__name__)
        if expansion is not None
        else ("pre-expanded dataset" if not original else "None")
    )
    expansion_title = {
        "zeroout_train_expansion": "ZEROOUT",
        "gaussian_noise_expansion": "GAUSSIAN",
        "smote_expansion": "SMOTE",
        "original_dataset_expansion": "ORIGINAL DATASET",
        "label_noise_expansion": "WRONG LABELS",
    }.get(expansion_name, expansion_name.upper())
    report_title = "PHOTOVOLTAIC FAULT DETECTION - MODEL ASSESSMENT"
    if expansion is not None:
        report_title += f" - {expansion_title}"
    elif class_weight is not None:
        report_title += " - CLASS WEIGHTS"
    if scenario:
        report_title += f" - {scenario}"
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
        f"Hyperparameters: {hyperparameters}",
        f"Class labels (confusion matrix order): {labels.tolist()}",
    ]

    for procedure, splits in partitions.items():
        lines.extend(["", "#" * 52, f"VALIDATION METHOD: {procedure}", "#" * 52])

        for name, prototype in model_prototypes.items():
            values = {
                key: [] for key in (
                    "Accuracy", "Balanced Accuracy", "Macro F1-score", "Macro Recall",
                    "Shading/Soiling Recall",
                )
            }
            all_true, all_pred = [], []
            fold_sizes = []

            for split_id, X_train, X_val, y_train, y_val in fold_datasets:
                # O clone evita carregar parâmetros aprendidos de folds anteriores;
                # StandardScaler dentro do Pipeline só aprende no treino.
                model = clone(prototype)
                if hyperparameters == "search":
                    model.cv.random_state = RANDOM_STATE + split_id
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                for key, value in _metrics(y_val, y_pred).items():
                    values[key].append(value)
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

    return "\n".join(lines) + "\n"



def main():

    df = pd.read_csv(DATASET_PATH)

    df.columns = [" ".join(column.split()) for column in df.columns]

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Preparação e criação única dos metadados para os mesmos 50 splits.
    dataset = prepare_dataset(
        (X, y),
        stratified=True,
        k=N_FOLDS
    )
    split_metadata = repeated_kfold(
        dataset,
        stratified=True,
        k=N_FOLDS,
        n_repeats=N_REPEATS,
    )
    split_metadata.to_csv(OUTPUT_PATH_SPLITS, index=False)

    # Execução do benchmark.
    report = compare_classifiers(
        dataset,
        stratified=True,
        k=N_FOLDS,
        original=True,
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
    )
    OUTPUT_PATH_ORIGINAL.write_text(report, encoding="utf-8")

    report_class_weights = compare_classifiers(
        dataset,
        stratified=True,
        k=N_FOLDS,
        class_weight="balanced",
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
        model_names=("Random Forest", "Logistic Regression"),
    )
    print(report_class_weights, end="")
    OUTPUT_PATH_CLASS_WEIGHTS.write_text(report_class_weights, encoding="utf-8")

    # A expansão é aplicada apenas ao treino de cada fold.
    report_zeroout = compare_classifiers(
        dataset,
        stratified=True,
        k=N_FOLDS,
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
        expansion=zeroout_train_expansion,
    )

    print(report_zeroout, end="")

    OUTPUT_PATH_ZEROOUT.write_text(report_zeroout, encoding="utf-8")

    report_gaussian = compare_classifiers(
        dataset,
        stratified=True,
        k=N_FOLDS,
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
        expansion=gaussian_noise_expansion,
    )
    print(report_gaussian, end="")
    OUTPUT_PATH_GAUSSIAN.write_text(report_gaussian, encoding="utf-8")

    report_smote = compare_classifiers(
        dataset,
        stratified=True,
        k=N_FOLDS,
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
        expansion=smote_expansion,
    )
    print(report_smote, end="")
    OUTPUT_PATH_SMOTE.write_text(report_smote, encoding="utf-8")

    # Hyperparâmetros por omissão: dataset original e as mesmas técnicas.
    report_default = "\n".join(
        compare_classifiers(
            dataset,
            stratified=True,
            k=N_FOLDS,
            n_repeats=N_REPEATS,
            split_metadata=split_metadata,
            hyperparameters="default",
            **technique,
        )
        for technique in (
            {},
            {"expansion": original_dataset_expansion},
            {
                "class_weight": "balanced",
                "model_names": ("Random Forest", "Logistic Regression"),
            },
            {"expansion": zeroout_train_expansion},
            {"expansion": gaussian_noise_expansion},
            {"expansion": smote_expansion},
        )
    )
    print(report_default, end="")
    OUTPUT_PATH_DEFAULT.write_text(report_default, encoding="utf-8")

    # Dados em falta no treino e na validação.
    report_missing = "\n".join(
        compare_classifiers(
            dataset,
            stratified=True,
            k=N_FOLDS,
            n_repeats=N_REPEATS,
            split_metadata=split_metadata,
            model_names=("Random Forest", "Logistic Regression"),
            degradation=partial(missing_data, rate=rate, method=method),
            scenario=f"MISSING DATA {rate:.0%} - {method}",
        )
        for rate in MISSING_RATES
        for method in IMPUTATION_METHODS
    )
    print(report_missing, end="")
    OUTPUT_PATH_MISSING.write_text(report_missing, encoding="utf-8")

    # Cada sensor perdido na validação, ou retirado antes de um novo treino.
    report_sensor = "\n".join(
        compare_classifiers(
            sensor_dataset,
            stratified=True,
            k=N_FOLDS,
            n_repeats=N_REPEATS,
            split_metadata=split_metadata,
            model_names=("Random Forest", "Logistic Regression"),
            degradation=degradation,
            scenario=f"SENSOR {scenario} - {feature}",
        )
        for feature in X.columns
        for scenario, sensor_dataset, degradation in (
            ("LOST", dataset, partial(sensor_failure, feature=feature)),
            ("REMOVED", (dataset[0].drop(columns=feature), dataset[1]), None),
        )
    )
    print(report_sensor, end="")
    OUTPUT_PATH_SENSOR.write_text(report_sensor, encoding="utf-8")

    report_physics = compare_classifiers(
        physics_features(dataset),
        stratified=True,
        k=N_FOLDS,
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
        model_names=("Random Forest", "Logistic Regression"),
        scenario="PHYSICS FEATURES",
    )
    print(report_physics, end="")
    OUTPUT_PATH_PHYSICS.write_text(report_physics, encoding="utf-8")

    report_label_noise = "\n".join(
        compare_classifiers(
            dataset,
            stratified=True,
            k=N_FOLDS,
            n_repeats=N_REPEATS,
            split_metadata=split_metadata,
            model_names=("Random Forest", "Logistic Regression"),
            expansion=partial(label_noise_expansion, rate=rate),
            scenario=f"{rate:.0%}",
        )
        for rate in LABEL_NOISE_RATES
    )
    print(report_label_noise, end="")
    OUTPUT_PATH_LABEL_NOISE.write_text(report_label_noise, encoding="utf-8")

    # Procura de hiperparâmetros em cada split; é o passo mais demorado.
    report_search = compare_classifiers(
        dataset,
        stratified=True,
        k=N_FOLDS,
        n_repeats=N_REPEATS,
        split_metadata=split_metadata,
        hyperparameters="search",
        scenario="HYPERPARAMETER SEARCH",
    )
    print(report_search, end="")
    OUTPUT_PATH_SEARCH.write_text(report_search, encoding="utf-8")

    whole_report = "\n".join(
        [
            report_class_weights.rstrip(),
            report_zeroout.rstrip(),
            report_gaussian.rstrip(),
            report_smote.rstrip(),
            report_default.rstrip(),
            report_missing.rstrip(),
            report_sensor.rstrip(),
            report_physics.rstrip(),
            report_label_noise.rstrip(),
            report_search.rstrip(),
        ]
    ) + "\n"
    OUTPUT_PATH_WHOLE.write_text(whole_report, encoding="utf-8")

if __name__ == "__main__":
    main()
