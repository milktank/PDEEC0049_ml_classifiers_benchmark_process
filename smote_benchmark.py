"""Oversampling das classes minoritárias (SMOTE e variantes) dentro de cada fold.

Este módulo não altera kfold_classifiers_benchmark.py: reutiliza o mesmo
dataset, a mesma semente e os mesmos quatro classificadores, e acrescenta
estratégias de reequilíbrio aplicadas SÓ aos dados de treino de cada fold.

Estratégias comparadas:
    baseline         sem reequilíbrio (igual ao benchmark original)
    balanced         class_weight="balanced" (LR, RF); priors uniformes (GNB);
                     o kNN não tem equivalente e repete o baseline
    smote            SMOTE nas classes 2 e 5
    borderline       Borderline-SMOTE (variante 1) nas classes 2 e 5
    smotenc          SMOTE-NC nas classes 2 e 5: as features de configuração
                     (Number of modules/string/parallel) são tratadas como
                     categóricas, por isso as amostras sintéticas só recebem
                     valores que existem nos dados

Porquê dentro do fold: o SMOTE interpola entre vizinhos. Se fosse aplicado
antes do K-Fold, amostras sintéticas criadas a partir de observações de
validação entrariam no treino (data leakage). Com o Pipeline do
imbalanced-learn, o sampler só corre em fit(); em predict() é ignorado.

Avaliação: RepeatedStratifiedKFold (5 folds x 10 repetições), com os mesmos
splits para todas as estratégias, o que permite comparações emparelhadas.
A diferença face ao baseline é acompanhada de um intervalo de confiança a 95 %
com a correção de Nadeau & Bengio (2003) para folds sobrepostos.

Execução:
    python smote_benchmark.py                 # 5x10, alvo = classe maioritária
    python smote_benchmark.py --repeats 3 --target 0.5
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from imblearn.over_sampling import SMOTE, BorderlineSMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DATASET_PATH = Path(__file__).with_name("fault_data_higienizado.csv")

MINORITY_CLASSES = (2, 5)
# Posições (no CSV) das features de configuração, que são discretas.
DISCRETE_FEATURES = (7, 8, 9)
STRATEGIES = ("baseline", "balanced", "smote", "borderline", "smotenc")
MODELS = ("Logistic Regression", "Random Forest", "KNN", "Gaussian Naive Bayes")


def load_dataset(path=DATASET_PATH):
    """Lê o CSV higienizado e devolve (X, y) com y inteiro."""
    df = pd.read_csv(path)
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy(dtype=int)
    return X, y


def minority_targets(y, minority=MINORITY_CLASSES, target=1.0):
    """Número final de amostras de cada classe minoritária no treino.

    target é uma fração da classe maioritária do treino: 1.0 iguala-a,
    0.5 leva as minoritárias a metade. Nunca se removem amostras: se a
    classe já tiver mais do que o alvo, mantém-se como está.
    """
    if not 0 < target <= 1:
        raise ValueError("target deve estar em ]0, 1].")
    labels, counts = np.unique(y, return_counts=True)
    count = dict(zip(labels.tolist(), counts.tolist()))
    goal = int(round(max(counts) * target))
    return {c: max(count[c], goal) for c in minority if c in count}


class MinorityOversampler:
    """Sampler compatível com o Pipeline do imbalanced-learn.

    Calcula o sampling_strategy a partir do y de treino de cada fold, para
    que só as classes 2 e 5 cresçam e as restantes fiquem intactas.
    """

    def __init__(self, kind="smote", target=1.0, k_neighbors=5,
                 categorical_features=DISCRETE_FEATURES,
                 random_state=RANDOM_STATE):
        self.kind = kind
        self.target = target
        self.k_neighbors = k_neighbors
        self.categorical_features = categorical_features
        self.random_state = random_state

    # API mínima de estimator para clone() e Pipeline.
    def get_params(self, deep=True):
        return {
            "kind": self.kind,
            "target": self.target,
            "k_neighbors": self.k_neighbors,
            "categorical_features": self.categorical_features,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _sampler(self, y):
        strategy = minority_targets(y, target=self.target)
        # k não pode exceder o número de vizinhos disponíveis na classe.
        smallest = min(int(np.sum(y == c)) for c in strategy)
        k = min(self.k_neighbors, smallest - 1)
        common = dict(sampling_strategy=strategy, k_neighbors=k,
                      random_state=self.random_state)
        if self.kind == "smote":
            return SMOTE(**common)
        if self.kind == "borderline":
            return BorderlineSMOTE(kind="borderline-1", m_neighbors=10,
                                   **common)
        if self.kind == "smotenc":
            return SMOTENC(categorical_features=list(self.categorical_features),
                           **common)
        raise ValueError(f"Sampler desconhecido: {self.kind}")

    def fit_resample(self, X, y):
        return self._sampler(np.asarray(y)).fit_resample(X, y)


def build_model(name, strategy="baseline", target=1.0):
    """Pipeline: StandardScaler -> [oversampler] -> classificador.

    O scaler vem antes do SMOTE para que os vizinhos sejam calculados com
    as features na mesma escala (sem isso, Irradiance domina a distância).
    RF e GNB são invariantes à escala, por isso o scaler não os altera.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Estratégia desconhecida: {strategy}")
    balanced = strategy == "balanced"

    if name == "Logistic Regression":
        clf = LogisticRegression(
            max_iter=2000, class_weight="balanced" if balanced else None)
    elif name == "Random Forest":
        clf = RandomForestClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced" if balanced else None)
    elif name == "KNN":
        clf = KNeighborsClassifier(n_neighbors=5)
    elif name == "Gaussian Naive Bayes":
        # Equivalente a "balanced" no GNB: todas as classes com o mesmo prior.
        clf = GaussianNB(priors=np.full(5, 0.2) if balanced else None)
    else:
        raise ValueError(f"Modelo desconhecido: {name}")

    steps = [("scaler", StandardScaler())]
    if strategy in ("smote", "borderline", "smotenc"):
        steps.append(("oversample", MinorityOversampler(strategy, target)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def splits(X, y, k=5, repeats=10, random_state=RANDOM_STATE):
    """Os mesmos splits para todas as estratégias (comparação emparelhada)."""
    cv = RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats,
                                 random_state=random_state)
    return list(cv.split(X, y))


def _fold_metrics(y_true, y_pred, labels):
    rec = recall_score(y_true, y_pred, labels=labels, average=None,
                       zero_division=0)
    out = {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
    }
    for c, r in zip(labels, rec):
        out[f"recall_{c}"] = r
    return out


def evaluate(X, y, model_name, strategy, fold_splits, target=1.0):
    """Corre o pipeline em todos os splits.

    Devolve (DataFrame por fold, matriz de confusão acumulada).
    """
    labels = np.unique(y)
    prototype = build_model(model_name, strategy, target)
    rows = []
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for train_idx, val_idx in fold_splits:
        model = clone(prototype)
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[val_idx])
        rows.append(_fold_metrics(y[val_idx], y_pred, labels))
        cm += confusion_matrix(y[val_idx], y_pred, labels=labels)
    return pd.DataFrame(rows), cm


def corrected_paired_ttest(diff, n_train, n_test, k):
    """Teste t emparelhado corrigido (Nadeau & Bengio, 2003).

    diff: diferenças por fold (estratégia - baseline).
    Devolve (média, meia-largura do IC95, p-valor bilateral).
    """
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    var = np.var(diff, ddof=1)
    if var == 0:
        return diff.mean(), 0.0, (1.0 if diff.mean() == 0 else 0.0)
    se = np.sqrt((1 / n + n_test / n_train) * var)
    t = diff.mean() / se
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    half = stats.t.ppf(0.975, df=n - 1) * se
    return diff.mean(), half, p


def run_benchmark(X, y, k=5, repeats=10, target=1.0,
                  strategies=STRATEGIES, models=MODELS):
    """Corre todas as combinações e devolve (resumo, folds, matrizes)."""
    fold_splits = splits(X, y, k, repeats)
    n_test = len(y) / k
    n_train = len(y) - n_test
    per_fold, cms = {}, {}
    for m in models:
        for s in strategies:
            per_fold[m, s], cms[m, s] = evaluate(X, y, m, s, fold_splits,
                                                 target)

    rows = []
    for m in models:
        base = per_fold[m, "baseline"]
        for s in strategies:
            df = per_fold[m, s]
            row = {"model": m, "strategy": s}
            for col in df.columns:
                row[col] = df[col].mean()
                row[col + "_std"] = df[col].std(ddof=1)
            d, half, p = corrected_paired_ttest(
                df["macro_f1"] - base["macro_f1"], n_train, n_test, k)
            row.update(d_macro_f1=d, d_macro_f1_ci=half, p_macro_f1=p)
            rows.append(row)
    return pd.DataFrame(rows), per_fold, cms


def format_report(summary, cms, k, repeats, target, y):
    labels = np.unique(y)
    lines = [
        "PHOTOVOLTAIC FAULT DETECTION - MINORITY OVERSAMPLING",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "=" * 72,
        f"Samples: {len(y)} | class counts: "
        + ", ".join(f"{c}={int(np.sum(y == c))}" for c in labels),
        f"Validation: RepeatedStratifiedKFold k={k} x {repeats} repeats "
        f"(same splits for every strategy)",
        f"Oversampled classes: {list(MINORITY_CLASSES)} -> "
        f"{target:.0%} of the majority class of each training fold",
        f"Random state: {RANDOM_STATE}",
        "",
        "dF1 = paired difference in Macro F1 vs baseline, with 95% CI and",
        "p-value of the corrected resampled t-test (Nadeau & Bengio, 2003).",
    ]
    for m, group in summary.groupby("model", sort=False):
        lines += ["", "=" * 72, m, "=" * 72,
                  f"{'strategy':<11}{'MacroF1':>9}{'BalAcc':>9}"
                  f"{'Rec2':>8}{'Rec5':>8}   {'dF1 [95% CI]':<22}{'p':>7}"]
        for _, r in group.iterrows():
            if r.strategy == "baseline":
                delta, p = "-", ""
            else:
                delta = (f"{r.d_macro_f1:+.3f} ±{r.d_macro_f1_ci:.3f}")
                p = f"{r.p_macro_f1:.3f}"
            lines.append(
                f"{r.strategy:<11}{r.macro_f1:>9.3f}{r.bal_acc:>9.3f}"
                f"{r.recall_2:>8.3f}{r.recall_5:>8.3f}   {delta:<22}{p:>7}")
        for s in group.strategy:
            lines += ["", f"Confusion matrix ({s}, summed over "
                      f"{repeats} repeats, order {labels.tolist()}):",
                      np.array2string(cms[m, s])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--target", type=float, default=1.0,
                        help="fração da classe maioritária (0-1]")
    parser.add_argument("--csv", type=Path, default=None,
                        help="guarda também o resumo em CSV")
    args = parser.parse_args(argv)

    X, y = load_dataset()
    summary, _, cms = run_benchmark(X, y, args.k, args.repeats, args.target)
    report = format_report(summary, cms, args.k, args.repeats, args.target, y)
    print(report, end="")
    stamp = datetime.now().strftime("_%Y%m%d_%H%M%S")
    Path(__file__).with_name(f"smote_results{stamp}.txt").write_text(
        report, encoding="utf-8")
    if args.csv:
        summary.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
