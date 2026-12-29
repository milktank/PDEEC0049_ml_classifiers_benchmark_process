"""Protocolo único para as estratégias de Data Augmentation, dentro de cada fold.

Este módulo não altera kfold_classifiers_benchmark.py: reutiliza o mesmo
dataset, a mesma semente e os mesmos quatro classificadores, e avalia todas
as estratégias com os MESMOS splits e o MESMO teste estatístico. Toda a
geração de dados é aplicada SÓ aos dados de treino de cada fold.

Estratégias comparadas:
    baseline         sem alteração dos dados (igual ao benchmark original)
    balanced         class_weight="balanced" (LR, RF); priors uniformes (GNB);
                     o kNN não tem equivalente e repete o baseline
    zeroout          Zero-out Noise do benchmark original: 2 réplicas de cada
                     amostra de treino, cada uma com uma feature distinta a 0
    jitter           ruído gaussiano: 2 réplicas de cada amostra de treino,
                     com ruído N(0, (0.03*desvio-padrão do treino)^2) só nas
                     features contínuas; as features de configuração ficam fixas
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
com a correção de Nadeau & Bengio (2003) para folds sobrepostos, e os p-valores
de cada modelo são ajustados com o método de Holm (várias estratégias
comparadas com o mesmo baseline).

Execução:
    python smote_benchmark.py                 # 5x10, todas as estratégias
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
# Irradiance, Temperature, Voc, Isc, Vmp, Imp, Fill factor.
CONTINUOUS_FEATURES = (0, 1, 2, 3, 4, 5, 6)
REPLICA_STRATEGIES = ("zeroout", "jitter")
OVERSAMPLING_STRATEGIES = ("smote", "borderline", "smotenc")
STRATEGIES = ("baseline", "balanced") + REPLICA_STRATEGIES \
    + OVERSAMPLING_STRATEGIES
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

    Os vizinhos são procurados com as features normalizadas (média 0,
    desvio-padrão 1, estatísticas do treino), porque sem isso Irradiance
    dominaria a distância. As amostras devolvidas voltam à escala original,
    para que o classificador receba os dados como no benchmark original.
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
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        scaler = StandardScaler().fit(X)
        Xs, ys = self._sampler(y).fit_resample(scaler.transform(X), y)
        Xr = scaler.inverse_transform(Xs)
        # O imbalanced-learn devolve primeiro as amostras originais: repõe-se
        # o valor exato (evita erros de arredondamento da ida e volta).
        n = len(X)
        Xr[:n] = X
        if self.kind == "smotenc":
            # Garante que as features categóricas só têm valores observados.
            for c in self.categorical_features:
                values = np.unique(X[:, c])
                nearest = np.abs(Xr[:, [c]] - values).argmin(axis=1)
                Xr[:, c] = values[nearest]
        return Xr, ys


class ReplicaAugmenter:
    """Cria réplicas perturbadas de TODAS as amostras de treino.

    kind="zeroout": reproduz zeroout_expansion() do benchmark original. Para
        cada amostra escolhem-se n_replicas features distintas e diferentes de
        zero; a réplica r recebe 0 na r-ésima feature escolhida.
    kind="jitter": cada réplica soma ruído gaussiano às features contínuas,
        com desvio-padrão sigma * (desvio-padrão dessa feature no treino).

    As amostras originais mantêm-se; o resultado tem (1 + n_replicas) vezes
    mais linhas, todas com a classe da amostra de origem.
    """

    def __init__(self, kind="zeroout", n_replicas=2, sigma=0.03,
                 continuous_features=CONTINUOUS_FEATURES,
                 random_state=RANDOM_STATE):
        self.kind = kind
        self.n_replicas = n_replicas
        self.sigma = sigma
        self.continuous_features = continuous_features
        self.random_state = random_state

    def get_params(self, deep=True):
        return {
            "kind": self.kind,
            "n_replicas": self.n_replicas,
            "sigma": self.sigma,
            "continuous_features": self.continuous_features,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        replicas = [X]

        if self.kind == "zeroout":
            chosen = []
            for row in X:
                eligible = np.flatnonzero(row != 0)
                if len(eligible) < self.n_replicas:
                    raise ValueError("Features não nulas insuficientes.")
                chosen.append(rng.choice(eligible, size=self.n_replicas,
                                         replace=False))
            chosen = np.asarray(chosen)
            rows = np.arange(len(X))
            for r in range(self.n_replicas):
                Xr = X.copy()
                Xr[rows, chosen[:, r]] = 0.0
                replicas.append(Xr)
        elif self.kind == "jitter":
            cols = list(self.continuous_features)
            scale = self.sigma * X[:, cols].std(axis=0, ddof=1)
            for _ in range(self.n_replicas):
                Xr = X.copy()
                Xr[:, cols] += rng.normal(0.0, scale, size=(len(X), len(cols)))
                replicas.append(Xr)
        else:
            raise ValueError(f"Augmenter desconhecido: {self.kind}")

        return np.vstack(replicas), np.tile(y, self.n_replicas + 1)


def build_model(name, strategy="baseline", target=1.0):
    """Pipeline com a geração de dados no sítio certo para cada estratégia.

    [geração de dados] -> [StandardScaler, só LR e kNN] -> classificador

    É a mesma estrutura do benchmark original: a geração de dados (Zero-out,
    jitter ou SMOTE) recebe os valores físicos do treino, e o StandardScaler
    só existe nos modelos que o original normaliza (LR e kNN), ajustado ao
    treino já expandido. O Pipeline do imbalanced-learn só gera dados em
    fit(); em predict() a validação passa sem alterações.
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

    steps = []
    if strategy in REPLICA_STRATEGIES:
        steps.append(("augment", ReplicaAugmenter(strategy)))
    if strategy in OVERSAMPLING_STRATEGIES:
        steps.append(("oversample", MinorityOversampler(strategy, target)))
    if name in ("Logistic Regression", "KNN"):
        steps.append(("scaler", StandardScaler()))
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


def holm(pvalues):
    """Ajuste de Holm-Bonferroni para várias comparações com o baseline."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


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
    summary = pd.DataFrame(rows)

    # Holm dentro de cada modelo, sobre as estratégias diferentes do baseline.
    summary["p_holm"] = np.nan
    for m in models:
        mask = (summary.model == m) & (summary.strategy != "baseline")
        summary.loc[mask, "p_holm"] = holm(summary.loc[mask, "p_macro_f1"])
    return summary, per_fold, cms


def format_report(summary, cms, k, repeats, target, y):
    labels = np.unique(y)
    lines = [
        "PHOTOVOLTAIC FAULT DETECTION - DATA AUGMENTATION (COMMON PROTOCOL)",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "=" * 72,
        f"Samples: {len(y)} | class counts: "
        + ", ".join(f"{c}={int(np.sum(y == c))}" for c in labels),
        f"Validation: RepeatedStratifiedKFold k={k} x {repeats} repeats "
        f"(same splits for every strategy)",
        f"SMOTE variants: classes {list(MINORITY_CLASSES)} -> "
        f"{target:.0%} of the majority class of each training fold",
        "Zero-out / jitter: 2 replicas of every training sample "
        "(jitter sigma = 3% of the training std, continuous features only)",
        f"Random state: {RANDOM_STATE}",
        "",
        "dF1 = paired difference in Macro F1 vs baseline, with 95% CI and",
        "p-value of the corrected resampled t-test (Nadeau & Bengio, 2003);",
        "p_Holm = p-value adjusted with Holm across the strategies of a model.",
    ]
    for m, group in summary.groupby("model", sort=False):
        lines += ["", "=" * 72, m, "=" * 72,
                  f"{'strategy':<11}{'MacroF1':>9}{'BalAcc':>9}"
                  f"{'Rec2':>8}{'Rec5':>8}   {'dF1 [95% CI]':<17}{'p':>7}"
                  f"{'p_Holm':>8}"]
        for _, r in group.iterrows():
            if r.strategy == "baseline":
                delta, p, ph = "-", "", ""
            else:
                delta = (f"{r.d_macro_f1:+.3f} ±{r.d_macro_f1_ci:.3f}")
                p = f"{r.p_macro_f1:.3f}"
                ph = f"{r.p_holm:.3f}"
            lines.append(
                f"{r.strategy:<11}{r.macro_f1:>9.3f}{r.bal_acc:>9.3f}"
                f"{r.recall_2:>8.3f}{r.recall_5:>8.3f}   {delta:<17}{p:>7}"
                f"{ph:>8}")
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
