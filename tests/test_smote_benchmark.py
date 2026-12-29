"""Testes do oversampling das classes minoritárias. Executar: pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smote_benchmark as sb  # noqa: E402

X, Y = sb.load_dataset()


def _train_fold():
    train_idx, _ = sb.splits(X, Y, repeats=1)[0]
    return X[train_idx], Y[train_idx]


def test_only_minority_classes_grow():
    Xt, yt = _train_fold()
    before = dict(zip(*np.unique(yt, return_counts=True)))
    for kind in ("smote", "borderline", "smotenc"):
        _, ya = sb.MinorityOversampler(kind).fit_resample(Xt, yt)
        after = dict(zip(*np.unique(ya, return_counts=True)))
        for c in before:
            if c in sb.MINORITY_CLASSES:
                assert after[c] == max(before.values())
            else:
                assert after[c] == before[c]


def test_target_fraction():
    Xt, yt = _train_fold()
    goal = sb.minority_targets(yt, target=0.5)
    _, ya = sb.MinorityOversampler("smote", target=0.5).fit_resample(Xt, yt)
    for c, n in goal.items():
        assert np.sum(ya == c) == n


def test_smotenc_keeps_discrete_values():
    Xt, yt = _train_fold()
    Xa, _ = sb.MinorityOversampler("smotenc").fit_resample(Xt, yt)
    for col in sb.DISCRETE_FEATURES:
        assert set(np.unique(Xa[:, col])) <= set(np.unique(Xt[:, col]))


def test_deterministic():
    Xt, yt = _train_fold()
    a = sb.MinorityOversampler("smote").fit_resample(Xt, yt)
    b = sb.MinorityOversampler("smote").fit_resample(Xt, yt)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_validation_is_never_resampled():
    """O sampler só corre em fit(): predict() devolve uma previsão por amostra."""
    train_idx, val_idx = sb.splits(X, Y, repeats=1)[0]
    model = sb.build_model("KNN", "smote").fit(X[train_idx], Y[train_idx])
    assert len(model.predict(X[val_idx])) == len(val_idx)
    assert set(train_idx).isdisjoint(val_idx)


def test_zeroout_matches_original_benchmark():
    """Aplicado ao dataset completo, reproduz zeroout_expansion() do original."""
    import pandas as pd
    import kfold_classifiers_benchmark as kb

    df = pd.read_csv(kb.DATASET_PATH)
    X_df, y_s = df.iloc[:, :-1], df.iloc[:, -1]
    Xe, ye = kb.zeroout_expansion(kb.prepare_dataset((X_df, y_s)))
    expected = Xe.drop(columns=["source_id", "fold_id", "replica_id"])
    Xa, ya = sb.ReplicaAugmenter("zeroout").fit_resample(
        X_df.to_numpy(float), y_s.to_numpy())
    assert np.array_equal(Xa, expected.to_numpy(float))
    assert np.array_equal(ya, ye)


def test_jitter_only_touches_continuous_features():
    Xt, yt = _train_fold()
    Xa, ya = sb.ReplicaAugmenter("jitter").fit_resample(Xt, yt)
    n = len(Xt)
    assert Xa.shape == (3 * n, Xt.shape[1])
    assert np.array_equal(Xa[:n], Xt)                 # originais intactos
    assert np.array_equal(ya, np.tile(yt, 3))         # classe preservada
    disc = list(sb.DISCRETE_FEATURES)
    assert np.array_equal(Xa[n:, disc], np.vstack([Xt, Xt])[:, disc])
    assert not np.array_equal(Xa[n:2 * n], Xt)        # houve perturbação


def test_holm():
    adjusted = sb.holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
