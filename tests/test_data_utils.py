"""Tests for data loading/splitting and utility helpers."""
import numpy as np
import pytest

from src.data import load_data, split_data
from src.utils import (
    evaluate_anomaly_detection,
    get_batch_size,
    normalize_data,
    set_seed,
)


def _toy(n=100, d=4, n_anom=20, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype("float32")
    y = np.zeros(n, dtype="float32")
    y[:n_anom] = 1.0
    return X, y


def test_split_unsupervised_uses_all_data():
    X, y = _toy()
    xtr, xte, ytr, yte = split_data(X, y, train_setting="unsupervised", random_state=0)
    assert len(xtr) == 100
    assert len(xte) == 100


def test_split_semisupervised_holds_out_anomalies():
    """Anomalies must never appear in the training split."""
    X, y = _toy(n=100, n_anom=20)
    xtr, xte, ytr, yte = split_data(X, y, train_setting="semi-supervised", random_state=0)
    assert np.all(ytr == 0), "training split must contain only normals"
    assert len(xtr) == 40, "half of the normals go to training"
    # 80 normals -> 40 train / 40 test, plus all 20 anomalies on the test side.
    assert len(yte) == 60, "remaining normals + all anomalies"
    assert int(np.sum(yte == 1)) == 20


def test_split_is_reproducible():
    X, y = _toy()
    a = split_data(X, y, train_setting="semi-supervised", random_state=3)
    b = split_data(X, y, train_setting="semi-supervised", random_state=3)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_split_invalid_setting_raises():
    X, y = _toy(n=10, d=2, n_anom=0)
    with pytest.raises(ValueError, match="train_setting"):
        split_data(X, y, train_setting="supervised")


def test_load_data_reads_npz(tmp_path):
    X, y = _toy(n=30, d=5, n_anom=5)
    np.savez(tmp_path / "toy.npz", X=X, y=y)
    xr, yr = load_data(str(tmp_path), "toy.npz")
    assert xr.shape == (30, 5)
    assert yr.shape == (30,)


def test_evaluate_metrics_keys_and_range():
    rng = np.random.RandomState(0)
    scores = rng.rand(100)
    labels = np.zeros(100)
    labels[:20] = 1
    res = evaluate_anomaly_detection(scores, labels)
    assert set(res) == {"AP", "PR-AUC", "ROC-AUC"}
    for v in res.values():
        assert 0.0 <= v <= 1.0


def test_evaluate_accepts_torch_tensors():
    """Regression: fit() used to pass torch tensors straight into sklearn."""
    import torch
    torch.manual_seed(0)
    # Perfectly separable scores: anomalies get high values.
    scores = torch.cat([torch.rand(80), torch.rand(20) + 1.0])
    labels = torch.zeros(100)
    labels[80:] = 1.0
    res = evaluate_anomaly_detection(scores, labels)
    assert res["ROC-AUC"] > 0.999
    assert res["AP"] > 0.999


def test_normalize_data_zero_mean_unit_var():
    X = np.random.RandomState(0).randn(200, 6) * 3.0 + 5.0
    Z = normalize_data(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-6)


def test_normalize_fit_on_controls_statistics():
    """fit_on must decide which data the scaler statistics come from."""
    # Scaler fit on the zero column has mean 0, std 0 -> StandardScaler keeps
    # scale_=1, so transforming other data preserves its own offset.
    train = np.zeros((20, 2))
    Z = normalize_data(np.ones((20, 2)) * 100.0, fit_on=train)
    assert np.allclose(Z, 100.0)

    # With a non-constant fit_on, statistics come from fit_on, not from X.
    fit_on = np.arange(20, dtype="float32").reshape(10, 2)
    other = np.full((10, 2), 50.0, dtype="float32")
    Z2 = normalize_data(other, fit_on=fit_on)
    expected = (50.0 - fit_on.mean(axis=0)) / fit_on.std(axis=0)
    assert np.allclose(Z2, expected)


def test_normalize_without_fit_on_uses_X():
    X = np.random.RandomState(0).randn(200, 4) * 2.0 + 3.0
    assert np.allclose(normalize_data(X).mean(), 0, atol=1e-8)


def test_get_batch_size_default_and_requested():
    assert get_batch_size(5000) == 512
    assert get_batch_size(5000, requested_batch_size=64) == 64
    assert get_batch_size(100) == 8
    assert get_batch_size(10_000_000) == 8192


def test_get_batch_size_always_power_of_two():
    for n in [1, 10, 999, 12345, 1_000_000]:
        b = get_batch_size(n)
        assert b & (b - 1) == 0


def test_set_seed_reproducible():
    set_seed(42)
    a = np.random.rand(5)
    set_seed(42)
    b = np.random.rand(5)
    assert np.array_equal(a, b)
