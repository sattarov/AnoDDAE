"""Tests for the DDAE model: determinism, scoring, and training."""
import numpy as np
import pytest
import torch

from src.model import DDAE


def _synthetic(n=200, d=6, seed=0):
    """Two Gaussian blobs so anomalies are genuinely separable."""
    rng = np.random.RandomState(seed)
    X = np.vstack([rng.randn(int(n * 0.8), d), rng.randn(int(n * 0.2), d) + 2.0])
    y = np.concatenate([np.zeros(int(n * 0.8)), np.ones(int(n * 0.2))])
    return X.astype("float32"), y.astype("float32")


def _model(**kw):
    defaults = dict(
        input_dim=6, hidden_dim=[16, 16], num_timesteps=5,
        epochs=3, batch_size=32, seed=7, eval_epochs=2,
    )
    defaults.update(kw)
    return DDAE(**defaults)


def _fit_model(X, **kw):
    """Build a DDAE whose input_dim matches the data, then fit it."""
    m = _model(input_dim=X.shape[1], **kw)
    m.fit(torch.tensor(X))
    return m


def test_predict_is_deterministic_with_noise_seed():
    X, y = _synthetic()
    xt = torch.tensor(X)
    m = _model()
    m.fit(xt)
    a = m.predict(xt, noise_seed=1)
    b = m.predict(xt, noise_seed=1)
    assert np.allclose(a, b), "predict() must be deterministic for a fixed noise seed"


def test_predict_returns_numpy_array():
    X, _ = _synthetic()
    m = _model()
    m.fit(torch.tensor(X))
    scores = m.predict(torch.tensor(X), noise_seed=3)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (X.shape[0],)
    assert np.all(scores >= 0)


def test_predict_averages_over_noise_samples():
    """num_noise_samples accumulates independent noise draws across timesteps."""
    X, _ = _synthetic(n=200)
    xt = torch.tensor(X)
    m = _fit_model(X)
    one = m.predict(xt, noise_seed=5, num_noise_samples=1)
    many = m.predict(xt, noise_seed=5, num_noise_samples=3)
    assert many.shape == one.shape == (X.shape[0],)
    assert np.all(many > 0)
    assert np.all(one > 0)
    # Three accumulated error terms exceed a single term on average.
    assert many.mean() > one.mean()


def test_scores_separate_anomalies():
    """The model should assign higher scores to anomalies than to normal points."""
    X, y = _synthetic(n=300, d=8, seed=1)
    m = _fit_model(X, epochs=15, num_timesteps=8)
    scores = m.predict(torch.tensor(X), noise_seed=11)
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_fit_runs_without_test_data():
    """fit() must work unsupervised, with x_test/y_test omitted."""
    X, _ = _synthetic()
    m = _model(eval_epochs=None)
    assert m.eval_epochs == m.epochs, "eval_epochs defaults to epochs when unset"
    m.fit(torch.tensor(X))  # must not raise


def test_fit_skips_eval_without_labels():
    """Without x_test/y_test, fit() should train but not evaluate."""
    X, _ = _synthetic(n=60)
    m = _model(eval_epochs=2)
    m.fit(torch.tensor(X), x_test=None, y_train=None, y_test=None)


def test_seed_makes_training_reproducible():
    X, _ = _synthetic(n=120, seed=2)
    xt = torch.tensor(X)
    m1 = _model(seed=42)
    m1.fit(xt)
    s1 = m1.predict(xt, noise_seed=9)
    m2 = _model(seed=42)
    m2.fit(xt)
    s2 = m2.predict(xt, noise_seed=9)
    assert np.allclose(s1, s2), "same seed must give identical training + scores"


def test_score_batch_size_configurable():
    X, _ = _synthetic(n=40)
    xt = torch.tensor(X)
    m = _model(score_batch_size=10)
    m.fit(xt)
    a = m.predict(xt, noise_seed=1)
    m2 = _model(score_batch_size=1000)
    m2.fit(xt)
    b = m2.predict(xt, noise_seed=1)
    # Batching must not change the result.
    assert np.allclose(a, b)


def test_denoiser_shapes():
    m = _model(input_dim=7, time_emb_dim=4)
    x = torch.randn(3, 7)
    t = torch.tensor([1.0, 2.0, 3.0])
    out = m.denoiser(x, t)
    assert out.shape == (3, 7)


def test_denoiser_without_time_embedding():
    m = _model(input_dim=5, time_emb_dim=0)
    out = m.denoiser(torch.randn(2, 5), torch.tensor([1.0, 2.0]))
    assert out.shape == (2, 5)


def test_invalid_time_emb_type_raises():
    with pytest.raises(ValueError, match="Invalid time_embedding"):
        DDAE(input_dim=4, time_emb_type="bogus")
