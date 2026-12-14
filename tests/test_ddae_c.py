"""Tests for DDAE-C model variant."""
import numpy as np
import pytest
import torch

from src.model_ddae_c import DDAE_C


def _synthetic(n=200, d=6, seed=0):
    """Two Gaussian blobs so anomalies are genuinely separable."""
    rng = np.random.RandomState(seed)
    X = np.vstack([rng.randn(int(n * 0.8), d), rng.randn(int(n * 0.2), d) + 2.0])
    y = np.concatenate([np.zeros(int(n * 0.8)), np.ones(int(n * 0.2))])
    return X.astype("float32"), y.astype("float32")


def _model_ddae_c(**kw):
    """Build a DDAE_C whose input_dim matches the data, then fit it."""
    defaults = dict(
        input_dim=6, hidden_dim=[16, 16], emb_dim=16, emb_hidden=[16, 16],
        num_timesteps=5, epochs=3, batch_size=32, seed=7, eval_epochs=2,
        contrastive_weight=1.0, margin_base=10.0,
    )
    defaults.update(kw)
    return DDAE_C(**defaults)


def _fit_ddae_c(X, **kw):
    """Build a DDAE_C whose input_dim matches the data, then fit it."""
    m = _model_ddae_c(input_dim=X.shape[1], **kw)
    m.fit(torch.tensor(X))
    return m


def test_ddae_c_predict_is_deterministic():
    """DDAE_C predict() should be deterministic for a fixed noise seed."""
    X, y = _synthetic()
    xt = torch.tensor(X)
    m = _model_ddae_c()
    m.fit(xt)
    a = m.predict(xt, noise_seed=1)
    b = m.predict(xt, noise_seed=1)
    assert np.allclose(a, b), "predict() must be deterministic for a fixed noise seed"


def test_ddae_c_returns_numpy_array():
    """DDAE_C should return numpy array with correct shape and non-negative scores."""
    X, _ = _synthetic()
    m = _model_ddae_c()
    m.fit(torch.tensor(X))
    scores = m.predict(torch.tensor(X), noise_seed=3)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (X.shape[0],)
    assert np.all(scores >= 0)


def test_ddae_c_averages_over_noise_samples():
    """num_noise_samples accumulates independent noise draws."""
    X, _ = _synthetic(n=200)
    xt = torch.tensor(X)
    m = _fit_ddae_c(X)
    one = m.predict(xt, noise_seed=5, num_noise_samples=1)
    many = m.predict(xt, noise_seed=5, num_noise_samples=3)
    assert many.shape == one.shape == (X.shape[0],)
    assert np.all(many > 0)
    assert np.all(one > 0)
    # Three accumulated error terms exceed a single term on average.
    assert many.mean() > one.mean()


def test_ddae_c_scores_separate_anomalies():
    """DDAE-C should assign higher scores to anomalies than to normal points."""
    X, y = _synthetic(n=300, d=8, seed=1)
    m = _fit_ddae_c(X, epochs=15, num_timesteps=8)
    scores = m.predict(torch.tensor(X), noise_seed=11)
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_ddae_c_fit_runs_without_test_data():
    """fit() must work unsupervised, with x_test/y_test omitted."""
    X, _ = _synthetic()
    m = _model_ddae_c(eval_epochs=None)
    assert m.eval_epochs == m.epochs, "eval_epochs defaults to epochs when unset"
    m.fit(torch.tensor(X))  # must not raise


def test_ddae_c_contrastive_loss_shape():
    """Contrastive loss should return a scalar."""
    m = _model_ddae_c(input_dim=7, emb_dim=16)
    emb_x0 = torch.randn(3, 16)
    emb_xt = torch.randn(3, 16)
    t = torch.tensor([1, 2, 3])
    loss = m.contrastive_loss(emb_x0, emb_xt, t)
    assert loss.shape == () or loss.dim() == 0
    assert loss.item() >= 0


def test_ddae_c_has_encoder():
    """DDAE-C should have both denoiser and encoder."""
    m = _model_ddae_c(input_dim=7, emb_dim=16)
    assert hasattr(m, 'denoiser')
    assert hasattr(m, 'encoder')
    assert m.encoder is not None


def test_ddae_c_seed_makes_training_reproducible():
    """Same seed must give identical training + scores."""
    X, _ = _synthetic(n=120, seed=2)
    xt = torch.tensor(X)
    m1 = _model_ddae_c(seed=42)
    m1.fit(xt)
    s1 = m1.predict(xt, noise_seed=9)
    m2 = _model_ddae_c(seed=42)
    m2.fit(xt)
    s2 = m2.predict(xt, noise_seed=9)
    assert np.allclose(s1, s2), "same seed must give identical training + scores"
