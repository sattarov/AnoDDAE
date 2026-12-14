"""Tests for the diffusion noise schedules."""
import numpy as np
import pytest
import torch

from src.model import DiffusionScheduler

SCHEDULES = ["linear", "quadratic", "cosine", "sigmoid", "exponential"]


def _scheduler(name, t=20, **kw):
    return DiffusionScheduler(num_timesteps=t, device=torch.device("cpu"), scheduler=name, **kw)


@pytest.mark.parametrize("name", SCHEDULES)
def test_schedule_returns_betas(name):
    """Every schedule must return betas, since __init__ computes alpha = 1 - beta."""
    s = _scheduler(name)
    assert s.beta.shape == (20,)
    assert torch.all(s.beta > 0) and torch.all(s.beta <= 1.0)


@pytest.mark.parametrize("name", SCHEDULES)
def test_alpha_bar_is_monotonically_decreasing(name):
    """alpha_bar must decrease toward 0; a collapse would invalidate scoring."""
    s = _scheduler(name)
    ab = s.alpha_bar.numpy()
    assert np.all(np.diff(ab) < 0), f"{name}: alpha_bar not decreasing"
    assert ab[0] > 0.5, f"{name}: alpha_bar[0] too small"
    assert ab.min() > 0, f"{name}: alpha_bar collapsed to <= 0"


def test_cosine_schedule_is_not_degenerate():
    """Regression test: cosine previously returned alpha_bar instead of betas,
    which collapsed alpha_bar to ~0 and reduced scoring to distance-to-centroid."""
    s = _scheduler("cosine", t=50)
    ab = s.alpha_bar.numpy()
    assert ab.min() < 1e-3, "cosine should approach pure noise at the end"
    assert ab[0] > 0.9, "cosine should start nearly noise-free"
    # betas must rise, not fall
    assert s.beta.numpy()[-1] > s.beta.numpy()[0]


def test_linear_matches_linspace():
    s = _scheduler("linear", t=10, beta_start=1e-4, beta_end=0.02)
    expected = torch.linspace(1e-4, 0.02, 10)
    assert torch.allclose(s.beta, expected)


def test_invalid_scheduler_raises():
    with pytest.raises(ValueError, match="Invalid scheduler"):
        _scheduler("not-a-schedule")


def test_q_sample_shapes():
    s = _scheduler("linear", t=20)
    x0 = torch.ones(4, 3)
    t = torch.tensor([0, 5, 10, 19])
    xt, noise = s.q_sample(x0, t)
    assert xt.shape == (4, 3)
    assert noise.shape == (4, 3)
    # alpha_bar is never exactly 1, so even the earliest step carries a little
    # noise. Training and inference both start at t=1, so this is harmless.
    assert s.alpha_bar[0] < 1.0
    # Later steps must be noisier than the earliest step.
    assert (xt[3] - x0[3]).abs().mean() > (xt[0] - x0[0]).abs().mean()


def test_q_sample_t_index_out_of_range():
    s = _scheduler("linear", t=5)
    with pytest.raises((IndexError, RuntimeError)):
        s.q_sample(torch.ones(2, 2), torch.tensor([5]))
