import numpy as np
import pytest
import torch

from experiments.space.checks import check
from experiments.space.plant import TRUE, episodes, forks, identify, output
from experiments.space.score import H, fit_head, physics, score
from koopman_svd import NeuralKoopmanSVD


def test_free_base_mechanics():
    for value in check().values():
        assert value < 1e-6


def test_interventions_and_reconstruction():
    rng = np.random.default_rng(278)
    paths = episodes(rng, [0.25, 0.75], 4)
    np.testing.assert_allclose(identify(paths)[1], TRUE, atol=0.003)
    x, u, m = forks(rng, paths)
    np.testing.assert_allclose(
        x[:, 0], np.repeat(paths[0][:, ::40][:, :6].reshape(-1, 20), 5, 0), atol=1e-12
    )
    np.testing.assert_allclose(u[1::5, 0, 0] - u[2::5, 0, 0], 0.8)
    np.testing.assert_allclose(u[1::5, 5:], u[2::5, 5:])
    y = output(x[:, H])
    assert score(y, y)["action_mm"] == 0
    assert score(y, physics(TRUE)(x[:, 0], u, m))["mm"][2] < 0.05
    pred, meta = fit_head(paths, (x, u, m))
    assert meta["dim"] == 25
    assert np.isfinite(pred(x[:, 0], u, m)).all()


def test_matched_action_score_cancels_shared_bias():
    y = np.zeros((30, 4, 4))
    p = y.copy()
    p[..., 0] += 0.15
    s = score(y, p)
    assert s["action_mm"] == 0
    assert s["mm"][2] == pytest.approx(150.0)


def test_lag_two_centered_direction_disappears():
    transition = np.array([[0.5, 0.5, 0], [1 / 6, 1 / 6, 2 / 3], [1 / 3] * 3])
    U, s, Vh = np.linalg.svd(transition)
    np.testing.assert_allclose(s, [1, 1 / np.sqrt(3), 0], atol=1e-12)
    composed = (U * s) @ (Vh @ U) @ (s[:, None] * Vh)
    np.testing.assert_allclose(composed, np.ones((3, 3)) / 3)
    assert not np.allclose((U * s**2) @ Vh, composed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_without_explicit_index(tmp_path):
    a = np.random.default_rng(0).normal(size=(256, 3))
    model = NeuralKoopmanSVD(3, 4, device="cuda").fit(a, a * 0.8, steps=3)
    model.save(tmp_path / "gpu.pt")
    restored = NeuralKoopmanSVD.load(tmp_path / "gpu.pt", device="cpu")
    np.testing.assert_allclose(model.predict(a), restored.predict(a), atol=1e-8)
