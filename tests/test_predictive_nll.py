from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from adlr_rwm.evaluation import evaluate_sampled, metrics
from adlr_rwm.models import SystemDynamicsEnsemble


@pytest.mark.parametrize("predict_std", [True, False])
def test_sampled_predictive_nll_scores_the_mixture_of_joint_states(monkeypatch, predict_std):
    configs = Path(__file__).resolve().parents[1] / "src" / "adlr_rwm" / "configs"
    with initialize_config_dir(config_dir=str(configs)):
        cfg = compose(
            config_name="config",
            overrides=[
                "device=cpu",
                "+world_model.state_dim=2",
                "+world_model.action_dim=1",
                "world_model.ensemble_size=2",
                "world_model.history_horizon=1",
                "world_model.forecast_horizon=2",
                "world_model.base.hidden_size=4",
                "world_model.base.num_layers=1",
                "world_model.state_head.logstd.hidden_dims=[4]"
                if predict_std
                else "world_model.state_head.logstd=null",
            ],
        )
    model = SystemDynamicsEnsemble(cfg.world_model)
    offsets = torch.tensor([[-2.0, 1.0], [1.5, -0.5]])
    scales = torch.tensor([[0.15, 0.2], [0.9, 0.4]])
    if not predict_std:
        scales.zero_()

    def transition(state, action):
        center = 0.6 * state[:, -1] + action[:, -1]
        return center[None] + offsets[:, None], scales[:, None].expand(-1, len(state), -1)

    monkeypatch.setattr(model, "_state_head_outputs", transition)
    state = torch.tensor([[[0.2, 0.4], [-1.78, 1.34], [-0.5, 1.2]], [[-0.7, 0.1], [1.5, -0.6], [40.0, -60.0]]])
    action = torch.tensor([[[0.0], [0.1], [-0.3]], [[0.0], [0.2], [0.5]]])
    particles = 6
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        forecast = model.sample_forecast(state, action, particles, score_targets=True)
        extra = model.sample_forecast(state[-1:], action[-1:], particles, score_targets=True)
        torch.manual_seed(0)
        ordinary = model.sample_forecast(state[:, :1], action, particles)
    assert type(forecast) is type(ordinary)
    assert ordinary.predictive_nll is None
    torch.testing.assert_close(forecast.particles, ordinary.particles, rtol=0, atol=0)
    nll = forecast.predictive_nll

    # Force chunks of two and one windows. Each window must count equally in the reported score.
    monkeypatch.setattr(metrics, "MAX_PARTICLE_ROWS", 2 * particles)
    state_with_extra = torch.cat([state, state[-1:]])
    action_with_extra = torch.cat([action, action[-1:]])
    sampled, curves = evaluate_sampled(
        model, state_with_extra, action_with_extra, lambda batch: (batch["state"], batch["action"]), particles, {}
    )
    assert "coverage_1sigma" in sampled
    if not predict_std:
        assert nll is None
        assert "predictive_nll" not in sampled and "predictive_nll" not in curves["all"]
        return

    history = torch.stack([state[:, None, 0].expand(-1, particles, -1), forecast.particles[:, :, 0]], dim=2)
    means = 0.6 * history + action[:, None, 1:] + offsets[forecast.head][None, :, None]
    mixture = MixtureSameFamily(
        Categorical(probs=torch.ones(particles)),
        Independent(Normal(means.transpose(1, 2).double(), scales[forecast.head].double()), 1),
    )
    assert nll is not None and extra.predictive_nll is not None
    torch.testing.assert_close(nll, -mixture.log_prob(state[:, 1:]))
    expected_curve = torch.cat([nll, extra.predictive_nll]).mean(dim=0)
    assert curves["all"]["predictive_nll"] == pytest.approx(expected_curve.tolist())
    assert sampled["predictive_nll"] == pytest.approx(expected_curve.mean().item())
    assert nll[0, 0] < 0  # density above one
    assert nll[1, 1] > 1000  # a direct density average would underflow

    scales.mul_(1e-22)
    with torch.no_grad():
        narrow_nll = model.sample_forecast(state, action, particles, steps=1, score_targets=True).predictive_nll
    assert narrow_nll is not None
    assert torch.isfinite(narrow_nll).all() and narrow_nll[1, 0] > torch.finfo(torch.float32).max
