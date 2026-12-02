from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from adlr_rwm.data import RWMDataset
from adlr_rwm.evaluation import evaluate, evaluate_sampled
from adlr_rwm.evaluation import metrics as evaluation_metrics


@pytest.mark.parametrize("preload", [True, False])
def test_long_window_view_preserves_stride_split_and_episode_boundaries(tmp_path, preload):
    recording = tmp_path / "episodes.hdf5"
    with h5py.File(recording, "w") as handle:
        for i, length in enumerate((5, 9, 12)):
            rows = np.arange(length, dtype=np.float32)[:, None] + 100 * i
            episode = handle.create_group(f"data/demo_{i}")
            episode["state"] = rows
            episode["actions"] = rows + 1
    dataset = RWMDataset(
        recording,
        history_horizon=2,
        forecast_horizon=2,
        stride=2,
        state_fields=("state",),
        included_episodes={"episodes.hdf5:demo_0", "episodes.hdf5:demo_1"},
        preload=preload,
    )

    dataset[0]  # Open the source handle in lazy mode before copying the dataset.
    view = dataset.with_forecast_horizon(5)
    assert view._preloaded is dataset._preloaded
    assert [view.window_location(idx) for idx in range(len(view))] == [("demo_1", 0), ("demo_1", 2)]
    torch.testing.assert_close(view[1]["state"][:, 0], torch.arange(102, 109, dtype=torch.float32))
    torch.testing.assert_close(view[1]["action"], view[1]["state"] + 1)
    view.close()
    assert dataset[0]["state"].shape[0] == 4
    assert len(dataset.with_forecast_horizon(8)) == 0
    with pytest.raises(ValueError):
        dataset.with_forecast_horizon(1)


def test_explicit_forecast_length_uses_real_targets_and_reduces_particle_chunks(monkeypatch):
    calls = []

    def forecast(state, action, steps):
        assert steps == 4
        mean = torch.zeros_like(state[:, 1 : 1 + steps])
        var = torch.ones_like(mean)
        return SimpleNamespace(
            mean=mean, var=var, aleatoric_var=var, epistemic_var=var, aleatoric=var[..., 0], epistemic=var[..., 0]
        )

    def sample_forecast(state, action, num_particles, *, steps, score_targets):
        assert score_targets
        calls.append((len(state), num_particles, steps))
        result = forecast(state, action, steps)
        result.predictive_nll = state[:, 1 : 1 + steps, 0]
        return result

    model = SimpleNamespace(
        device="cpu",
        history_horizon=1,
        forecast_horizon=2,
        eval=lambda: None,
        train=lambda: None,
        forecast=forecast,
        sample_forecast=sample_forecast,
    )
    state = torch.tensor([[[9.0], [1.0], [2.0], [3.0], [4.0], [100.0]]]).repeat(5, 1, 1)
    action = torch.zeros_like(state)

    def normalize(batch):
        return batch["state"], batch["action"]

    metrics, curves = evaluate(model, [{"state": state, "action": action}], normalize, "mse", {}, {}, steps=4)
    assert "loss" not in metrics
    assert curves["all"]["mse"] == [1, 4, 9, 16]

    monkeypatch.setattr(evaluation_metrics, "MAX_PARTICLE_ROWS", 16)
    metrics, curves = evaluate_sampled(model, state, action, normalize, 4, {}, steps=4)
    assert calls == [(2, 4, 4), (2, 4, 4), (1, 4, 4)]
    assert curves["all"]["mse"] == [1, 4, 9, 16]
    assert curves["all"]["predictive_nll"] == [1, 2, 3, 4]
    assert metrics["predictive_nll"] == 2.5
