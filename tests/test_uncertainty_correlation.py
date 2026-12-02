from types import SimpleNamespace

import numpy as np
import torch

from adlr_rwm.evaluation import evaluate
from adlr_rwm.models import LOSS_TERMS


def test_evaluate_ranks_uncertainty_and_error_across_windows_at_each_step():
    # Squaring these forecasts ranks their errors from lowest to highest at every step.
    prediction = torch.tensor([[1, 2, 1, 1], [2, 3, 2, 2], [3, 4, 3, 3], [5, 5, 5, 5]], dtype=torch.float32)
    aleatoric = torch.tensor([[1, 9, 2, 1], [1, 8, 2, 2], [4, 5, 2, 3], [7, 2, 2, 4]], dtype=torch.float32)
    epistemic = torch.tensor([[5, 1, 1, 1], [8, 4, 2, 2], [10, 7, 3, 3], [11, 8, 4, torch.inf]])

    def forecast(state, action, steps=None):
        rows = action[:, 0, 0].long()
        mean = prediction[rows, :, None]
        return SimpleNamespace(
            mean=mean,
            aleatoric=aleatoric[rows],
            epistemic=epistemic[rows],
            aleatoric_var=aleatoric[rows, :, None].square(),
            epistemic_var=epistemic[rows, :, None].square(),
        )

    model = SimpleNamespace(
        device="cpu",
        history_horizon=1,
        forecast_horizon=4,
        eval=lambda: None,
        train=lambda: None,
        compute_loss=lambda *args, **kwargs: torch.zeros(len(LOSS_TERMS)),
        forecast=forecast,
    )
    state = torch.zeros(4, 5, 1)
    action = torch.arange(4).reshape(4, 1, 1).expand(-1, 5, 1)
    # Split the windows unevenly to ensure the ranks are computed over the whole evaluation set.
    batches = [(state[:3], action[:3]), (state[3:], action[3:])]
    metrics, curves = evaluate(model, batches, lambda batch: batch, "mse", {"state": 1}, {})
    summaries, _ = evaluate(model, batches, lambda batch: batch, "mse", {"state": 1}, {}, steps=4)

    expected = {"aleatoric": [3 / np.sqrt(10), -1, np.nan, 1], "epistemic": [1, 1, 1, np.nan]}
    for kind, coefficients in expected.items():
        key = f"{kind}_error_spearman"
        np.testing.assert_allclose(curves["all"][key], coefficients, atol=1e-6)
        np.testing.assert_allclose([metrics[f"{key}_step_{step}"] for step in range(1, 5)], coefficients, atol=1e-6)
        assert f"{key}_mean" not in metrics and f"{key}_valid_steps" not in metrics
        np.testing.assert_allclose(summaries[f"{key}_mean"], np.nanmean(coefficients), atol=1e-6)
        assert summaries[f"{key}_valid_steps"] == 3
