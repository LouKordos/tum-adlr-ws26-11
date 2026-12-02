from math import inf, log, nan

import numpy as np
import pytest

from adlr_rwm.evaluation import plots


@pytest.fixture
def relative_density_chart(monkeypatch):
    # Inspect the figure before the W&B upload wrapper serializes it.
    monkeypatch.setattr(plots.wandb, "Plotly", lambda figure: figure)
    return plots.relative_predictive_density_over_forecast_steps


def test_relative_predictive_density_uses_baseline_and_state_dimension(relative_density_chart):
    baseline, state_dim = -80.0, 31
    nll = [baseline, baseline + state_dim * log(2), baseline - state_dim * log(1.25)]

    for offset in (0, 1000):
        chart = relative_density_chart([value + offset for value in nll], state_dim, 10, "test windows")
        assert chart.data[0].x == (1, 2, 3)
        assert chart.data[0].y == pytest.approx((100, 50, 125))


def test_relative_predictive_density_keeps_gaps_and_underflow_visible(relative_density_chart):
    with np.errstate(all="raise"):
        chart = relative_density_chart([0, nan, inf, -inf, -1e8, 1e8], 31, 10, "test windows")
        assert chart.data[0].y == (100.0, None, None, None, None, 0.0)
        for baseline in (nan, inf, -inf):
            chart = relative_density_chart([baseline, 0], 31, 10, "test windows")
            assert chart.data[0].y == (None, None)
