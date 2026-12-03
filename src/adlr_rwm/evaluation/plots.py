"""Figures and wandb charts of world model forecasts."""

from math import isfinite

import numpy as np
import torch
import wandb
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plotly import graph_objects as go

from .metrics import GAUSSIAN_COVERAGE, fixed_rng, relative_mse

# Rollout plot scenarios, from the object's linear speed in m/s
STILL_SPEED = 0.02  # below: the object rests
MOVING_SPEED = 0.2  # above: the object clearly moves
IMPACT_QUANTILE = 0.97  # impact: the 3% of windows with the largest one-step velocity change in the forecast


def pick_rollout_scenarios(
    state, action, field_slices: dict[str, slice], num_windows: int, history_horizon: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Fixed scenario windows for evaluation or plotting, up to num_windows each."""
    return {
        scenario: (state[chosen], action[chosen])
        for scenario, chosen in rollout_scenario_indices(state, field_slices, num_windows, history_horizon).items()
    }


def rollout_scenario_indices(
    state, field_slices: dict[str, slice], num_windows: int, history_horizon: int, *, include_fast_descent: bool = False
) -> dict[str, torch.Tensor]:
    """Indices in the scenario pool, shared by evaluation, rollout plots and videos.

    Drawn at random (fixed seed) from the windows that qualify for a scenario, not the most extreme ones, so they are
    typical for it. state: a pool of raw (unnormalized) windows [windows, H + F, dim], e.g. random val windows.
    lift_off: the object is still throughout the history and moves in the forecast (grasped, then lifted).
    in_motion: the object already moves at the last history step, so the history contains the dynamics.
    impact: the largest jumps of the object velocity in the forecast (landing, bouncing): the rare large errors.
    fast_descent: an optional RL scenario where the object descends rapidly and clearly loses height.
    random: any window. Mostly a still object, like most of the data and so the average metrics.
    A scenario without qualifying windows is left out.
    """
    H = history_horizon
    qualifies = {}
    if "object_root_velocity" in field_slices:
        velocity = state[..., field_slices["object_root_velocity"]]  # linear (m/s) and angular (rad/s)
        speed = velocity[..., :3].norm(dim=-1)  # [windows, H + F]
        jump = velocity[:, H - 1 :].diff(dim=1).norm(dim=-1).amax(dim=1)  # largest one-step change
        qualifies = {
            "lift_off": (speed[:, :H].amax(dim=1) < STILL_SPEED) & (speed[:, H:].amax(dim=1) > MOVING_SPEED),
            "in_motion": speed[:, H - 1] > MOVING_SPEED,
            "impact": jump >= jump.quantile(IMPACT_QUANTILE),
        }
        if include_fast_descent and "object_root_pose" in field_slices:
            height = state[..., field_slices["object_root_pose"]][..., 2]
            fall = height[:, H - 1] - height[:, H:].amin(dim=1)
            qualifies["fast_descent"] = (fall >= 0.05) & (velocity[:, H:, 2].amin(dim=1) < -0.5)
    qualifies["random"] = torch.ones(len(state), dtype=torch.bool)
    generator = torch.Generator().manual_seed(0)
    picked = {}
    for scenario, mask in qualifies.items():
        candidates = mask.nonzero().squeeze(1)
        if len(candidates):
            picked[scenario] = candidates[torch.randperm(len(candidates), generator=generator)[:num_windows]]
    return picked


@torch.no_grad()
def rollout_figure(
    model, state, action, normalize, stats, field_slices: dict[str, slice], dims, num_particles, num_trajectories, dpi
):
    """Ground truth vs Monte Carlo forecast (sample_forecast), one row per window, one column per dim.

    Prediction: particle mean. Bands: ±1σ/±2σ of the particles, so they include the uncertainty propagated over the
    rollout. Also num_trajectories randomly drawn particles. With a fixed seed, so the same random numbers at every
    evaluation: changes between evaluations come from the model.
    state/action: raw windows [windows, H + F, dim]. dims: (state field, index within the field, axis label).
    Plotted in physical units, 4 x 2.4 inches per panel at dpi pixels per inch. A plain Figure (not pyplot), so
    nothing has to be closed and no backend is needed.
    """
    model.eval()
    H = model.history_horizon
    F = state.shape[1] - H
    with fixed_rng(model.device):
        forecast = model.sample_forecast(*normalize({"state": state, "action": action}), num_particles, steps=F)
        drawn = torch.stack([torch.randperm(num_particles)[:num_trajectories] for _ in range(len(state))])
    model.train()
    state_mean, state_std = stats["state"]
    mean = (forecast.mean * state_std + state_mean).cpu().numpy()
    std = (forecast.var.sqrt() * state_std).cpu().numpy()
    particles = forecast.particles[torch.arange(len(state))[:, None], drawn.to(forecast.particles.device)]
    particles = (particles * state_std + state_mean).cpu().numpy()  # [windows, num_trajectories, F, state_dim]
    state = state.cpu().numpy()

    t_history, t_forecast = np.arange(-H + 1, 1), np.arange(0, F + 1)  # step 0: last history step
    fig = Figure(figsize=(4 * len(dims), 2.4 * len(state)), dpi=dpi, layout="constrained")
    axes = fig.subplots(len(state), len(dims), squeeze=False)
    for row in range(len(state)):
        for col, (field, index, label) in enumerate(dims):
            d = field_slices[field].start + index
            ax = axes[row, col]
            last = state[row, H - 1, d]  # the forecast starts from the last history state, with zero uncertainty
            mu, sigma = np.r_[last, mean[row, :, d]], np.r_[0.0, std[row, :, d]]
            ax.fill_between(t_forecast, mu - 2 * sigma, mu + 2 * sigma, color="tab:blue", alpha=0.15, lw=0, label="±2σ")
            ax.fill_between(t_forecast, mu - sigma, mu + sigma, color="tab:blue", alpha=0.3, lw=0, label="±1σ")
            for j in range(num_trajectories):
                legend = f"{num_trajectories} of {num_particles} particles" if j == 0 else None
                trajectory = np.r_[last, particles[row, j, :, d]]
                ax.plot(t_forecast, trajectory, color="tab:orange", lw=0.6, alpha=0.8, label=legend)
            ax.plot(t_history, state[row, :H, d], color="0.6", lw=1.2, label="history")
            ax.plot(t_forecast, state[row, H - 1 :, d], color="black", lw=1.2, label="ground truth")
            ax.plot(t_forecast, mu, color="tab:blue", lw=1.2, label="particle mean")
            ax.axvline(0, color="0.8", lw=0.8, zorder=0)
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.set_title(label, fontsize=9)
            if row == len(state) - 1:
                ax.set_xlabel("step (0 = last history step)", fontsize=8)
    axes[0, 0].legend(fontsize=6, loc="best")
    return fig


def figure_to_array(fig: Figure) -> np.ndarray:
    """RGBA pixels of a figure, for wandb.Image: wandb 0.31 fails on Figure objects unless pyplot was imported."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())


def _horizon_chart(series: dict[str, list[float]], title: str, ylabel: str, *, log_scale: bool = False) -> wandb.Plotly:
    """Share the figure styling across horizon charts and return interactive W&B media.

    The figure's title appears inside the chart. The key passed to `run.log` sets the W&B section and panel name.
    """
    horizon = list(range(1, len(next(iter(series.values()))) + 1))
    mode = "lines" if len(horizon) > 1 else "markers"
    figure = go.Figure()
    for index, (name, values) in enumerate(series.items()):
        # A golden-angle hue separates neighboring traces and keeps existing colors as the history grows.
        hue = index * 137.507764 % 360
        lightness = (44, 53, 34)[index // 128 % 3]
        saturation = (70, 55, 82)[index // 384 % 3]
        color = f"hsl({hue:.4f}, {saturation}%, {lightness}%)"
        y = [value if isfinite(value) else None for value in values]  # W&B's Plotly JSON needs nulls for gaps
        # Mark valid points next to gaps, where the line alone may have no segment to draw.
        trace_mode = "lines+markers" if None in y else mode
        figure.add_scatter(x=horizon, y=y, name=name, mode=trace_mode, line_color=color, marker_color=color)
    # A linear scale keeps exact zero errors visible.
    yscale = (
        "log"
        if log_scale and all(value > 0 for values in series.values() for value in values if isfinite(value))
        else "linear"
    )
    figure.update_layout(template="plotly_white", title=title, xaxis_title="Forecast step", yaxis_title=ylabel)
    figure.update_yaxes(type=yscale)
    return wandb.Plotly(figure)


def _state_label(group: str) -> str:
    return "All states" if group == "all" else group.replace("_", " ")


def mse_over_forecast_steps(history: list[tuple[int, dict[str, list[float]]]]) -> dict[str, wandb.Plotly]:
    """MSE for every evaluation so far, averaged over the components of each named state field."""
    return {
        f"forecast_mse_over_horizon/{'all_states' if group == 'all' else group}": _horizon_chart(
            {f"Step {step:,}": curves[group] for step, curves in history},
            f"MSE over the forecast horizon · {_state_label(group)}",
            "MSE (normalized states)",
            log_scale=True,
        )
        for group in history[-1][1]
    }


def mse_growth_over_forecast_steps(curves: dict[str, dict[str, list[float]]], step: int) -> dict[str, wandb.Plotly]:
    """Compare how quickly forecast error changes from its first-step value across state fields."""
    series = {}
    for group, curve in curves.items():
        growth = relative_mse(curve["mse"])
        if growth is not None:
            series[_state_label(group)] = growth
    if not series:
        return {}
    return {
        "mse_growth_over_horizon/growth_curves": _horizon_chart(
            series, f"MSE growth by state field · Step {step:,}", "MSE ÷ step-1 MSE"
        )
    }


def mse_and_variance_over_forecast_steps(
    curves: dict[str, dict[str, list[float]]], step: int, source: str
) -> dict[str, wandb.Plotly]:
    """Compare MSE and variance from the same validation forecast, with one panel per state field."""
    return {
        f"forecast_calibration_over_horizon/{'mse_vs_variance' if group == 'all' else group}": _horizon_chart(
            {
                "MSE": curve["mse"],
                "Predicted variance": curve["variance"],
                "Aleatoric variance": curve["aleatoric_var"],
                "Epistemic variance": curve["epistemic_var"],
            },
            f"MSE vs variance · {_state_label(group)} · Step {step:,} ({source})",
            "MSE or variance (normalized states)",
        )
        for group, curve in curves.items()
    }


def coverage_over_forecast_steps(
    curves: dict[str, dict[str, list[float]]], step: int, source: str
) -> dict[str, wandb.Plotly]:
    """Share of true states within the predicted bands, with Gaussian coverage as a reference."""
    horizon = len(curves["all"]["mse"])
    return {
        f"forecast_calibration_over_horizon/coverage_{z}": _horizon_chart(
            {_state_label(group): curve[f"coverage_{z}"] for group, curve in curves.items()}
            | {"Gaussian reference": [share] * horizon},
            f"Coverage within ±{z[0]}σ · Step {step:,} ({source})",
            "Fraction of true states within the band",
        )
        for z, share in GAUSSIAN_COVERAGE.items()
    }


def predictive_nll_over_forecast_steps(nll: list[float], step: int, source: str) -> wandb.Plotly:
    """Negative log density of the observed full state vector for each forecast step."""
    return _horizon_chart(
        {"Predictive NLL": nll},
        f"Sampled predictive NLL · Step {step:,} ({source})",
        "Nats per full state vector (normalized coordinates)",
    )


def uncertainty_error_spearman_over_forecast_steps(curve: dict[str, list[float]], step: int) -> wandb.Plotly:
    """Show how well each uncertainty measure ranks the windows by MSE at a given horizon."""
    return _horizon_chart(
        {"Aleatoric": curve["aleatoric_error_spearman"], "Epistemic": curve["epistemic_error_spearman"]},
        f"Uncertainty vs MSE by forecast step · Evaluation {step:,}",
        "Spearman ρ",
    )


def relative_predictive_density_over_forecast_steps(
    nll: list[float], state_dim: int, step: int, source: str
) -> wandb.Plotly:
    """Ratio of geometric-mean full-state densities, expressed per coordinate as a percentage of step 1."""
    if not nll or state_dim < 1:
        raise ValueError("Relative predictive density requires a nonempty horizon and positive state dimension")
    scores = np.asarray(nll, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        percentages = 100.0 * np.exp((scores[0] - scores) / state_dim)
    percentages[~np.isfinite(scores) | ~np.isfinite(scores[0])] = np.nan
    return _horizon_chart(
        {"Relative predictive density": percentages.tolist()},
        f"Sampled predictive density relative to step 1 · Step {step:,} ({source})",
        "Geometric-mean density ratio per coordinate (% of step 1)",
    )
