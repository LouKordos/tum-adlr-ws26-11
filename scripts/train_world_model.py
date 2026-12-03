import hashlib
import json
import logging
import math
import random
import time
from collections import defaultdict
from datetime import timedelta
from itertools import islice
from pathlib import Path

import hydra
import numpy as np
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR, StepLR
from torch.utils.data import Subset

from adlr_rwm.data import RWMDataset, make_dataloader, make_split
from adlr_rwm.evaluation import (
    coverage_over_forecast_steps,
    evaluate,
    evaluate_sampled,
    figure_to_array,
    logstd_bounds,
    mse_and_variance_over_forecast_steps,
    rollout_figure,
)
from adlr_rwm.evaluation.plots import (
    mse_growth_over_forecast_steps,
    mse_over_forecast_steps,
    predictive_nll_over_forecast_steps,
    relative_predictive_density_over_forecast_steps,
    rollout_scenario_indices,
    uncertainty_error_spearman_over_forecast_steps,
)
from adlr_rwm.evaluation.video import render_evaluation_video
from adlr_rwm.models import LOSS_TERMS, SystemDynamicsEnsemble

REPO_ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)


def recording_path(value: str | None, config_key: str) -> Path:
    """Resolve a configured recording file relative to the project root."""
    if not value:
        raise ValueError(f"{config_key} requires an HDF5 recording file path")
    path = REPO_ROOT / Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{config_key} requires a recording file, got {path}")
    return path


def hms(seconds: float) -> timedelta:
    return timedelta(seconds=int(seconds))


def wandb_keys(split: str, metrics: dict[str, float], scope: str | None = None) -> dict[str, float]:
    """Group evaluation scalars by split and put horizon statistics in their own sections."""
    prefix = f"{scope}/" if scope else f"{split}_"
    logged = {}
    for key, value in metrics.items():
        # Scoped evaluations show per-step values in horizon plots to avoid hundreds of separate panels.
        if scope and (key.startswith("mse_step_") or "_error_spearman_step_" in key):
            continue
        if key.startswith("mse_step_"):
            logged[f"{prefix}mse_by_forecast_step/{key}"] = value
        elif key == "mse_growth" or key.startswith("mse_growth_"):
            if math.isfinite(value):
                group = "all_states" if key == "mse_growth" else key.removeprefix("mse_growth_")
                logged[f"{prefix}mse_growth_over_horizon/{group}"] = value
        elif "_error_spearman_" in key:
            if math.isfinite(value):
                kind, _, statistic = key.partition("_error_spearman_")
                section = "by_forecast_step" if statistic.startswith("step_") else "summary"
                logged[f"{prefix}uncertainty_error_spearman_{section}/{kind}_{statistic}"] = value
        else:
            logged[f"{scope or split}/{key}"] = value
    return logged


def log_validation_videos(run, step: int, clips: dict[str, Path], video_section: str) -> None:
    try:
        videos = {
            f"{video_section}/{scenario}": wandb.Video(clip, caption=f"Checkpoint step {step}, {scenario}")
            for scenario, clip in clips.items()
        }
        run.log(videos, step=step)
    except (OSError, ValueError, wandb.errors.Error) as exc:
        log.warning("Could not log validation videos at step %d to W&B: %s (%s)", step, exc, video_section)


@hydra.main(config_path="../src/adlr_rwm/configs", config_name="config")
def main(cfg: DictConfig) -> None:
    wm = cfg.world_model
    tr = wm.training
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(wm.device)
    video = tr.logging.rollout_video

    recording = recording_path(tr.dataset.data_dir, "world_model.training.dataset.data_dir")
    ood_recording = recording_path(tr.logging.ood_recording, "world_model.training.logging.ood_recording")
    if ood_recording.samefile(recording):
        raise ValueError("OOD evaluation requires a recording separate from the training recording")

    split = make_split(recording, tr.split.val_fraction, tr.split.test_fraction, tr.split.seed)
    dataset_kwargs = {key: value for key, value in tr.dataset.items() if key != "data_dir"}
    datasets = {
        name: RWMDataset(recording, wm.history_horizon, wm.forecast_horizon, included_episodes=ids, **dataset_kwargs)
        for name, ids in split.items()
    }
    train_set = datasets["train"]
    for name, dataset in datasets.items():
        log.info("%-5s: %6d episodes, %8d windows", name, len(split[name]), len(dataset))

    # Values that only exist at runtime are added to the config before it is saved or sent to wandb
    with open_dict(cfg):
        # state_dim/action_dim are not in the YAML because they depend on the recorded fields
        wm.state_dim = train_set.state_dim
        wm.action_dim = train_set.action_dim
        tr.dataset.normalize_quaternions = train_set.normalize_quaternions
        tr.split.recording = recording.name
        tr.split.num_episodes = {name: len(ids) for name, ids in split.items()}
        tr.split.num_windows = {name: len(dataset) for name, dataset in datasets.items()}
        tr.split.fingerprint = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()[:12]
    model = SystemDynamicsEnsemble(wm)
    with open_dict(cfg):
        wm.num_parameters = sum(p.numel() for p in model.parameters())

    # Hydra writes .hydra/config.yaml before main() runs, so that copy lacks the inferred values.
    # This one is the complete config of the run.
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    split_file = run_dir / "split.json"
    split_file.write_text(json.dumps(split, indent=1) + "\n")

    wb = tr.logging.wandb
    run = wandb.init(
        project=wb.project,
        entity=wb.entity,
        name=wb.run_name,
        group=wb.group,
        tags=list(wb.tags),
        dir=run_dir,
        config=OmegaConf.to_container(cfg, resolve=True),
        # None: online, unless the WANDB_MODE env var says otherwise (e.g. offline on the cluster)
        mode=None if wb.enabled else "disabled",
    )
    # Versioned file in wandb: runs with the same split share one artifact version (wandb dedupes by content)
    split_artifact = wandb.Artifact(
        f"split-{recording.stem}", type="split", metadata={"fingerprint": tr.split.fingerprint}
    )
    split_artifact.add_file(str(split_file))
    run.log_artifact(split_artifact)
    if tr.logging.watch_interval:
        # Gradients only: parameter histograms need model(...) calls, but training only calls model.compute_loss
        run.watch(model, log="gradients", log_freq=tr.logging.watch_interval)

    # Normalization statistics from the train split only, so nothing leaks from val/test
    stats = {
        key: (mean.to(device), std.clamp_min(tr.normalization.min_std).to(device))
        for key, (mean, std) in train_set.compute_statistics().items()
    }

    def normalize(batch):
        state, action = ((batch[key].to(device, non_blocking=True) - stats[key][0]) / stats[key][1] for key in stats)
        return state, action

    # Evaluations during training use a fixed random subset of the val windows: cheap enough to run often, and the same
    # windows every time so evaluations stay comparable. Sorted, so episodes are still read in order.
    eval_sets = dict(datasets)
    num_eval_windows = tr.logging.eval_windows
    if num_eval_windows and num_eval_windows < len(datasets["val"]):
        generator = torch.Generator().manual_seed(tr.split.seed)
        indices = torch.randperm(len(datasets["val"]), generator=generator)[:num_eval_windows].sort().values
        eval_sets["val"] = Subset(datasets["val"], indices.tolist())
        log.info("val evaluations use %d of %d windows", num_eval_windows, len(datasets["val"]))
    # Only the train loader shuffles; evaluation never drops or reorders data
    loaders = {
        name: make_dataloader(
            dataset, **{**tr.dataloader, **({} if name == "train" else {"shuffle": False, "drop_last": False})}
        )
        for name, dataset in eval_sets.items()
    }
    field_slices = train_set.state_field_slices

    def load_random_windows(dataset, num_windows: int) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Indices and raw (state, action) tensors of a fixed random subset, loaded once.

        Random over the whole dataset: its first windows would all come from the first few episodes.
        """
        generator = torch.Generator().manual_seed(tr.split.seed)
        picked = torch.randperm(len(dataset), generator=generator)[:num_windows].sort().values
        loader = make_dataloader(
            Subset(dataset, picked.tolist()), **{**tr.dataloader, "shuffle": False, "drop_last": False}
        )
        states, actions = zip(*((batch["state"], batch["action"]) for batch in loader))
        return picked, (torch.cat(states), torch.cat(actions))

    sampled_eval = tr.logging.sampled_eval
    sampled_windows, num_particles = None, sampled_eval.particles_per_head * wm.ensemble_size
    if sampled_eval.windows:
        _, sampled_windows = load_random_windows(eval_sets["val"], sampled_eval.windows)
        log.info("Monte Carlo evaluations: %d windows x %d particles", len(sampled_windows[0]), num_particles)
    plots = tr.logging.rollout_plots
    scenario_limit = tr.logging.scenario_eval_windows
    long_horizon = tr.logging.long_horizon_eval
    enable_scenarios = scenario_limit or plots.num_windows or video.enabled

    scenario_groups = {}

    def load_scenarios(dataset, pool_size, *, ood=False, long=False):
        """Pick fixed windows for each scenario. The first window is also used for video playback."""
        pool_indices, (states, actions) = load_random_windows(dataset, pool_size)
        count = max(1, scenario_limit, plots.num_windows)
        scenarios = rollout_scenario_indices(states, field_slices, count, wm.history_horizon, include_fast_descent=ood)
        source = dataset.dataset if isinstance(dataset, Subset) else dataset
        windows, locations = {}, {}
        for name, chosen in scenarios.items():
            windows[name] = (states[chosen], actions[chosen])
            index = int(pool_indices[chosen[0]])
            if isinstance(dataset, Subset):
                index = dataset.indices[index]
            locations[name] = source.window_location(index)
        scenario_groups[ood, long] = windows, locations

    if plots.pool_windows and enable_scenarios:
        with torch.random.fork_rng(devices=[], enabled=not (plots.num_windows or video.enabled)):
            load_scenarios(eval_sets["val"], plots.pool_windows)

    def load_long_scenarios(dataset, *, ood=False):
        long_dataset = dataset.with_forecast_horizon(long_horizon.steps)
        source = "OOD" if ood else "validation"
        if not len(long_dataset):
            log.warning("Skipping long %s: no complete windows for %d forecast steps", source, long_horizon.steps)
            return
        load_scenarios(long_dataset, long_horizon.windows, ood=ood, long=True)
        log.info(
            "Long %s (%d steps) scenarios: %s", source, long_horizon.steps, ", ".join(scenario_groups[ood, True][0])
        )

    long_enabled = bool(long_horizon.windows and long_horizon.steps > wm.forecast_horizon)
    if enable_scenarios and long_horizon.windows and long_horizon.steps and not long_enabled:
        log.warning("Skipping long validation: %d steps must exceed the training horizon", long_horizon.steps)
    # Iterating the extra pool loaders must not advance the RNG used for training.
    with torch.random.fork_rng(devices=[]):
        if enable_scenarios and long_enabled:
            load_long_scenarios(datasets["val"])
        if enable_scenarios and (plots.pool_windows or long_enabled):
            # Scan all episode lengths and states as needed for a small evaluation pool.
            ood_kwargs = {**dataset_kwargs, "preload": False, "only_successful": False}
            ood_dataset = RWMDataset(ood_recording, wm.history_horizon, wm.forecast_horizon, **ood_kwargs)
            if ood_dataset.state_field_slices != field_slices or ood_dataset.action_dim != train_set.action_dim:
                raise ValueError(f"OOD recording {ood_recording} has incompatible state or action dimensions")
            log.info("OOD recording %s: %d standard-horizon candidate windows", ood_recording, len(ood_dataset))
            if plots.pool_windows:
                load_scenarios(ood_dataset, plots.pool_windows, ood=True)
            if long_enabled:
                load_long_scenarios(ood_dataset, ood=True)
            ood_dataset.close()
            del ood_dataset

    def scenario_label(ood, long):
        prefix = "ood_rl" if ood else "val"
        return f"{prefix}_long_{long_horizon.steps}_steps" if long else prefix

    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    optimizer = optimizers[tr.optimizer.type](
        model.parameters(), lr=tr.optimizer.lr, weight_decay=tr.optimizer.weight_decay, betas=tuple(tr.optimizer.betas)
    )
    sched = tr.lr_scheduler  # stepped once per epoch
    if sched.type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=max(1, tr.num_epochs - sched.warmup_epochs), eta_min=sched.min_lr
        )
    elif sched.type == "step":
        scheduler = StepLR(optimizer, step_size=sched.step_size, gamma=sched.gamma)
    else:
        assert sched.type == "none", sched.type
        scheduler = ConstantLR(optimizer, factor=1.0)
    if sched.warmup_epochs:  # linear warmup from lr / (warmup + 1) to lr, then the schedule above
        warmup = LinearLR(optimizer, start_factor=1 / (sched.warmup_epochs + 1), total_iters=sched.warmup_epochs)
        scheduler = SequentialLR(optimizer, [warmup, scheduler], milestones=[sched.warmup_epochs])
    max_grad_norm = tr.max_grad_norm or math.inf
    # Auxiliary terms (extension/contact/termination) are always 0 while their head is disabled (dim 0): left out
    loss_weights = {name: weight for name, weight in tr.loss.weights.items() if getattr(model, f"{name}_dim", 1) > 0}
    steps_per_epoch = min(len(loaders["train"]), tr.limit_batches or math.inf)
    step, epoch, best, start = 0, 0, math.inf, time.perf_counter()
    log.info(f"{run.name}: {wm.num_parameters / 1e6:.2f}M parameters, {steps_per_epoch} steps/epoch, run dir {run_dir}")

    def save_checkpoint(name: str, *, training_state: bool = True, **extra) -> Path:
        state = {"model": model.state_dict()}
        if training_state:
            state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        # the model only understands normalized data
        normalization = {key: (mean.cpu(), std.cpu()) for key, (mean, std) in stats.items()}
        config = OmegaConf.to_container(cfg, resolve=True)
        path = run_dir / name
        torch.save(
            {**state, "normalization": normalization, "config": config, "epoch": epoch, "step": step, **extra},
            path,
        )
        return path

    last_eval_step = None
    mse_history = []  # Training step and MSE curves for the main validation history panel.

    def forecast_logs(metrics, curves, particle_windows, scope=None):
        """Produce the same forecast panels for aggregate validation and scenario diagnostics."""
        model_step = metrics["checkpoint_step"] if scope else step
        history = [(model_step, {group: curve["mse"] for group, curve in curves.items()})]
        if scope is None:
            mse_history.extend(history)
            history = mse_history
        prefix = f"{scope}/" if scope else "val_"
        logged = wandb_keys("val", metrics, scope)
        charts = mse_over_forecast_steps(history)
        charts |= mse_growth_over_forecast_steps(curves, model_step)
        charts["uncertainty_error_spearman_by_forecast_step/over_horizon"] = (
            uncertainty_error_spearman_over_forecast_steps(curves["all"], model_step)
        )
        if particle_windows is not None:
            state, action = particle_windows
            steps = state.shape[1] - wm.history_horizon
            sampled, sampled_curves = evaluate_sampled(
                model, state, action, normalize, num_particles, field_slices, steps=steps
            )
            source = f"{num_particles} particles x {len(state)} windows"
            charts |= mse_and_variance_over_forecast_steps(sampled_curves, model_step, source)
            charts |= coverage_over_forecast_steps(sampled_curves, model_step, source)
            predictive_nll = sampled.pop("predictive_nll", None)
            if predictive_nll is not None:
                nll = sampled_curves["all"]["predictive_nll"]
                logged[f"{prefix}sampled_predictive_nll/mean"] = predictive_nll
                charts["sampled_predictive_nll/over_horizon"] = predictive_nll_over_forecast_steps(
                    nll, model_step, source
                )
                if scope:
                    charts["sampled_predictive_nll/relative_density_over_horizon"] = (
                        relative_predictive_density_over_forecast_steps(nll, wm.state_dim, model_step, source)
                    )
            logged |= {f"{prefix}sampled_forecast_calibration/{key}": value for key, value in sampled.items()}
        else:
            charts |= mse_and_variance_over_forecast_steps(curves, model_step, "forecast(): single-step variance")
        logged |= {f"{prefix}{name}": chart for name, chart in charts.items()}
        return logged

    def window_forecast_logs(scope, windows, model_step):
        """Evaluate fixed scenario windows without the training loss, which requires the training horizon."""
        state, action = windows
        batch_size = tr.dataloader.batch_size
        if tr.limit_batches is not None:
            limit = tr.limit_batches * batch_size
            state, action = state[:limit], action[:limit]
        batches = (
            {"state": s, "action": a} for s, a in zip(state.split(batch_size), action.split(batch_size), strict=True)
        )
        steps = state.shape[1] - wm.history_horizon
        metrics, curves = evaluate(model, batches, normalize, tr.loss.type, loss_weights, field_slices, steps=steps)
        metrics["windows"] = len(state)
        metrics["checkpoint_step"] = model_step
        particle_windows = (state, action) if sampled_eval.windows else None
        return forecast_logs(metrics, curves, particle_windows, scope)

    def validate() -> float:
        """Save and log the validation results. Returns the time it took."""
        nonlocal best, last_eval_step
        eval_start = time.perf_counter()
        val_batches = islice(loaders["val"], tr.limit_batches)
        val, curves = evaluate(model, val_batches, normalize, tr.loss.type, loss_weights, field_slices)
        playback = {"rollout_windows": {}}
        for (ood, long), (_, locations) in scenario_groups.items():
            window_key = "long_rollout_windows" if long else "rollout_windows"
            playback[f"ood_{window_key}" if ood else window_key] = locations
            if long:
                playback["long_rollout_steps"] = long_horizon.steps
        checkpoint = save_checkpoint(f"eval_step_{step:06d}.pt", training_state=False, val=val, **playback)
        is_best = val[tr.checkpoint.best_metric] < best
        if is_best:
            best = val[tr.checkpoint.best_metric]
            run.summary.update(
                {"best/epoch": epoch, "best/step": step, **{f"best/val_{key}": value for key, value in val.items()}}
            )
            if tr.checkpoint.keep_best:
                save_checkpoint("best.pt", val=val)

        logged = forecast_logs(val, curves, sampled_windows)
        logged["epoch"] = epoch
        particles = plots.particles_per_head * wm.ensemble_size
        for (ood, long), (windows_by_scenario, _) in scenario_groups.items():
            label = scenario_label(ood, long)
            metric_prefix = label if long else f"{label}_scenario"
            for scenario, (states, actions) in windows_by_scenario.items():
                if scenario_limit:
                    windows = (states[:scenario_limit], actions[:scenario_limit])
                    logged |= window_forecast_logs(f"{metric_prefix}_{scenario}", windows, step)
                if plots.num_windows:
                    windows = (states[: plots.num_windows], actions[: plots.num_windows])
                    settings = (plots.dims, particles, plots.trajectories, plots.dpi)
                    fig = rollout_figure(model, *windows, normalize, stats, field_slices, *settings)
                    caption = (
                        f"step {step}, {scenario}. Bands: ±1σ/±2σ over {particles} sampled rollouts (sample_forecast)"
                    )
                    logged[f"{label}_rollout_trajectory_plots/{scenario}"] = wandb.Image(
                        figure_to_array(fig), caption=caption
                    )
        run.log(logged, step=step)
        if video.enabled:
            for (ood, long), (_, locations) in scenario_groups.items():
                output_dir = run_dir / "videos" / f"step_{step:06d}"
                if ood:
                    output_dir /= "ood_rl"
                if long:
                    output_dir /= f"long_{long_horizon.steps}_steps"
                clips = render_evaluation_video(
                    REPO_ROOT / "scripts" / "visualize_world_model.py",
                    checkpoint,
                    output_dir,
                    scenarios=locations.keys(),
                    device=device,
                    renderer=video.renderer,
                    timeout_seconds=video.timeout_seconds,
                    long_eval_windows=long,
                    ood=ood,
                )
                if clips:
                    log_validation_videos(run, step, clips, f"{scenario_label(ood, long)}_rollout_videos")
        steps = " ".join(f"{val[f'mse_step_{k + 1}']:.3g}" for k in range(wm.forecast_horizon))
        fields = " ".join(f"{name} {val[f'mse_{name}']:.3g}" for name in field_slices)
        if sampled_windows is not None:
            coverage = "val_sampled_forecast_calibration"
            fields += f" | coverage ±1σ {logged[f'{coverage}/coverage_1sigma']:.0%} ±2σ {logged[f'{coverage}/coverage_2sigma']:.0%}"
        last_step = wm.forecast_horizon
        epistemic_rho = val[f"epistemic_error_spearman_step_{last_step}"]
        log.info(
            f"{tr.loss.type} seed {cfg.seed} | epoch {epoch} step {step} val | loss {val['loss']:.4g} | mse {val['mse']:.4g} (per step: {steps}) | {fields} | "
            f"epistemic-error Spearman ρ at step {last_step} {epistemic_rho:.2f} | best {tr.checkpoint.best_metric} "
            f"{best:.4g}{' (new)' if is_best else ''} | eval {hms(time.perf_counter() - eval_start)}, "
            f"total {hms(time.perf_counter() - start)}"
        )
        last_eval_step = step
        return time.perf_counter() - eval_start

    window, window_steps, data_time, window_start = defaultdict(float), 0, 0.0, time.perf_counter()
    for epoch in range(1, tr.num_epochs + 1):
        model.train()
        batch_end = time.perf_counter()
        for i, batch in enumerate(islice(loaders["train"], tr.limit_batches), start=1):
            data_time += time.perf_counter() - batch_end  # time spent waiting for the DataLoader
            state, action = normalize(batch)
            # Autoregressive rollout over the forecast horizon for every ensemble head happens inside compute_loss
            out = model.compute_loss(state, action, None, None, None, bootstrap=tr.bootstrap, loss_type=tr.loss.type)
            terms = dict(zip(LOSS_TERMS, out, strict=True))
            loss = sum(weight * terms[name] for name, weight in loss_weights.items())
            optimizer.zero_grad(set_to_none=True)  # gradients accumulate otherwise
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)  # norm before clipping
            optimizer.step()
            step += 1

            clipped = (grad_norm > max_grad_norm).float()  # averaged over the log window = share of clipped steps
            logged = {"loss": loss, "grad_norm": grad_norm, "clip_fraction": clipped}
            logged |= {f"{name}_loss": terms[name] for name in loss_weights}
            for name, value in logged.items():
                window[name] += value.detach()  # stays on the GPU: no CPU/GPU sync per step
            window_steps += 1
            if step % tr.logging.log_interval == 0:
                elapsed = time.perf_counter() - window_start
                metrics = {name: float(value) / window_steps for name, value in window.items()}
                if not math.isfinite(metrics["loss"]):
                    raise FloatingPointError(f"Training loss is {metrics['loss']} at step {step}")
                rate = window_steps / elapsed
                metrics |= {
                    "lr": optimizer.param_groups[0]["lr"],
                    "steps_per_s": rate,
                    "samples_per_s": rate * len(state),
                    "data_wait_fraction": data_time / elapsed,
                }
                train_metrics = {f"train/{key}": value for key, value in metrics.items()}
                run.log(train_metrics | logstd_bounds(model, field_slices) | {"epoch": epoch}, step=step)
                remaining = (tr.num_epochs - epoch) * steps_per_epoch + steps_per_epoch - i
                terms = " ".join(f"{k[:-5]} {v:.4g}" for k, v in metrics.items() if k.endswith("_loss"))
                log.info(
                    f"{tr.loss.type} seed {cfg.seed} | epoch {epoch}/{tr.num_epochs} [{i}/{steps_per_epoch}] step {step} | loss {metrics['loss']:.4g} "
                    f"({terms}) | grad {metrics['grad_norm']:.3g} ({metrics['clip_fraction']:.0%} clipped) | lr {metrics['lr']:.2e} | {rate:.1f} it/s, "
                    f"data wait {metrics['data_wait_fraction']:.0%} | eta epoch {hms((steps_per_epoch - i) / rate)}, "
                    f"total {hms(remaining / rate)}"
                )
                window, window_steps, data_time, window_start = defaultdict(float), 0, 0.0, time.perf_counter()
            if tr.logging.eval_interval and step % tr.logging.eval_interval == 0:
                window_start += validate()  # evaluation doesn't count towards the training speed
            batch_end = time.perf_counter()
        scheduler.step()
        pause_start = time.perf_counter()  # evaluation and checkpointing don't count towards the training speed

        if epoch == tr.num_epochs and last_eval_step != step:  # the final model is always evaluated
            validate()
        save_checkpoint("last.pt")
        if epoch % tr.checkpoint.interval == 0:
            save_checkpoint(f"epoch_{epoch:04d}.pt")
        window_start += time.perf_counter() - pause_start

    # Test once, with the selected checkpoint. Never use it for decisions.
    checkpoint = run_dir / ("best.pt" if (run_dir / "best.pt").exists() else "last.pt")
    selected = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(selected["model"])
    del selected
    test, _ = evaluate(
        model, islice(loaders["test"], tr.limit_batches), normalize, tr.loss.type, loss_weights, field_slices
    )
    test_logged = wandb_keys("test", test)
    run.log(test_logged, step=step)
    run.summary.update(test_logged)
    log.info(
        f"{tr.loss.type} seed {cfg.seed} | test ({checkpoint.name}) | loss {test['loss']:.4g} | mse {test['mse']:.4g}"
    )
    model_artifact = wandb.Artifact(f"world-model-{run.id}", type="model", metadata={"test": test})
    model_artifact.add_file(str(checkpoint))
    run.log_artifact(model_artifact)

    run.finish()


if __name__ == "__main__":
    main()
