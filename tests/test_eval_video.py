import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from adlr_rwm.data.dataset import DEFAULT_STATE_FIELDS, RWMDataset
from adlr_rwm.data.split import make_split
from adlr_rwm.evaluation import evaluate, video
from adlr_rwm.evaluation.plots import mse_over_forecast_steps, rollout_scenario_indices
from adlr_rwm.models import SystemDynamicsEnsemble

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_recording_path_requires_a_file(tmp_path, monkeypatch):
    from scripts import train_world_model

    monkeypatch.setattr(train_world_model, "REPO_ROOT", tmp_path)
    recording = tmp_path / "recording.hdf5"
    recording.touch()
    assert train_world_model.recording_path(recording.name, "dataset.data_dir") == recording
    with pytest.raises(FileNotFoundError, match="dataset.data_dir"):
        train_world_model.recording_path(str(tmp_path), "dataset.data_dir")
    with pytest.raises(FileNotFoundError, match="logging.ood_recording"):
        train_world_model.recording_path("missing.hdf5", "logging.ood_recording")


LIFT_TASK = "ADLR-Lift-Cube-Franka-IK-Abs"

# Exercise the real child process boundary and encoder without needing a graphics context in the test.
RENDERER = """
import argparse
import subprocess
from pathlib import Path
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--device', required=True)
parser.add_argument('--mode', default='chunked')
parser.add_argument('--renderer', required=True)
parser.add_argument('--split', required=True)
parser.add_argument('--ood', action='store_true')
selection = parser.add_mutually_exclusive_group(required=True)
selection.add_argument('--eval_windows', action='store_true')
selection.add_argument('--long_eval_windows', action='store_true')
parser.add_argument('--output_dir', type=Path, required=True)
parser.add_argument('--width', required=True, type=int)
parser.add_argument('--height', required=True, type=int)
parser.add_argument('--fps', required=True, type=int)
args = parser.parse_args()
assert args.checkpoint.is_file() and (args.checkpoint.parent / 'split.json').is_file()
assert args.split == 'val'
assert args.device == 'cpu' and args.mode == 'chunked'
assert (args.width, args.height, args.fps) == (1280, 720, 30)
print(args.renderer, args.checkpoint.name, flush=True)
args.output_dir.mkdir(parents=True, exist_ok=True)
checkpoint = torch.load(args.checkpoint, map_location='cpu')
publish_dir = args.output_dir.parent  # The renderer writes into a temporary directory.
step_dir = publish_dir.parent if args.long_eval_windows else publish_dir
if args.ood:
    assert step_dir.name == 'ood_rl'
    step_dir = step_dir.parent
assert step_dir.name == f'step_{checkpoint["step"]:06d}'
assert args.checkpoint.name == f'eval_{step_dir.name}.pt'
window_key = 'long_rollout_windows' if args.long_eval_windows else 'rollout_windows'
windows = checkpoint['ood_' + window_key if args.ood else window_key]
if args.long_eval_windows:
    assert checkpoint['long_rollout_steps'] == 6
    assert checkpoint['config']['world_model']['forecast_horizon'] == 2
expected = {'lift_off', 'in_motion', 'impact', 'random'}
if args.ood:
    expected.add('fast_descent')
assert set(windows) == expected
path = args.output_dir / 'random.mp4'
if args.renderer == 'kit' and args.eval_windows and '000003' in args.checkpoint.name:
    raise SystemExit(0)  # Renderer shut down without a clip.
if args.renderer == 'kit' or (not args.ood and args.eval_windows and '000003' in args.checkpoint.name):
    path.write_bytes(b'partial render')
    raise SystemExit(1)
subprocess.run([
    'ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
    f'color={("red" if checkpoint["step"] == 2 else "blue")}:s={args.width}x{args.height}:r={args.fps}', '-frames:v', '2',
    '-c:v', 'libx264', '-threads', '1', str(path),
], check=True)
for scenario in set(windows) - {'random'}:
    (args.output_dir / f'{scenario}.mp4').write_bytes(path.read_bytes())
"""


# Record calls at the public logging interface and let the offline SDK persist the actual media.
RUN_TRAINER = """
import json
import os
import runpy
import sys
from pathlib import Path
import wandb

log = wandb.Run.log

def record_log(self, data, step=None, **kwargs):
    if any(key.startswith('val_rollout_videos/') for key in data) and os.environ['TEST_MEDIA_ERROR'] == '1':
        raise OSError('could not copy the video into W&B media storage')
    log(self, data, step=step, **kwargs)
    videos = sorted(key for key, value in data.items() if isinstance(value, wandb.Video))
    ood_keys = sorted(key for key in data if key.startswith('ood_rl'))
    if 'val/mse' in data or 'test/mse' in data or videos or ood_keys:
        row = {key: data[key] for key in ('val/mse', 'test/mse') if key in data}
        row['step'] = step
        row['videos'] = videos
        row['ood_keys'] = ood_keys
        row['plots'] = sorted(key for key, value in data.items() if isinstance(value, wandb.Image))
        row['growth'] = {key.split('/')[1]: value for key, value in data.items()
                         if key.startswith('val_mse_growth_over_horizon/') and isinstance(value, float)}
        row['calibration'] = 'val_sampled_forecast_calibration/coverage_1sigma' in data
        row['per_step'] = 'val_mse_by_forecast_step/mse_step_1' in data
        row['predictive_nll'] = data.get('val_sampled_predictive_nll/mean')
        row['spearman'] = {key: value for key, value in data.items()
                           if '_uncertainty_error_spearman_by_forecast_step/' in key and isinstance(value, float)}
        row['spearman_summary'] = {key: value for key, value in data.items()
                                   if '_uncertainty_error_spearman_summary/' in key}
        row['holdout_windows'] = {key: value for key, value in data.items()
                                  if ('_long_' in key or '_scenario_' in key) and key.endswith('/windows')}
        row['holdout_scalars'] = {key: value for key, value in data.items()
                                  if ('_long_' in key or '_scenario_' in key) and isinstance(value, (int, float))}
        with Path(os.environ['TEST_LOG']).open('a') as file:
            file.write(json.dumps(row) + '\\n')

wandb.Run.log = record_log
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
"""


@pytest.fixture
def source_recording(tmp_path):
    recording = tmp_path / "recording.hdf5"
    with h5py.File(recording, "w") as handle:
        for index in range(10):
            handle.create_group(f"data/demo_{index}")
        handle["data"].attrs["env_args"] = json.dumps({"env_name": LIFT_TASK})
    split = make_split(recording, 0.3, 0.1, seed=0)
    short_demo = split["val"][0].split(":")[1]
    rng = np.random.default_rng(42)
    with h5py.File(recording, "a") as handle:
        for name, episode in handle["data"].items():
            length = 3 if name == short_demo else 12
            for field, dims in zip((*DEFAULT_STATE_FIELDS, "actions"), (9, 9, 7, 6, 8), strict=True):
                values = rng.normal(size=(length, dims)).astype(np.float32)
                if field.endswith("root_velocity"):
                    values[:] = 0
                    values[4:8, 0] = 0.5
                    values[8:, 0] = 1.5
                episode[field] = values
    return recording, split, short_demo


def run_trainer(tmp_path, recording, ood_recording, media_error, *overrides):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "src").symlink_to(REPO_ROOT / "src", target_is_directory=True)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    trainer = scripts / "train_world_model.py"
    shutil.copyfile(REPO_ROOT / "scripts" / trainer.name, trainer)
    (scripts / "visualize_world_model.py").write_text(RENDERER)
    wrapper = tmp_path / "run_trainer.py"
    wrapper.write_text(RUN_TRAINER)
    log_path = tmp_path / "wandb-log.jsonl"
    run_dir = tmp_path / "run"
    loss_type = "gaussian_nll" if media_error else "mse"
    opts = [
        f"hydra.run.dir={run_dir}",
        "device=cpu",
        "world_model.history_horizon=2",
        "world_model.forecast_horizon=2",
        "world_model.ensemble_size=2",
        "world_model.base.hidden_size=8",
        "world_model.base.num_layers=1",
        "world_model.state_head.mean.hidden_dims=[8]",
        "world_model.state_head.logstd.hidden_dims=[8]" if media_error else "world_model.state_head.logstd=null",
    ]
    opts += [
        f"world_model.training.{override}"
        for override in (
            f"dataset.data_dir={recording}",
            f"logging.ood_recording={ood_recording}",
            "split.val_fraction=0.3",
            "dataloader.batch_size=4",
            "dataloader.num_workers=0",
            "dataloader.pin_memory=false",
            "num_epochs=1",
            "limit_batches=3",
            f"loss.type={loss_type}",
            "checkpoint.interval=1",
            "logging.eval_interval=2",
            "logging.eval_windows=17",
            "logging.log_interval=1",
            f"logging.sampled_eval.windows={4 if media_error else 0}",
            "logging.sampled_eval.particles_per_head=2",
            "logging.scenario_eval_windows=6",
            f"logging.long_horizon_eval.steps={6 if media_error else 250}",
            "logging.long_horizon_eval.windows=16",
            "logging.rollout_plots.num_windows=2",
            "logging.rollout_plots.pool_windows=16",
            "logging.rollout_plots.particles_per_head=2",
            "logging.rollout_plots.trajectories=1",
            "logging.rollout_plots.dpi=30",
            "logging.watch_interval=0",
        )
    ]
    execution = subprocess.run(
        [sys.executable, str(wrapper), str(trainer), *opts, *overrides],
        check=False,
        cwd=tmp_path,
        env={
            **os.environ,
            "WANDB_MODE": "offline",
            "WANDB_DIR": str(tmp_path),
            "MPLCONFIGDIR": str(tmp_path / "mpl"),
            "OMP_NUM_THREADS": "1",
            "TEST_LOG": str(log_path),
            "TEST_MEDIA_ERROR": str(int(media_error)),
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert execution.returncode == 0, execution.stdout + execution.stderr
    return run_dir, [json.loads(line) for line in log_path.read_text().splitlines()], execution.stdout


@pytest.fixture
def policy_recording(tmp_path):
    ood = tmp_path / "policy.hdf5"
    rng = np.random.default_rng(2026)
    joints, joint_velocity, cube_pose, cube_velocity = DEFAULT_STATE_FIELDS
    with h5py.File(ood, "w") as handle:
        # A true descent and two near misses. Both short and long windows must contain the true descent.
        for index, (height_drop, vertical_speed) in enumerate(((0.1, -1.0), (0.03, -1.0), (0.1, -0.3))):
            episode = handle.create_group(f"data/demo_{100 + index}")
            episode[joints] = rng.normal(3, 1, (8, 9)).astype(np.float32)
            episode[joint_velocity] = rng.normal(0, 1, (8, 9)).astype(np.float32)
            pose = np.zeros((8, 7), dtype=np.float32)
            pose[:, 2], pose[:, 6] = 0.4, 1
            pose[-1, 2] -= height_drop
            episode[cube_pose] = pose
            velocity = np.zeros((8, 6), dtype=np.float32)
            motion_start = 4 if index == 0 else 0
            velocity[motion_start:, 0] = 0.8
            velocity[-1, 2] = vertical_speed
            episode[cube_velocity] = velocity
            episode["actions"] = rng.normal(2, 1, (8, 8)).astype(np.float32)
        handle["data"].attrs["env_args"] = json.dumps({"env_name": LIFT_TASK})
    return ood


def test_training_evaluates_out_of_distribution_recording_at_every_eval(tmp_path, source_recording, policy_recording):
    recording, split, _ = source_recording
    ood = policy_recording
    other_ood = tmp_path / "other_policy.hdf5"
    shutil.copyfile(ood, other_ood)
    with h5py.File(other_ood, "r+") as handle:
        for episode in handle["data"].values():
            joints = episode[DEFAULT_STATE_FIELDS[0]]
            joints[:] = joints[:] + 4
    record_video = shutil.which("ffmpeg") is not None
    options = [
        "world_model.training.dataloader.batch_size=5",
        "world_model.training.logging.long_horizon_eval.steps=6",
        "world_model.training.logging.scenario_eval_windows=16",
        "world_model.training.logging.rollout_plots.num_windows=1",
        f"world_model.training.logging.rollout_video.enabled={str(record_video).lower()}",
        "world_model.training.logging.rollout_video.renderer=newton",
    ]
    run_dir, history, _ = run_trainer(tmp_path / "with_ood", recording, ood, False, *options)
    control_dir, control_history, _ = run_trainer(
        tmp_path / "other_ood",
        recording,
        other_ood,
        False,
        *options,
        "world_model.training.logging.rollout_video.enabled=false",
    )
    assert json.loads((run_dir / "split.json").read_text()) == json.loads((control_dir / "split.json").read_text())

    val_rows = [row for row in history if "val/mse" in row]
    assert [row["step"] for row in val_rows] == [2, 3]
    assert {row["step"] for row in history if row["ood_keys"]} == {2, 3}
    (test_row,) = [row for row in history if "test/mse" in row]
    assert not any(row["ood_keys"] for row in history[history.index(test_row) :])
    for row in [*val_rows, test_row]:
        metric = "val/mse" if "val/mse" in row else "test/mse"
        (control_row,) = [item for item in control_history if item["step"] == row["step"] and metric in item]
        assert row[metric] == control_row[metric]
        if metric == "val/mse":
            key = "ood_rl_scenario_random/mse"
            assert row["holdout_scalars"][key] != pytest.approx(control_row["holdout_scalars"][key])

    train_stats = RWMDataset(recording, 2, 2, included_episodes=split["train"]).compute_statistics()
    train_stats = {key: (mean, std.clamp_min(1e-3)) for key, (mean, std) in train_stats.items()}
    scenarios = {"lift_off", "in_motion", "impact", "random", "fast_descent"}
    scopes = {
        2: ("ood_rl_scenario", "ood_rollout_windows", "ood_rl", "ood_rl", 4),
        6: ("ood_rl_long_6_steps", "ood_long_rollout_windows", "ood_rl_long_6_steps", "ood_rl/long_6_steps", 0),
    }
    fixed_windows = {}
    for row in val_rows:
        step = row["step"]
        name = f"eval_step_{step:06d}.pt"
        snapshot = torch.load(run_dir / name, map_location="cpu")
        control = torch.load(control_dir / name, map_location="cpu")
        assert snapshot["step"] == step
        assert snapshot["config"]["world_model"]["training"]["logging"]["ood_recording"] == str(ood)
        assert snapshot["config"]["world_model"]["training"]["dataset"]["normalize_quaternions"] is True
        assert snapshot["long_rollout_steps"] == 6
        torch.testing.assert_close(snapshot["model"], control["model"], rtol=0, atol=0)
        torch.testing.assert_close(snapshot["normalization"], train_stats)
        assert snapshot["rollout_windows"] == control["rollout_windows"]
        assert snapshot["long_rollout_windows"] == control["long_rollout_windows"]
        model = SystemDynamicsEnsemble(OmegaConf.create(snapshot["config"]["world_model"]))
        model.load_state_dict(snapshot["model"])
        model.eval()
        for steps, (metric_prefix, window_key, media_prefix, video_path, descent_start) in scopes.items():
            dataset = RWMDataset(ood, 2, steps)
            all_windows = {dataset.window_location(index): dataset[index] for index in range(len(dataset))}
            saved = snapshot[window_key]
            assert saved == fixed_windows.setdefault(window_key, saved)
            assert saved.keys() == scenarios
            assert set(saved.values()) <= all_windows.keys()
            assert saved["fast_descent"] == ("demo_100", descent_start)
            assert {f"{media_prefix}_rollout_trajectory_plots/{scenario}" for scenario in scenarios} <= set(
                row["plots"]
            )
            if record_video:
                video_keys = {key for event in history if event["step"] == step for key in event["videos"]}
                assert {f"{media_prefix}_rollout_videos/{scenario}" for scenario in scenarios} <= video_keys
                assert {
                    clip.stem for clip in (run_dir / "videos" / f"step_{step:06d}" / video_path).glob("*.mp4")
                } == scenarios
            for scenario in scenarios:
                assert row["holdout_scalars"][f"{metric_prefix}_{scenario}/checkpoint_step"] == step
            # The configured pool and metric cap include every window. The fixture has one qualifying descent.
            for scenario, windows in (
                ("random", list(all_windows.values())),
                ("fast_descent", [all_windows[saved["fast_descent"]]]),
            ):
                normalized = {
                    key: (torch.stack([window[key] for window in windows]) - mean) / std
                    for key, (mean, std) in train_stats.items()
                }
                with torch.no_grad():
                    forecast = model.forecast(normalized["state"], normalized["action"], steps=steps).mean
                scope = f"{metric_prefix}_{scenario}"
                assert row["holdout_windows"][f"{scope}/windows"] == len(windows)
                assert row["holdout_scalars"][f"{scope}/mse"] == pytest.approx(
                    (forecast - normalized["state"][:, 2:]).square().mean().item()
                )
    best = torch.load(run_dir / "best.pt", map_location="cpu")
    control_best = torch.load(control_dir / "best.pt", map_location="cpu")
    assert best["step"] == control_best["step"]
    torch.testing.assert_close(best["model"], control_best["model"], rtol=0, atol=0)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools are required")
@pytest.mark.parametrize("media_error", [False, True])
def test_training_retains_every_eval_and_logs_only_finished_video(
    tmp_path, source_recording, policy_recording, media_error
):
    recording, split, short_demo = source_recording
    run_dir, history, stdout = run_trainer(tmp_path, recording, policy_recording, media_error)
    loss_type = "gaussian_nll" if media_error else "mse"
    snapshots = sorted(run_dir.glob("eval_step_*.pt"))
    assert [path.stem for path in snapshots] == ["eval_step_000002", "eval_step_000003"]
    first, final = [torch.load(path, map_location="cpu") for path in snapshots]
    assert (first["step"], final["step"]) == (2, 3)
    assert first["config"]["world_model"]["training"]["split"]["recording"] == recording.name
    assert first["normalization"]["state"][0].numel() == 31
    assert "optimizer" not in first
    assert any(not torch.equal(weights, first["model"][name]) for name, weights in final["model"].items())
    last = torch.load(run_dir / "last.pt", map_location="cpu")
    assert last["step"] == 3 and "optimizer" in last
    torch.testing.assert_close(final["model"], last["model"])
    assert (run_dir / "epoch_0001.pt").exists()
    best = torch.load(run_dir / "best.pt", map_location="cpu")
    expected_best = min((first, final), key=lambda snapshot: snapshot["val"]["mse"])
    assert best["step"] == expected_best["step"]
    torch.testing.assert_close(best["model"], expected_best["model"])

    val_rows = {row["step"]: row for row in history if "val/mse" in row}
    for snapshot in (first, final):
        assert val_rows[snapshot["step"]]["val/mse"] == pytest.approx(snapshot["val"]["mse"])
    scenarios = ["impact", "in_motion", "lift_off", "random"]
    plots = {f"val_rollout_trajectory_plots/{name}" for name in scenarios}
    video_section = "val_long_6_steps_rollout_videos" if media_error else "val_rollout_videos"
    videos = {f"{video_section}/{name}" for name in scenarios}
    if media_error:
        plots |= {f"val_long_6_steps_rollout_trajectory_plots/{name}" for name in scenarios}
    for row in val_rows.values():
        assert {key for key in row["plots"] if key.startswith("val_")} == plots
    logged_videos = {
        step: {key for row in history if row["step"] == step for key in row["videos"] if key.startswith("val_")}
        for step in (2, 3)
    }
    assert logged_videos[2] == videos
    assert logged_videos[3] == (videos if media_error else set())
    assert all(row["calibration"] == media_error and row["per_step"] for row in val_rows.values())
    assert all((row["predictive_nll"] is not None) == media_error for row in val_rows.values())
    kinds = ("aleatoric", "epistemic") if media_error else ("epistemic",)
    (test_row,) = [row for row in history if "test/mse" in row]
    assert not test_row["holdout_scalars"] and not test_row["plots"] and not test_row["videos"]
    for split_name, row in [("val", val_rows[2]), ("val", val_rows[3]), ("test", test_row)]:
        assert row["spearman"].keys() == {
            f"{split_name}_uncertainty_error_spearman_by_forecast_step/{kind}_step_{step}"
            for kind in kinds
            for step in (1, 2)
        }
        assert not row["spearman_summary"]
    scopes = [(f"val_scenario_{scenario}", 2) for scenario in scenarios]
    if media_error:
        scopes += [(f"val_long_6_steps_{scenario}", 6) for scenario in scenarios]
    assert val_rows[2]["holdout_windows"] == val_rows[3]["holdout_windows"]
    for step, row in val_rows.items():
        assert {key for key in row["holdout_windows"] if key.startswith("val_")} == {
            f"{scope}/windows" for scope, _ in scopes
        }
        assert not any("_by_forecast_step/" in key for key in row["holdout_scalars"])
        for scope, _ in scopes:
            assert f"{scope}/mse" in row["holdout_scalars"]
            assert row["holdout_scalars"][f"{scope}/checkpoint_step"] == step
            assert f"{scope}/uncertainty_error_spearman_summary/epistemic_valid_steps" in row["holdout_scalars"]
    if not media_error:
        assert "no complete windows for 250 forecast steps" in stdout
    assert first["rollout_windows"] == final["rollout_windows"]
    for demo, start in first["rollout_windows"].values():
        assert f"{recording.name}:{demo}" in split["val"] and demo != short_demo and 0 <= start <= 8
    assert not list(run_dir.glob("eval_long_*.pt"))
    video_dir = run_dir / "videos"
    short_clips = [video_dir / f"step_000002/{scenario}.mp4" for scenario in scenarios]
    long_clips = (
        [video_dir / f"step_{step:06d}/long_6_steps/{scenario}.mp4" for step in (2, 3) for scenario in scenarios]
        if media_error
        else []
    )
    assert {clip for clip in video_dir.rglob("*.mp4") if "ood_rl" not in clip.parts} == set(short_clips + long_clips)
    assert (run_dir / "videos/step_000003/newton.log").exists()
    media_clips = [
        clip
        for clip in run_dir.glob("wandb/offline-run-*/files/media/videos/**/*.mp4")
        if clip.parent.name.startswith("val_")
    ]
    if media_error:
        assert "could not copy the video into W&B media storage" in stdout
        assert first["long_rollout_steps"] == final["long_rollout_steps"] == 6
        assert first["long_rollout_windows"] == final["long_rollout_windows"]
        assert sorted(first["long_rollout_windows"]) == scenarios
        for demo, start in first["long_rollout_windows"].values():
            assert f"{recording.name}:{demo}" in split["val"] and demo != short_demo and 0 <= start <= 4
    logged_clips = long_clips if media_error else short_clips
    assert len(media_clips) == len(logged_clips)
    assert {clip.parent.name for clip in media_clips} == {video_section}
    assert sorted(clip.read_bytes() for clip in media_clips) == sorted(clip.read_bytes() for clip in logged_clips)
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            str(short_clips[0]),
        ],
        text=True,
        timeout=10,
    )
    assert json.loads(probe)["streams"][0] == {"width": 1280, "height": 720, "r_frame_rate": "30/1"}

    validation = RWMDataset(recording, 2, 2, included_episodes=split["val"])
    val_indices = (
        torch.randperm(len(validation), generator=torch.Generator().manual_seed(0))[:17].sort().values.tolist()
    )
    val_subset = Subset(validation, val_indices)
    forecast_pools = {"val_scenario": (val_subset, "rollout_windows", 2)}
    if media_error:
        forecast_pools["val_long_6_steps"] = (validation.with_forecast_horizon(6), "long_rollout_windows", 6)
    scenario_inputs = {}
    for section, (dataset, window_key, steps) in forecast_pools.items():
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:16].sort().values.tolist()
        pool = [dataset[index] for index in indices]
        states = torch.stack([window["state"] for window in pool])
        actions = torch.stack([window["action"] for window in pool])
        choices = rollout_scenario_indices(states, validation.state_field_slices, 6, 2)
        assert sorted(choices) == scenarios
        expected_windows = {}
        for name, picked in choices.items():
            index = indices[picked[0]]
            if isinstance(dataset, Subset):
                expected_windows[name] = dataset.dataset.window_location(dataset.indices[index])
            else:
                expected_windows[name] = dataset.window_location(index)
            scenario_inputs[f"{section}_{name}"] = (steps, {"state": states[picked], "action": actions[picked]})
        assert first[window_key] == expected_windows

    batches = list(islice(DataLoader(val_subset, batch_size=4), 3))
    curves_by_step = {}
    for snapshot in (first, final):
        model = SystemDynamicsEnsemble(OmegaConf.create(snapshot["config"]["world_model"]))
        model.load_state_dict(snapshot["model"])

        def normalize(batch, stats=snapshot["normalization"]):
            state_mean, state_std = stats["state"]
            action_mean, action_std = stats["action"]
            return (batch["state"] - state_mean) / state_std, (batch["action"] - action_mean) / action_std

        metrics, curves = evaluate(model, batches, normalize, loss_type, {"state": 1}, validation.state_field_slices)
        assert metrics["mse"] == pytest.approx(val_rows[snapshot["step"]]["val/mse"])
        if snapshot["step"] == best["step"]:
            test = RWMDataset(recording, 2, 2, included_episodes=split["test"])
            test_batches = islice(DataLoader(test, batch_size=4), 3)
            metrics, _ = evaluate(model, test_batches, normalize, loss_type, {"state": 1}, test.state_field_slices)
            assert metrics["mse"] == pytest.approx(test_row["test/mse"])
        curves_by_step[snapshot["step"]] = curves
        expected_growth = {
            "all_states" if field == "all" else field: curve["mse"][-1] / curve["mse"][0]
            for field, curve in curves.items()
        }
        assert val_rows[snapshot["step"]]["growth"] == pytest.approx(expected_growth)
        model.eval()
        row = val_rows[snapshot["step"]]
        for scope, (steps, windows) in scenario_inputs.items():
            state, action = normalize(windows)
            assert row["holdout_windows"][f"{scope}/windows"] == len(state)
            with torch.no_grad():
                forecast = model.forecast(state, action, steps=steps).mean
            assert row["holdout_scalars"][f"{scope}/mse"] == pytest.approx(
                (forecast - state[:, 2:]).square().mean().item()
            )

    media = next(run_dir.glob("wandb/offline-run-*/files/media"))
    assert not list(media.rglob("*.table.json"))
    plotly = media / "plotly"
    spearman_path = next(plotly.glob("val_uncertainty_error_spearman_by_forecast_step/over_horizon_3_*.plotly.json"))
    spearman_traces = json.loads(spearman_path.read_text())["data"]
    assert [trace["name"] for trace in spearman_traces] == ["Aleatoric", "Epistemic"]
    for trace in spearman_traces:
        assert trace["x"] == [1, 2]
        assert trace["y"] == [
            val_rows[3]["spearman"].get(
                f"val_uncertainty_error_spearman_by_forecast_step/{trace['name'].lower()}_step_{step}"
            )
            for step in (1, 2)
        ]
    growth_path = next(plotly.glob("val_mse_growth_over_horizon/growth_curves_3_*.plotly.json"))
    growth = json.loads(growth_path.read_text())
    assert {trace["name"]: trace["y"][-1] for trace in growth["data"]} == pytest.approx(
        {
            "All states" if name == "all_states" else name.replace("_", " "): value
            for name, value in val_rows[3]["growth"].items()
        }
    )
    calibration = plotly / "val_forecast_calibration_over_horizon"
    assert bool(list(calibration.glob("coverage_1sigma_3_*.plotly.json"))) == media_error
    if media_error:
        nll_path = next(plotly.glob("val_sampled_predictive_nll/over_horizon_3_*.plotly.json"))
        nll_curve = json.loads(nll_path.read_text())["data"][0]["y"]
        assert len(nll_curve) == 2 and np.isfinite(nll_curve).all()
        assert val_rows[3]["predictive_nll"] == pytest.approx(np.mean(nll_curve))
    assert {path.name for path in plotly.iterdir() if path.name.startswith(("val_scenario_", "val_long_"))} == {
        scope for scope, _ in scopes
    }
    for step, row in val_rows.items():
        for scope, steps in scopes:

            def read_traces(name, scope=scope, steps=steps, step=step):
                path = next(plotly.glob(f"{scope}/{name}_{step}_*.plotly.json"))
                traces = json.loads(path.read_text())["data"]
                for trace in traces:
                    assert trace["x"] == list(range(1, steps + 1))
                return traces

            mse = read_traces("forecast_mse_over_horizon/robot_joint_position")
            assert [trace["name"] for trace in mse] == [f"Step {step}"]
            read_traces("mse_growth_over_horizon/growth_curves")
            for trace in read_traces("uncertainty_error_spearman_by_forecast_step/over_horizon"):
                valid = [value for value in trace["y"] if value is not None]
                prefix = f"{scope}/uncertainty_error_spearman_summary/{trace['name'].lower()}"
                assert row["holdout_scalars"][f"{prefix}_valid_steps"] == len(valid)
                mean = row["holdout_scalars"].get(f"{prefix}_mean")
                assert mean == (pytest.approx(np.mean(valid)) if valid else None)
            read_traces("forecast_calibration_over_horizon/mse_vs_variance")
            if media_error:
                read_traces("forecast_calibration_over_horizon/coverage_1sigma")
                nll = np.array(read_traces("sampled_predictive_nll/over_horizon")[0]["y"])
                density = read_traces("sampled_predictive_nll/relative_density_over_horizon")[0]["y"]
                assert density == pytest.approx(100 * np.exp((nll[0] - nll) / 31))
    for field in ["all_states", *validation.state_field_slices]:
        chart_path = next(plotly.glob(f"val_forecast_mse_over_horizon/{field}_3_*.plotly.json"))
        chart = json.loads(chart_path.read_text())
        assert chart["layout"]["yaxis"]["type"] == "log"
        assert [trace["name"] for trace in chart["data"]] == ["Step 2", "Step 3"]
        assert len({trace["line"]["color"] for trace in chart["data"]}) == 2
        for step, trace in zip((2, 3), chart["data"], strict=True):
            assert trace["x"] == [1, 2]
            assert trace["y"] == pytest.approx(curves_by_step[step]["all" if field == "all_states" else field]["mse"])


def test_mse_history_keeps_valid_points_after_nonfinite_errors(tmp_path):
    history = [(10, {"all": [1.0, float("nan"), float("inf")]}), (20, {"all": [0.5, 1.0, 2.0]})]
    with wandb.init(mode="offline", dir=str(tmp_path)) as run:
        run.log(mse_over_forecast_steps(history))

    chart = json.loads(next(tmp_path.rglob("*.plotly.json")).read_text())
    assert chart["layout"]["yaxis"]["type"] == "log"
    assert chart["data"][0]["mode"] == "lines+markers"
    assert [trace["y"] for trace in chart["data"]] == [[1.0, None, None], [0.5, 1.0, 2.0]]


def test_waiting_for_render_slot_does_not_spend_render_budget(tmp_path, monkeypatch):
    now = 0.0
    budgets = []

    def wait_for_slot(_lock_fd, deadline):
        nonlocal now
        assert deadline == 180
        now = 159

    def run_renderer(command, _output_log, _lock_fd, deadline):
        nonlocal now
        backend = command[command.index("--renderer") + 1]
        budgets.append((backend, deadline - now))
        if backend == "kit":
            now = deadline
            raise subprocess.TimeoutExpired(command, timeout=budgets[-1][1])
        return 1

    monkeypatch.setattr(video, "_RENDER_LOCK", tmp_path / "render.lock")
    monkeypatch.setattr(video, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(video, "_acquire_render_slot", wait_for_slot)
    monkeypatch.setattr(video, "_run_renderer", run_renderer)
    video.render_evaluation_video(
        tmp_path / "render.py",
        tmp_path / "eval_step_001000.pt",
        tmp_path / "videos",
        scenarios=["random"],
        device=torch.device("cpu"),
        renderer="auto",
        timeout_seconds=180,
    )
    assert budgets == [("kit", 120), ("newton", 60)]


@pytest.mark.parametrize("renderer", ["kit", "auto"])
def test_video_waits_for_shared_slot_and_kills_process_group_on_timeout(tmp_path, monkeypatch, renderer):
    lock = tmp_path / "render.lock"
    monkeypatch.setattr(video, "_RENDER_LOCK", lock)
    worker = tmp_path / "grandchild.pid"
    script = tmp_path / "render.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "if sys.argv[sys.argv.index('--renderer') + 1] == 'newton':\n"
        "    output_dir = Path(sys.argv[sys.argv.index('--output_dir') + 1])\n"
        "    (output_dir / 'newton.mp4').write_bytes(b'fallback video')\n"
        "    raise SystemExit(0)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(worker)!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )

    def render(timeout):
        return video.render_evaluation_video(
            script,
            tmp_path / "eval_step_000002.pt",
            tmp_path / "videos",
            scenarios=["newton"],
            device=torch.device("cpu"),
            renderer=renderer,
            timeout_seconds=timeout,
        )

    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not render(0.1)
        assert not render(float("nan"))
        assert not worker.exists()

    clips = render(3)
    pid = int(worker.read_text())
    deadline = time.monotonic() + 2
    status = Path(f"/proc/{pid}/stat")
    while status.exists():
        try:
            if status.read_text().split()[2] == "Z":
                break
        except FileNotFoundError:
            break
        assert time.monotonic() < deadline, "Renderer's child is still running after timeout"
        time.sleep(0.02)
    with lock.open() as released:
        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if renderer == "auto":
        assert clips["newton"].read_bytes() == b"fallback video"
    else:
        assert not clips and not list((tmp_path / "videos").glob("*.mp4"))


def test_trainer_sigterm_stops_renderer_and_releases_slot(tmp_path):
    pid_file = tmp_path / "renderer.pid"
    renderer = tmp_path / "render.py"
    renderer.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(20)\n"
    )
    lock = tmp_path / "render.lock"
    trainer = "\n".join(
        (
            "import torch",
            "from pathlib import Path",
            "from adlr_rwm.evaluation import video",
            f"root = Path({str(tmp_path)!r})",
            "video._RENDER_LOCK = root / 'render.lock'",
            "video.render_evaluation_video(",
            "    root / 'render.py', root / 'eval.pt', root / 'output',",
            "    scenarios=['random'], device=torch.device('cpu'), renderer='kit', timeout_seconds=15)",
        )
    )
    with subprocess.Popen([sys.executable, "-c", trainer]) as process:
        deadline = time.monotonic() + 10
        while not pid_file.exists():
            assert process.poll() is None and time.monotonic() < deadline, "Renderer did not start"
            time.sleep(0.02)
        process.terminate()
        assert process.wait(timeout=5) == 143
    with lock.open() as released:
        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not Path(f"/proc/{int(pid_file.read_text())}").exists()
