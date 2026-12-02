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
from adlr_rwm.evaluation import evaluate, pick_rollout_scenarios, video
from adlr_rwm.evaluation.plots import mse_over_forecast_steps, rollout_scenario_indices
from adlr_rwm.models import SystemDynamicsEnsemble

REPO_ROOT = Path(__file__).resolve().parents[1]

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
windows = checkpoint['long_rollout_windows' if args.long_eval_windows else 'rollout_windows']
if args.long_eval_windows:
    assert checkpoint['long_rollout_steps'] == 6
    assert checkpoint['config']['world_model']['forecast_horizon'] == 2
assert set(windows) == {'lift_off', 'in_motion', 'impact', 'random'}
path = args.output_dir / 'random.mp4'
if args.renderer == 'kit' and args.eval_windows and '000003' in args.checkpoint.name:
    raise SystemExit(0)  # Renderer shut down without a clip.
if args.renderer == 'kit' or (args.eval_windows and '000003' in args.checkpoint.name):
    path.write_bytes(b'partial render')
    raise SystemExit(1)
subprocess.run([
    'ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
    f'color=red:s={args.width}x{args.height}:r={args.fps}', '-frames:v', '2',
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
    if 'val/mse' in data or 'test/mse' in data:
        row = {key: data[key] for key in ('val/mse', 'test/mse') if key in data}
        row['step'] = step
        row['videos'] = sorted(key.split('/')[1] for key, value in data.items() if isinstance(value, wandb.Video))
        row['plots'] = sorted(key.split('/')[1] for key in data if key.startswith('val_rollout_trajectory_plots/'))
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


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools are required")
@pytest.mark.parametrize("media_error", [False, True])
def test_training_retains_every_eval_and_logs_only_finished_video(tmp_path, media_error):
    recording = tmp_path / "recording.hdf5"
    with h5py.File(recording, "w") as handle:
        for index in range(10):
            handle.create_group(f"data/demo_{index}")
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
        [sys.executable, str(wrapper), str(trainer), *opts],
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
    assert (run_dir / "best.pt").exists() and (run_dir / "epoch_0001.pt").exists()

    history = [json.loads(line) for line in log_path.read_text().splitlines()]
    val_rows = {row["step"]: row for row in history if "val/mse" in row}
    for snapshot in (first, final):
        assert val_rows[snapshot["step"]]["val/mse"] == pytest.approx(snapshot["val"]["mse"])
    scenarios = ["impact", "in_motion", "lift_off", "random"]
    assert val_rows[2]["plots"] == val_rows[3]["plots"] == scenarios
    assert val_rows[2]["videos"] == ([] if media_error else scenarios) and not val_rows[3]["videos"]
    assert all(row["calibration"] == media_error and row["per_step"] for row in val_rows.values())
    assert all((row["predictive_nll"] is not None) == media_error for row in val_rows.values())
    assert all(not row["holdout_windows"] for row in val_rows.values())
    kinds = ("aleatoric", "epistemic") if media_error else ("epistemic",)
    for row in history:
        split_name = "val" if "val/mse" in row else "test"
        assert row["spearman"].keys() == {
            f"{split_name}_uncertainty_error_spearman_by_forecast_step/{kind}_step_{step}"
            for kind in kinds
            for step in (1, 2)
        }
        assert not row["spearman_summary"]
    post_training = next(row for row in history if "test/mse" in row)
    scopes = [(f"val_scenario_{scenario}", 2) for scenario in scenarios]
    if media_error:
        scopes += [(f"val_long_6_steps_{scenario}", 6) for scenario in scenarios]
    assert post_training["holdout_windows"].keys() == {f"{scope}/windows" for scope, _ in scopes}
    best_step = torch.load(run_dir / "best.pt", map_location="cpu")["step"]
    assert not any("_by_forecast_step/" in key for key in post_training["holdout_scalars"])
    for scope, _ in scopes:
        assert f"{scope}/mse" in post_training["holdout_scalars"]
        assert post_training["holdout_scalars"][f"{scope}/checkpoint_step"] == best_step
        assert f"{scope}/uncertainty_error_spearman_summary/epistemic_valid_steps" in post_training["holdout_scalars"]
    if not media_error:
        assert "no complete windows for 250 forecast steps" in execution.stdout
    assert first["rollout_windows"] == final["rollout_windows"]
    for demo, start in first["rollout_windows"].values():
        assert f"{recording.name}:{demo}" in split["val"] and demo != short_demo and 0 <= start <= 8
    assert any("test/mse" in row for row in history)
    clips = list((run_dir / "videos").rglob("*.mp4"))
    short_clips = [clip for clip in clips if clip.parent.name == "step_000002"]
    long_clips = [clip for clip in clips if clip.parent.name == "long_6_steps"]
    assert sorted(clip.stem for clip in short_clips) == scenarios
    assert sorted(clip.stem for clip in long_clips) == (scenarios if media_error else [])
    assert len(clips) == len(short_clips) + len(long_clips)
    assert (run_dir / "videos/step_000003/newton.log").exists()
    media_clips = list(run_dir.glob("wandb/offline-run-*/files/media/videos/**/*.mp4"))
    if media_error:
        assert post_training["videos"] == scenarios
        assert all(clip.parent.name == "val_long_6_steps_rollout_videos" for clip in media_clips)
        assert "could not copy the video into W&B media storage" in execution.stdout
        saved = torch.load(next(run_dir.glob("eval_long_6_step_*.pt")), map_location="cpu")
        best_state = torch.load(run_dir / "best.pt", map_location="cpu")
        torch.testing.assert_close(saved["model"], best_state["model"])
        assert saved["step"] == best_state["step"]
        assert saved["long_rollout_steps"] == 6 and "optimizer" not in saved
        assert sorted(saved["long_rollout_windows"]) == scenarios
        for demo, start in saved["long_rollout_windows"].values():
            assert f"{recording.name}:{demo}" in split["val"] and demo != short_demo and 0 <= start <= 4
    else:
        assert not post_training["videos"]
        assert not list(run_dir.glob("eval_long_*.pt"))
    assert len(media_clips) == len(scenarios)
    assert all(media_clip.read_bytes() == short_clips[0].read_bytes() for media_clip in media_clips)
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
    if media_error:
        long_validation = validation.with_forecast_horizon(6)
        indices = torch.randperm(len(long_validation), generator=torch.Generator().manual_seed(0))[:16].sort().values
        long_pool = [long_validation[int(index)] for index in indices]
        states = torch.stack([window["state"] for window in long_pool])
        actions = torch.stack([window["action"] for window in long_pool])
        choices = rollout_scenario_indices(states, validation.state_field_slices, 6, 2)
        assert saved["long_rollout_windows"] == {
            name: long_validation.window_location(int(indices[chosen[0]])) for name, chosen in choices.items()
        }
        chosen = choices["random"]
        state_mean, state_std = saved["normalization"]["state"]
        action_mean, action_std = saved["normalization"]["action"]
        actual = (states[chosen] - state_mean) / state_std
        model = SystemDynamicsEnsemble(OmegaConf.create(saved["config"]["world_model"]))
        model.load_state_dict(saved["model"])
        model.eval()
        with torch.no_grad():
            predicted = model.forecast(actual, (actions[chosen] - action_mean) / action_std, steps=6).mean
        assert post_training["holdout_scalars"]["val_long_6_steps_random/mse"] == pytest.approx(
            (predicted - actual[:, 2:]).square().mean().item()
        )
    val_indices = (
        torch.randperm(len(validation), generator=torch.Generator().manual_seed(0))[:17].sort().values.tolist()
    )
    val_subset = Subset(validation, val_indices)
    pool_indices = (
        torch.randperm(len(val_subset), generator=torch.Generator().manual_seed(0))[:16].sort().values.tolist()
    )
    pool = [val_subset[index] for index in pool_indices]
    expected_plots = pick_rollout_scenarios(
        torch.stack([window["state"] for window in pool]),
        torch.stack([window["action"] for window in pool]),
        validation.state_field_slices,
        num_windows=2,
        history_horizon=2,
    )
    with h5py.File(recording, "r") as handle:
        for scenario, (demo, start) in first["rollout_windows"].items():
            recorded = handle[f"data/{demo}/{DEFAULT_STATE_FIELDS[0]}"][start : start + 4]
            np.testing.assert_array_equal(expected_plots[scenario][0][0, :, :9], recorded)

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
        curves_by_step[snapshot["step"]] = curves
        expected_growth = {
            "all_states" if field == "all" else field: curve["mse"][-1] / curve["mse"][0]
            for field, curve in curves.items()
        }
        assert val_rows[snapshot["step"]]["growth"] == pytest.approx(expected_growth)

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
    assert {path.name for path in plotly.iterdir() if "_scenario_" in path.name or "_long_" in path.name} == {
        scope for scope, _ in scopes
    }
    for scope, steps in scopes:
        assert list((plotly / scope).rglob("*_3_*.plotly.json"))
        assert not list((plotly / scope).rglob("*_2_*.plotly.json"))

        def read_curve(name, scope=scope, steps=steps):
            path = next(plotly.glob(f"{scope}/{name}_3_*.plotly.json"))
            traces = json.loads(path.read_text())["data"]
            if name.startswith("forecast_mse_over_horizon/"):
                assert [trace["name"] for trace in traces] == [f"Step {best_step}"]
            trace = traces[0]
            assert trace["x"] == list(range(1, steps + 1))
            return trace["y"]

        read_curve("forecast_mse_over_horizon/robot_joint_position")
        read_curve("mse_growth_over_horizon/growth_curves")
        spearman_path = next(
            plotly.glob(f"{scope}/uncertainty_error_spearman_by_forecast_step/over_horizon_3_*.plotly.json")
        )
        for trace in json.loads(spearman_path.read_text())["data"]:
            assert trace["x"] == list(range(1, steps + 1))
            valid = [value for value in trace["y"] if value is not None]
            prefix = f"{scope}/uncertainty_error_spearman_summary/{trace['name'].lower()}"
            assert post_training["holdout_scalars"][f"{prefix}_valid_steps"] == len(valid)
            mean = post_training["holdout_scalars"].get(f"{prefix}_mean")
            assert mean == (pytest.approx(np.mean(valid)) if valid else None)
        read_curve("forecast_calibration_over_horizon/mse_vs_variance")
        if media_error:
            read_curve("forecast_calibration_over_horizon/coverage_1sigma")
            nll = np.array(read_curve("sampled_predictive_nll/over_horizon"))
            density = read_curve("sampled_predictive_nll/relative_density_over_horizon")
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
