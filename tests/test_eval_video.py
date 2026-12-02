import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from adlr_rwm.data.dataset import DEFAULT_STATE_FIELDS, RWMDataset
from adlr_rwm.data.split import make_split
from adlr_rwm.evaluation import evaluate, video
from adlr_rwm.models import SystemDynamicsEnsemble

REPO_ROOT = Path(__file__).resolve().parents[1]

# Exercise the real child process boundary and encoder without needing a graphics context in the test.
RENDERER = """
import argparse
import os
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--device', required=True)
parser.add_argument('--mode', default='chunked')
parser.add_argument('--renderer', required=True)
parser.add_argument('--split', required=True)
parser.add_argument('--episodes', required=True, nargs='+')
parser.add_argument('--output_dir', type=Path, required=True)
parser.add_argument('--width', required=True, type=int)
parser.add_argument('--height', required=True, type=int)
parser.add_argument('--fps', required=True, type=int)
args = parser.parse_args()
assert args.checkpoint.is_file() and (args.checkpoint.parent / 'split.json').is_file()
assert args.split == 'val' and args.episodes == [os.environ['TEST_EPISODE']]
assert args.device == 'cpu' and args.mode == 'chunked'
assert (args.width, args.height, args.fps) == (1280, 720, 30)
print(args.renderer, args.checkpoint.name, flush=True)
args.output_dir.mkdir(parents=True, exist_ok=True)
path = args.output_dir / f'val_{args.episodes[0]}.mp4'
if args.renderer == 'kit' and '000003' in args.checkpoint.name:
    raise SystemExit(0)  # Renderer shut down without a clip.
if args.renderer == 'kit' or '000003' in args.checkpoint.name:
    path.write_bytes(b'partial render')
    raise SystemExit(1)
subprocess.run([
    'ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
    f'color=red:s={args.width}x{args.height}:r={args.fps}', '-frames:v', '2',
    '-c:v', 'libx264', '-threads', '1', str(path),
], check=True)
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
    if 'val_rollouts/video' in data and os.environ['TEST_MEDIA_ERROR'] == '1':
        raise OSError('could not copy the video into W&B media storage')
    log(self, data, step=step, **kwargs)
    if 'val/mse' in data or 'test/mse' in data:
        row = {key: data[key] for key in ('val/mse', 'test/mse') if key in data}
        row['step'] = step
        row['video'] = isinstance(data.get('val_rollouts/video'), wandb.Video)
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
    short_demo, expected_demo = (episode.split(":")[1] for episode in split["val"][:2])
    rng = np.random.default_rng(42)
    with h5py.File(recording, "a") as handle:
        for name, episode in handle["data"].items():
            length = 3 if name == short_demo else 12
            for field, dims in zip((*DEFAULT_STATE_FIELDS, "actions"), (9, 9, 7, 6, 8), strict=True):
                episode[field] = rng.normal(size=(length, dims)).astype(np.float32)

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
    opts = [
        f"hydra.run.dir={run_dir}",
        "device=cpu",
        "world_model.history_horizon=2",
        "world_model.forecast_horizon=2",
        "world_model.ensemble_size=2",
        "world_model.base.hidden_size=8",
        "world_model.base.num_layers=1",
        "world_model.state_head.mean.hidden_dims=[8]",
        "world_model.state_head.logstd=null",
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
            "loss.type=mse",
            "checkpoint.interval=1",
            "logging.eval_interval=2",
            "logging.log_interval=1",
            "logging.sampled_eval.windows=0",
            "logging.rollout_plots.num_windows=0",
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
            "TEST_EPISODE": expected_demo,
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
    assert val_rows[2]["video"] == (not media_error) and not val_rows[3]["video"]
    assert any("test/mse" in row for row in history)
    clips = list((run_dir / "videos").rglob("*.mp4"))
    assert len(clips) == 1 and clips[0].parent.name == "step_000002"
    assert (run_dir / "videos/step_000003/newton.log").exists()
    media_clips = list(run_dir.glob("wandb/offline-run-*/files/media/videos/**/*.mp4"))
    if media_error:
        assert not media_clips
        assert "could not copy the video into W&B media storage" in execution.stdout
    else:
        (media_clip,) = media_clips
        assert media_clip.read_bytes() == clips[0].read_bytes()
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(clips[0])],
        text=True,
        timeout=10,
    )
    assert json.loads(probe)["streams"][0] == {"width": 1280, "height": 720, "r_frame_rate": "30/1"}

    validation = RWMDataset(recording, 2, 2, included_episodes=split["val"])
    batches = list(islice(DataLoader(validation, batch_size=4), 3))
    for snapshot in (first, final):
        model = SystemDynamicsEnsemble(OmegaConf.create(snapshot["config"]["world_model"]))
        model.load_state_dict(snapshot["model"])

        def normalize(batch, stats=snapshot["normalization"]):
            state_mean, state_std = stats["state"]
            action_mean, action_std = stats["action"]
            return (batch["state"] - state_mean) / state_std, (batch["action"] - action_mean) / action_std

        metrics, _ = evaluate(model, batches, normalize, "mse", {"state": 1}, validation.state_field_slices)
        assert metrics["mse"] == pytest.approx(val_rows[snapshot["step"]]["val/mse"])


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
            episode="demo_0",
            device=torch.device("cpu"),
            renderer=renderer,
            timeout_seconds=timeout,
        )

    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert render(0.1) is None
        assert not worker.exists()

    fallback_clip = render(3)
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
        assert fallback_clip is not None and fallback_clip.read_bytes() == b"fallback video"
    else:
        assert fallback_clip is None and not list((tmp_path / "videos").glob("*.mp4"))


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
            "    episode='demo_0', device=torch.device('cpu'), renderer='kit', timeout_seconds=15)",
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
