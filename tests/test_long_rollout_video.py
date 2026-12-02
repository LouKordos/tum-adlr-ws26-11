import json
import math
import runpy
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "visualize_world_model.py"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools are required")
@pytest.mark.parametrize(("selection", "steps"), [("--eval_windows", 32), ("--long_eval_windows", 200)])
def test_scenario_replay_uses_the_saved_window_and_one_forecast(tmp_path, monkeypatch, selection, steps):
    history, start = 3, 5
    recording = tmp_path / "recording.hdf5"
    field = "states/articulation/robot/joint_position"
    values = np.arange(start + history + steps + 1, dtype=np.float32)[:, None]
    with h5py.File(recording, "w") as handle:
        handle.create_dataset(f"data/demo_0/{field}", data=values)
        handle.create_dataset("data/demo_0/actions", data=values)
    (tmp_path / "split.json").write_text(json.dumps({"val": ["recording.hdf5:demo_0"]}))
    checkpoint = {
        "config": {"world_model": {"training": {"dataset": {"data_dir": str(recording), "state_fields": [field]}}}},
        "rollout_windows": {"random": ("demo_0", start)},
    }
    if selection == "--long_eval_windows":
        checkpoint.update(
            rollout_windows={"random": ("demo_0", 0)},
            long_rollout_windows={"random": ("demo_0", start)},
            long_rollout_steps=steps,
        )
    checkpoint_path = tmp_path / "eval.pt"
    torch.save(checkpoint, checkpoint_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--checkpoint",
            str(checkpoint_path),
            selection,
            "--task",
            "fake-task",
            "--window",
            "--device",
            "cpu",
            "--fps",
            "30",
            "--output_dir",
            str(tmp_path),
        ],
    )
    main = runpy.run_path(str(SCRIPT))["main"]
    namespace = main.__globals__

    calls = []

    def forecast(state_windows, action_windows, forecast_steps):
        calls.append(forecast_steps)
        torch.testing.assert_close(state_windows, torch.from_numpy(values[None, start : start + history]))
        torch.testing.assert_close(action_windows, torch.from_numpy(values[None, start : start + history + steps]))
        return SimpleNamespace(mean=action_windows[:, history:] + 500)

    model = SimpleNamespace(history_horizon=history, forecast_horizon=32, forecast=forecast)
    stats = {key: (torch.zeros(1), torch.ones(1)) for key in ("state", "action")}
    visualizer = SimpleNamespace(render_rgb_array=None, set_camera_view=lambda *_: None, is_running=lambda: True)
    sim = SimpleNamespace(render=lambda: None, visualizers=[visualizer])
    env = SimpleNamespace(reset=lambda: None, sim=sim, step_dt=0.02, close=lambda: None)
    namespace.update(
        load_world_model=lambda *_: (model, stats),
        parse_env_cfg=lambda *_, **__: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace()),
        launch_simulation=lambda *_: nullcontext(),
        gym=SimpleNamespace(make=lambda *_, **__: SimpleNamespace(unwrapped=env)),
        make_visualizer_cfg=lambda *_: None,
        _style_ghost_env_newton=lambda *_: None,
    )
    rows = []

    def render_frame(_env, _visualizer, states, row):
        if not rows:
            positions = states["articulation"]["robot"]["joint_position"][:, :, 0]
            expected = torch.from_numpy(values[start : start + history + steps, 0])
            torch.testing.assert_close(positions[:, 0], expected)
            torch.testing.assert_close(positions[:history, 1], expected[:history])
            torch.testing.assert_close(positions[history:, 1], expected[history:] + 500)
        rows.append(row)
        return np.ones((32, 32, 3), dtype=np.uint8)

    namespace["render_frame"] = render_frame
    main()
    assert calls == [steps]
    assert rows[-1] == history + steps - 1
    frames = math.ceil((history + steps - 1) * 30 / 50) + 1
    assert len(rows) == frames
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=r_frame_rate,nb_frames",
            "-of",
            "json",
            str(tmp_path / "random.mp4"),
        ],
        text=True,
    )
    assert json.loads(probe)["streams"] == [{"r_frame_rate": "30/1", "nb_frames": str(frames)}]
