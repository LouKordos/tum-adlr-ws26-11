"""Run the Isaac Lab video renderer without importing Isaac Lab into training."""

import fcntl
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Collection
from contextlib import contextmanager, suppress
from pathlib import Path

import torch

log = logging.getLogger(__name__)
# Kit and OpenGL can select graphics devices independently of CUDA device numbering.
_RENDER_LOCK = Path("/tmp") / f"adlr-rwm-render-{os.getuid()}.lock"


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if not 0 < remaining < float("inf"):
        raise TimeoutError("evaluation video has no finite time remaining")
    return remaining


def _acquire_render_slot(lock_fd: int, deadline: float) -> None:
    while True:
        _remaining(deadline)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            time.sleep(min(0.1, _remaining(deadline)))


@contextmanager
def _unwind_on_termination():
    # A scheduler may signal only the trainer. Unwind through the process-group cleanup in that case.
    use_handler = (
        threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    )

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    if use_handler:
        signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        if use_handler:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _run_renderer(command: list[str], output_log: Path, lock_fd: int, deadline: float) -> int:
    with (
        _unwind_on_termination(),
        output_log.open("w") as output,
        subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock_fd,)
        ) as process,
    ):
        try:
            return process.wait(timeout=_remaining(deadline))
        except BaseException:
            # The visualizer runs FFmpeg. End the whole process group before another render can acquire the lock.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise


def render_evaluation_video(
    script: Path,
    checkpoint: Path,
    output_dir: Path,
    *,
    scenarios: Collection[str],
    device: torch.device,
    renderer: str,
    timeout_seconds: float,
    long_eval_windows: bool = False,
    ood: bool = False,
) -> dict[str, Path]:
    """Render the checkpoint's scenario windows in one session and publish the finished clips."""
    expected = {f"{name}.mp4": name for name in scenarios}
    renderers = ("kit", "newton") if renderer == "auto" else (renderer,)
    window_option = "--long_eval_windows" if long_eval_windows else "--eval_windows"
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(_RENDER_LOCK, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
        try:
            _acquire_render_slot(lock_fd, time.monotonic() + timeout_seconds)
            deadline = time.monotonic() + timeout_seconds
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for backend in renderers:
                try_fallback = renderer == "auto" and backend == "kit"
                # Leave Newton part of the render budget even if Kit hangs during startup or capture.
                attempt_deadline = time.monotonic() + 2 * _remaining(deadline) / 3 if try_fallback else deadline
                render_log = output_dir / f"{Path(backend).name}.log"
                log.info("Rendering validation scenarios with %s (%s)", backend, render_log)
                with tempfile.TemporaryDirectory(dir=output_dir) as attempt:
                    # fmt: off
                    command = [
                        sys.executable, str(script), "--checkpoint", str(checkpoint), "--split", "val", window_option,
                        "--device", str(device), "--renderer", backend,
                        "--output_dir", attempt, "--width", "1280", "--height", "720", "--fps", "30",
                    ]
                    # fmt: on
                    if ood:
                        command.append("--ood")
                    try:
                        status = _run_renderer(command, render_log, lock_fd, attempt_deadline)
                    except subprocess.TimeoutExpired:
                        if not try_fallback:
                            raise
                        log.warning("Kit RTX timed out. Trying Newton. See %s", render_log)
                        continue
                    clips = {path.name: path for path in Path(attempt).glob("*.mp4") if path.stat().st_size > 0}
                    if status == 0 and clips.keys() == expected.keys():
                        return {
                            name: clips[filename].replace(output_dir / filename) for filename, name in expected.items()
                        }
                    interrupted = status in {-signal.SIGINT, -signal.SIGTERM, 128 + signal.SIGINT, 128 + signal.SIGTERM}
                    if try_fallback and not interrupted:
                        log.warning(
                            "Kit RTX failed (exit %d, %d clips). Trying Newton. See %s", status, len(clips), render_log
                        )
                        continue
                    log.warning("Evaluation video failed (exit %d, %d clips). See %s", status, len(clips), render_log)
                    return {}
        finally:
            os.close(lock_fd)
    except (OSError, RuntimeError, TypeError, subprocess.SubprocessError) as exc:
        log.warning("Evaluation video for %s failed: %s. See %s", checkpoint.name, exc, output_dir)
    return {}
