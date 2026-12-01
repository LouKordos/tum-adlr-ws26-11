"""
Script to collect trajectories using checkpoints from a pretrained RL policy.

Example:

    uv run python scripts/collect_with_policy.py --headless \
        --num_envs 64 --ckpt_path logs/rsl_rl/franka_lift/...

"""

import argparse
import importlib.metadata
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "recordings"
TASK_NAME = "ADLR-Lift-Cube-Franka-IK-Abs"

parser = argparse.ArgumentParser(description="Data collection using checkpoints from a pretrained RL policy.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument(
    "--ckpt_path",
    type=Path,
    nargs="+",
    required=True,
    help=(
        "One or more RL policy checkpoints or directories containing checkpoints. "
        "Sampled randomly from the provided files to diversify the generated data."
    ),
)
parser.add_argument(
    "--ckpt_switch_steps",
    type=int,
    default=None,
    help=(
        "Switch to a new randomly sampled checkpoint every N steps when multiple checkpoints are given. "
        "Defaults to one episode length; set to 0 to keep a single randomly chosen checkpoint for the entire run."
    ),
)
parser.add_argument(
    "--dataset_dir",
    type=Path,
    default=DEFAULT_DATASET_DIR,
    help="Directory in which recorded HDF5 datasets are stored.",
)
parser.add_argument(
    "--stats_interval",
    type=float,
    default=10.0,
    help="Wall-clock seconds between collection statistics (default: 10). Must be positive.",
)
parser.add_argument(
    "--num_episodes",
    type=int,
    default=1_000_000,
    help="Stop after at least this many completed episodes, including failures (default: 1000000).",
)

add_launcher_args(parser)
# parse the arguments, forwarding unrecognized ones as Hydra-style task config overrides
args_cli, hydra_overrides = parser.parse_known_args()
if not math.isfinite(args_cli.stats_interval) or args_cli.stats_interval <= 0:
    parser.error("--stats_interval must be a finite positive number")
if args_cli.num_episodes <= 0:
    parser.error("--num_episodes must be a positive integer")
if args_cli.ckpt_switch_steps is not None and args_cli.ckpt_switch_steps < 0:
    parser.error("--ckpt_switch_steps must be a non-negative integer")

import gymnasium as gym
import torch
from isaaclab.envs.mdp.recorders import ActionStateRecorderManagerCfg
from isaaclab.managers.recorder_manager import DatasetExportMode
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

import adlr_rwm.tasks  # noqa: F401
from adlr_rwm.tasks.lift.config.recorded_lift_env_cfg import RecordedLiftEnvCfg


def resolve_checkpoints(ckpt_inputs: list[Path]) -> list[Path]:
    """Resolve file and directory inputs into a deduplicated list of .pt checkpoint paths."""
    resolved: list[Path] = []
    for raw_path in ckpt_inputs:
        path = raw_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        if path.is_file():
            resolved.append(path)
        elif path.is_dir():
            direct_pts = sorted(path.glob("*.pt"))
            resolved.extend(direct_pts if direct_pts else sorted(path.rglob("*.pt")))

    # Deduplicate while preserving deterministic order
    unique_ckpts = list(dict.fromkeys(resolved))
    if not unique_ckpts:
        raise FileNotFoundError(f"No .pt checkpoint files found in: {ckpt_inputs}")
    return unique_ckpts


def load_policy_checkpoint(runner: OnPolicyRunner, ckpt_path: Path, device: torch.device | str):
    """Load checkpoint weights (and observation normalizer stats) into the runner and return inference policy."""
    runner.load(str(ckpt_path))
    return runner.get_inference_policy(device=device)


def main():
    ckpt_paths = resolve_checkpoints(args_cli.ckpt_path)

    env_cfg: RecordedLiftEnvCfg = parse_env_cfg(
        TASK_NAME,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        overrides=hydra_overrides,
    )
    agent_cfg = load_cfg_from_registry(TASK_NAME, "rsl_rl_cfg_entry_point")

    # The recorder stores env_cfg.env_name in the dataset (data.attrs["env_args"]["env_name"]), so tools like
    # scripts/visualize_world_model.py know which task to play the episodes back in.
    env_cfg.env_name = TASK_NAME

    dataset_dir = args_cli.dataset_dir.expanduser().resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    dataset_filename = f"franka_lift_rl_envs_{env_cfg.scene.num_envs}_{timestamp}"

    # Record the initial state, the actions and the states after every step of every episode (successful or not).
    # The recorder is enabled here and not in RecordedLiftEnvCfg, because PPO training uses the same task and must not
    # write a dataset.
    env_cfg.recorders = ActionStateRecorderManagerCfg(
        dataset_compression=True,
        dataset_export_mode=DatasetExportMode.EXPORT_ALL,
    )
    recorders_cfg = env_cfg.recorders
    recorders_cfg.dataset_export_dir_path = str(dataset_dir)
    recorders_cfg.dataset_filename = dataset_filename

    dataset_path = dataset_dir / f"{dataset_filename}.hdf5"

    # The HDF5 handler uses write mode, so never overwrite an existing dataset
    if dataset_path.exists():
        raise FileExistsError(f"Dataset already exists: {dataset_path}")

    rng = random.Random(env_cfg.seed)
    print(f"[INFO] Found {len(ckpt_paths)} checkpoint(s).", flush=True)
    print(f"[INFO] Recording dataset to: {dataset_path}", flush=True)

    with launch_simulation(env_cfg, args_cli):
        # RslRlVecEnvWrapper calls reset() on initialization
        env = gym.make(TASK_NAME, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)
        base_env = env.unwrapped
        recorder = base_env.recorder_manager
        log_stats = None

        try:
            runner_cfg = agent_cfg.default if hasattr(agent_cfg, "default") else agent_cfg
            # Sanitize deprecated fields (like 'stochastic') before converting to dict
            installed_version = importlib.metadata.version("rsl-rl-lib")
            runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, installed_version)
            runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)

            current_ckpt = rng.choice(ckpt_paths)
            policy = load_policy_checkpoint(runner, current_ckpt, device=base_env.device)
            print(f"[INFO] Loaded initial checkpoint: {current_ckpt.name}", flush=True)

            switch_steps = (
                args_cli.ckpt_switch_steps
                if args_cli.ckpt_switch_steps is not None
                else int(base_env.max_episode_length)
            )

            # Start timing after initialization. One vector step generates num_envs transitions.
            started_at = last_stats_at = time.perf_counter()
            steps = last_stats_steps = last_stats_episodes = 0

            def log_stats(final: bool = False):
                nonlocal last_stats_at, last_stats_steps, last_stats_episodes
                now = time.perf_counter()
                if not final and now - last_stats_at < args_cli.stats_interval:
                    return

                elapsed = max(now - started_at, 1e-9)
                interval = max(now - last_stats_at, 1e-9)
                num_envs = base_env.num_envs
                successes = recorder.exported_successful_episode_count
                failures = recorder.exported_failed_episode_count
                episodes = successes + failures
                success_rate = f"{100 * successes / episodes:.1f}%" if episodes else "n/a"
                recent_rate = (steps - last_stats_steps) * num_envs / interval
                average_rate = steps * num_envs / elapsed
                episode_rate = 60 * episodes / elapsed
                file_mib = dataset_path.stat().st_size / (1024 * 1024) if dataset_path.exists() else 0.0
                label = "FINAL" if final else "STATS"
                print(
                    f"[{label}] elapsed={elapsed:.1f}s | env_steps={steps * num_envs:,} | "
                    f"steps/s={recent_rate:,.0f} recent, {average_rate:,.0f} avg | "
                    f"sim_time/env={steps * base_env.step_dt:.1f}s | "
                    f"exported_episodes={episodes:,}/{args_cli.num_episodes:,} (+{episodes - last_stats_episodes:,}, "
                    f"{episode_rate:.1f}/min avg) | "
                    f"success={successes:,}/{episodes:,} ({success_rate}), failed={failures:,} | "
                    f"file={file_mib:.1f} MiB | ckpt={current_ckpt.name}",
                    flush=True,
                )
                last_stats_at, last_stats_steps, last_stats_episodes = now, steps, episodes

            obs_out = env.get_observations()
            obs = obs_out[0] if isinstance(obs_out, tuple) else obs_out

            while base_env.sim.is_running():
                # Periodically rotate to another random checkpoint from the pool
                if len(ckpt_paths) > 1 and switch_steps > 0 and steps > 0 and steps % switch_steps == 0:
                    candidates = [p for p in ckpt_paths if p != current_ckpt]
                    current_ckpt = rng.choice(candidates)
                    policy = load_policy_checkpoint(runner, current_ckpt, device=base_env.device)
                    print(f"[INFO] Switched checkpoint -> {current_ckpt.name}", flush=True)

                with torch.inference_mode():
                    actions = policy(obs)
                    obs, _, _, _ = env.step(actions)
                    steps += 1

                    # Auto-reset exports finished episodes before step() returns. These counters persist across resets.
                    num_completed_episodes = (
                        recorder.exported_successful_episode_count + recorder.exported_failed_episode_count
                    )
                    if num_completed_episodes >= args_cli.num_episodes:
                        print(
                            f"[INFO] Episode target reached: {num_completed_episodes:,}/{args_cli.num_episodes:,}.",
                            flush=True,
                        )
                        break

                log_stats()

        except KeyboardInterrupt:
            print("\n[INFO] Dataset collection interrupted.")

        finally:
            try:
                if log_stats is not None:
                    log_stats(final=True)
            finally:
                env.close()  # Close the environment so the recorder can finalize its HDF5 file
                print(f"[INFO] Dataset file closed: {dataset_path}")


if __name__ == "__main__":
    main()