from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

from adlr_rwm.tasks.lift.mdp.geometry import object_world_height

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_object_on_surface(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    asset_cfg: SceneEntityCfg,
    surface_z: float,
    nominal_height: float,
    clearance: float = 0.002,
    xy_range: dict[str, tuple[float, float]] | None = None,
    yaw_range: tuple[float, float] = (0.0, 0.0),
    velocity_range: dict[str, tuple[float, float]] | None = None,
) -> None:
    """Reset the object so its scaled bottom rests on a horizontal table surface."""
    obj = env.scene[asset_cfg.name]

    object_height = object_world_height(env, nominal_height, asset_cfg)[env_ids]
    default_pose = obj.data.default_root_pose.torch[env_ids].clone()
    default_vel = obj.data.default_root_vel.torch[env_ids].clone()
    num_envs = default_pose.shape[0]

    xy = math_utils.sample_uniform_from_ranges(xy_range or {}, ("x", "y"), num_envs, device=env.device)
    yaw = math_utils.sample_uniform(yaw_range[0], yaw_range[1], (num_envs,), device=env.device)
    zero = torch.zeros_like(yaw)
    yaw_quat = math_utils.quat_from_euler_xyz(zero, zero, yaw)

    positions = default_pose[:, :3] + env.scene.env_origins[env_ids]
    positions[:, :2] += xy
    positions[:, 2] = surface_z + 0.5 * object_height + clearance

    orientations = math_utils.quat_mul(default_pose[:, 3:7], yaw_quat)
    velocities = default_vel + math_utils.sample_uniform_from_ranges(
        velocity_range or {}, ("x", "y", "z", "roll", "pitch", "yaw"), num_envs, device=env.device
    )

    obj.write_root_pose_to_sim_index(
        root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )
    obj.write_root_velocity_to_sim_index(root_velocity=velocities, env_ids=env_ids)


def log_motion_diagnostics(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> None:
    """Log policy IK commands, IK joint targets, and resulting joint velocities to TensorBoard."""
    log = env.extras.setdefault("log", {})

    robot = env.scene["robot"]
    arm_term = env.action_manager.get_term("arm_action")

    # 1. Policy outputs: 6D [dx, dy, dz, drx, dry, drz]
    raw_cmd = arm_term.raw_actions # unclipped policy output (N, 6)

    for idx, name in enumerate(['dx', 'dy', 'dz']):
        log[f"Diag_Policy/{name}"] = raw_cmd[:, idx].mean()

    for idx, name in enumerate(['d_rot_x', 'd_rot_y', 'd_rot_z']):
        log[f"Diag_Policy/{name}"] = raw_cmd[:, idx+3].mean()

    arm_ids, arm_names = robot.find_joints("panda_joint.*")
    joint_vel = robot.data.joint_vel[:, arm_ids]

    for idx, name in enumerate(arm_names):
        log[f"Diag_JointVel/{name}_abs"] = joint_vel[:, idx].abs().mean()