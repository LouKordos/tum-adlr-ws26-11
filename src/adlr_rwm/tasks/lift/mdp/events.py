from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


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