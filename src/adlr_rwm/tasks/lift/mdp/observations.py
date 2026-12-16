from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_inv, quat_mul, quat_unique

from adlr_rwm.tasks.lift.mdp.geometry import get_object_scale

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_orientation_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Orientation (x, y, z, w) of the object in the robot's root frame."""
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]

    rel_quat = quat_unique(quat_mul(quat_inv(robot.data.root_quat_w.torch), obj.data.root_quat_w.torch))

    return rel_quat


def object_scale(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Observation term exposing the per-environment XYZ scale (num_envs, 3)."""
    return get_object_scale(env, object_cfg)