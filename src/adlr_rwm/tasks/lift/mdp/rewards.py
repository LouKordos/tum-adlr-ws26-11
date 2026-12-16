from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

# need object heights for correct lifted status flagging
from adlr_rwm.tasks.lift.mdp.observations import object_scale

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def approach_velocity_penalty(
    env: ManagerBasedRLEnv,
    d0: float = 0.20,
    k: float = 30.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_body_name: str = "panda_hand",
) -> torch.Tensor:

    robot = env.scene[asset_cfg.name]
    obj = env.scene[object_cfg.name]
    ee_frame = env.scene["ee_frame"]

    # End-effector position and linear velocity in world frame
    ee_pos = ee_frame.data.target_pos_w[:, 0, :]
    body_ids, _ = robot.find_bodies(ee_body_name)
    ee_vel = robot.data.body_lin_vel_w[:, body_ids[0], :]

    # Object position and linear velocity
    obj_pos = obj.data.root_pos_w
    obj_vel = obj.data.root_lin_vel_w

    # Relative distance and velocity
    distance = torch.linalg.vector_norm(ee_pos - obj_pos, dim=-1)

    relative_velocity = ee_vel - obj_vel
    velocity_squared = torch.sum(relative_velocity**2, dim=-1)

    # Smooth proximity weighting
    proximity = torch.sigmoid(k * (d0 - distance))

    return proximity * velocity_squared


def ee_velocity_l2(
    env: ManagerBasedRLEnv,
    threshold: float = 0.15,
    asset_cfg: SceneEntityCfg | None = None,
    ee_body_name: str = "panda_hand",
    object_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """
    Returns the L2 norm of the excess velocity of the end effector above a specified threshold.
    If EE velocity falls below the threshold, a tensor of zeroes is returned instead.

    """
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")

    robot = env.scene[asset_cfg.name]
    body_ids, _ = robot.find_bodies(ee_body_name)
    ee_speed = torch.linalg.vector_norm(robot.data.body_lin_vel_w[:, body_ids[0], :], dim=-1)

    excess = torch.clamp(ee_speed - threshold, min=0.0)
    norm_l2_excess = excess**2

    return norm_l2_excess


def tcp_table_distance_l2(
    env: ManagerBasedRLEnv,
    min_z: float = 0.012,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Quadratic penalty only when the TCP dips below min_z above the table (z=0.0)."""

    ee_frame = env.scene[ee_frame_cfg.name]
    tcp_z = ee_frame.data.target_pos_w[:, 0, 2]
    violation = torch.clamp(min_z - tcp_z, min=0.0)
    return violation**2


def object_is_lifted(
    env: ManagerBasedRLEnv,
    clearance: float = 0.04,
    base_height: float = 0.06,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for lifting the object above its resting half-height plus clearance."""
    obj: RigidObject = env.scene[object_cfg.name]

    half_heights = 0.5 * base_height * object_scale(env, object_cfg)[:, 2]
    return torch.where(obj.data.root_pos_w.torch[:, 2] > half_heights + clearance, 1.0, 0.0)