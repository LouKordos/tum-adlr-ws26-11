from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

# need object heights for correct lifted status flagging
from adlr_rwm.tasks.lift.mdp.geometry import object_world_height

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

def object_is_lifted(
    env: ManagerBasedRLEnv,
    clearance: float = 0.02,
    base_height: float = 0.06,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for lifting the object above its resting half-height plus clearance."""
    obj: RigidObject = env.scene[object_cfg.name]

    half_heights = 0.5 * object_world_height(env, base_height, object_cfg)
    return torch.where(obj.data.root_pos_w.torch[:, 2] > half_heights + clearance, 1.0, 0.0)