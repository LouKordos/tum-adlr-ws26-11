from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_inv, quat_mul, quat_unique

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
    """Per-environment XYZ scale (num_envs, 3) set at prestartup."""

    # Cache the shapes once so we don't have to loop over the whole thing at every iteration
    if not hasattr(env, "_cached_object_scale"):

        # Need to import this here so Isaac Sim doesn't freak out
        from pxr import UsdGeom

        scales = []
        for env_path in env.scene.env_prim_paths:
            prim = env.scene.stage.GetPrimAtPath(f"{env_path}/Object")
            xform = UsdGeom.Xformable(prim)
            scale = (1.0, 1.0, 1.0)
            for op in xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    scale = tuple(op.Get())
                    break
            scales.append(scale)
        env._cached_object_scale = torch.tensor(scales, device=env.device, dtype=torch.float32)
        # print(env._cached_object_scale)
        
    return env._cached_object_scale