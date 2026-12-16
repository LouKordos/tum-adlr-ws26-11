from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def get_object_scale(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Per-environment XYZ USD scale of the object (num_envs, 3).

    Randomization happens as a `prestartup` event, so the USD scale is final by the
    time this is first called. The result is cached on the env because reading the
    stage per step is expensive; all consumers see the same values.
    """
    if not hasattr(env, "_cached_object_scale"):
        # Local import: pxr/UsdGeom is only safe once the simulator is up.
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

    return env._cached_object_scale


def object_world_height(
    env: ManagerBasedRLEnv,
    nominal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Actual object height per environment after scale randomization."""
    return nominal_height * get_object_scale(env, object_cfg)[:, 2]
