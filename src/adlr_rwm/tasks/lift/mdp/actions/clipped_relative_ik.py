from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

from .clipped_relative_ik_cfg import ClippedRelativeIKCfg


class ClippedRelativeIK(DifferentialInverseKinematicsAction):
    """
    Differential IK action term that clips 6D relative [dx, dy, dz, drx, dry, drz] commands.
    Implemented here due to a bug in the soruce code, where the clipping dictionary keys are matched against joint names.

    """

    cfg: ClippedRelativeIKCfg

    def process_actions(self, actions: torch.Tensor):
        raw = actions.clone()
        clipped = actions.clone()
        clipped[:, 0:3].clamp_(*self.cfg.pos_clip)  # dx, dy, dz (meters)
        clipped[:, 3:6].clamp_(*self.cfg.rot_clip)  # drx, dry, drz (radians)
        super().process_actions(clipped)
        # Keep unclipped policy output for observation terms like last_action
        self._raw_actions[:] = raw
