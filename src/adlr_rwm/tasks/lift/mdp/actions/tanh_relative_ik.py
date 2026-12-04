from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

from .tanh_relative_ik_cfg import TanhRelativeIKCfg


class TanhRelativeIK(DifferentialInverseKinematicsAction):
    """
    Relative IK action term with a_processed = scale * tanh(a_raw)
    Expected command: 6D changes in position (xyz) + rotation (external rpy)
    
    """

    cfg: TanhRelativeIKCfg

    def process_actions(self, actions: torch.Tensor):
        raw = actions.clone()

        command = actions.clone()
        command[:, 0:3] = self.cfg.pos_scale * torch.tanh(actions[:, 0:3])  # dx, dy, dz (meters)
        command[:, 3:6] = self.cfg.rot_scale * torch.tanh(actions[:, 3:6])  # drx, dry, drz (radians)

        super().process_actions(command)
        # Keep the original, un-squashed policy output for observation/logging terms.
        self._raw_actions[:] = raw
