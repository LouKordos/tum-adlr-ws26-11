from __future__ import annotations

from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass


@configclass
class ClippedRelativeIKCfg(DifferentialInverseKinematicsActionCfg):
    """Configuration for the clipped relative IK action term.

    The action term is referenced by import path instead of being imported directly.
    This keeps the term module (and its ``pxr`` import) out of the pre-SimulationApp
    import path; importing ``pxr`` too early loads the wrong USD build.
    """

    class_type: type[ActionTerm] | str = "{DIR}.clipped_relative_ik:ClippedRelativeIK"
    pos_clip: tuple[float, float] = (-0.05, 0.05)
    rot_clip: tuple[float, float] = (-0.1, 0.1)
