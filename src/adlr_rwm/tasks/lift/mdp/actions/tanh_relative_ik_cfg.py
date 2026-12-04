from __future__ import annotations

from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass


@configclass
class TanhRelativeIKCfg(DifferentialInverseKinematicsActionCfg):
    """Configuration for the :class:TanhRelativeIK action term."""

    class_type: type[ActionTerm] | str = "{DIR}.tanh_relative_ik:TanhRelativeIK"

    pos_scale: float = 0.02
    """Maximum position delta per axis in meters (at full saturation)."""

    rot_scale: float = 0.1
    """Maximum rotation delta per axis in radians (at full saturation)."""
