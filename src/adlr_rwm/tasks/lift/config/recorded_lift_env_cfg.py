from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp import JointPositionToLimitsActionCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import CurriculumTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_tasks.contrib.lift import lift_env_cfg
from isaaclab_tasks.contrib.lift.config.franka.ik_abs_env_cfg import FrankaCubeLiftEnvCfg

from adlr_rwm.tasks.lift.mdp.actions import ClippedRelativeIKCfg
from adlr_rwm.tasks.lift.mdp.curriculums import linear_reward_weight
from adlr_rwm.tasks.lift.mdp.success import lift_success


@configclass
class RecordedLiftTerminationsCfg(lift_env_cfg.TerminationsCfg):
    # Needed so that RecorderManager automatically labels successful and failed trajectories
    # We call it success because that is how it's parsed by the recorder manager, and set time_out = True
    # because that makes it set truncated instead of terminated. This makes sense because it is only True on the last
    # timestep, so that the lifted cube actually has to *stay* lifted.
    success = TerminationTermCfg(func=lift_success, time_out=True)


@configclass
class RecordedLiftCurriculumCfg:
    """Curriculum terms for the MDP."""

    joint_vel_curriculum = CurriculumTermCfg(
        func=linear_reward_weight,
        params={
            "term_name": "joint_vel",
            "start_weight": -1e-4,
            "end_weight": -2e-1,
            "start_step": 0,
            "end_step": 150_000,
        },
    )

    action_rate_curriculum = CurriculumTermCfg(
        func=linear_reward_weight,
        params={
            "term_name": "action_rate",
            "start_weight": -1e-4,
            "end_weight": -1e-1,
            "start_step": 0,
            "end_step": 150_000,
        },
    )


@configclass
class RecordedActionsCfg(lift_env_cfg.ActionsCfg):
    # Discrete -> continuous gripper.
    # Raw action in [-1, 1] maps linearly onto the finger joint limits [0, 0.04].
    # +1 is still fully open (0.04) and -1 still fully closed (0.0)
    gripper_action: JointPositionToLimitsActionCfg = JointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=["panda_finger_joint1"],
        scale=1.0,
        rescale_to_limits=True,
    )

    # Use relative pose commands for the IK controller instead of absolute and add clipping.
    # Clipping is applied to the 6D [pos, rot] command coming from the policy.
    arm_action = ClippedRelativeIKCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
        pos_clip = (-0.05, 0.05),  # Max 5 cm translation per step
        rot_clip = (-0.1, 0.1),    # Max 0.1 rad rotation per axis per step
    )


@configclass
class RecordedLiftEnvCfg(FrankaCubeLiftEnvCfg):
    # No recorder here: PPO training uses this task too and must not write a dataset. collect.py enables it.
    terminations: object = RecordedLiftTerminationsCfg()
    curriculum: object = RecordedLiftCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # Parent __post_init__ installs its own arm/gripper terms; replace them afterward.
        self.actions = RecordedActionsCfg()

        self.rewards.object_goal_tracking.weight = 35
        self.rewards.object_goal_tracking_fine_grained.weight = 25
        self.rewards.lifting_object.weight = 15
