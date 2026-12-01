from isaaclab.managers import TerminationTermCfg, RewardTermCfg, CurriculumTermCfg
from isaaclab.utils import configclass
from isaaclab_tasks.contrib.lift import lift_env_cfg
from isaaclab_tasks.contrib.lift.config.franka.ik_abs_env_cfg import FrankaCubeLiftEnvCfg

from adlr_rwm.tasks.lift.mdp.success import lift_success
from adlr_rwm.tasks.lift.mdp.rewards import approach_velocity_penalty
from adlr_rwm.tasks.lift.mdp.curriculums import linear_reward_weight


@configclass
class RecordedLiftTerminationsCfg(lift_env_cfg.TerminationsCfg):
    # Needed so that RecorderManager automatically labels successful and failed trajectories
    # We call it success because that is how it's parsed by the recorder manager, and set time_out = True
    # because that makes it set truncated instead of terminated. This makes sense because it is only True on the last
    # timestep, so that the lifted cube actually has to *stay* lifted.
    success = TerminationTermCfg(func=lift_success, time_out=True)


@configclass
class RecordedLiftRewardsConfig(lift_env_cfg.RewardsCfg):
    # The function returns a non-negative squared relative velocity, so the reward
    # weight must be negative for this to act as a penalty.
    velocity_penalty = RewardTermCfg(func=approach_velocity_penalty, weight=-0.1)


@configclass
class RecordedLiftCurriculumCfg:
    """Curriculum terms for the MDP."""

    joint_vel = CurriculumTermCfg(
        func=linear_reward_weight,
        params={
            "term_name": "joint_vel",
            "start_weight": -1e-4,
            "end_weight": -1e-1,
            "start_step": 0,
            "end_step": 100_000,
        },
    )

    action_rate_curriculum = CurriculumTermCfg(
        func=linear_reward_weight,
        params={
            "term_name": "action_rate",
            "start_weight": -1e-4,
            "end_weight": -1e-1,
            "start_step": 0,
            "end_step": 100_000,
        },
    )


@configclass
class RecordedLiftEnvCfg(FrankaCubeLiftEnvCfg):
    # No recorder here: PPO training uses this task too and must not write a dataset. collect.py enables it.
    terminations: object = RecordedLiftTerminationsCfg()
    rewards: object = RecordedLiftRewardsConfig()
    curriculum: object = RecordedLiftCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.rewards.object_goal_tracking.weight = 35
        self.rewards.object_goal_tracking_fine_grained.weight = 25
        self.rewards.action_rate.weight = -1e-3
        self.rewards.joint_vel.weight = -1e-3
