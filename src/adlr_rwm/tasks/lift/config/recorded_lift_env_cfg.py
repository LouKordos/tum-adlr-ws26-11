import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    DifferentialInverseKinematicsActionCfg,
    JointPositionToLimitsActionCfg,
)
from isaaclab.envs.mdp.events import randomize_rigid_body_scale
from isaaclab.envs.mdp.observations import (
    generated_commands,
    joint_pos_rel,
    joint_vel_rel,
    last_action,
)
from isaaclab.envs.mdp.rewards import undesired_contacts
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_tasks.contrib.lift import lift_env_cfg
from isaaclab_tasks.contrib.lift.config.franka.ik_abs_env_cfg import FrankaCubeLiftEnvCfg
from isaaclab_tasks.contrib.lift.mdp.observations import object_position_in_robot_root_frame

from adlr_rwm.tasks.lift.mdp.actions import TanhRelativeIKCfg
from adlr_rwm.tasks.lift.mdp.curriculums import linear_reward_weight
from adlr_rwm.tasks.lift.mdp.events import reset_object_on_surface
from adlr_rwm.tasks.lift.mdp.observations import (
    object_orientation_in_robot_root_frame,
    object_scale,
)
from adlr_rwm.tasks.lift.mdp.success import lift_success
from adlr_rwm.tasks.lift.mdp.rewards import object_is_lifted

# Nominal (unscaled) cube side length.
BASE_OBJECT_HEIGHT = 0.06
# Top of the table cuboid in world coordinates (center is at -0.525, height 1.05).
TABLE_SURFACE_Z = 0.0
SPAWN_CLEARANCE = 0.002

# Range of object scales randomized on reset
SCALE_RANGE = {
    "x": (0.4, 0.8),
    "y": (0.4, 0.8),
    "z": (0.4, 2.4),
}

@configclass
class RecordedLiftTerminationsCfg(lift_env_cfg.TerminationsCfg):
    # Needed so that RecorderManager automatically labels successful and failed trajectories.
    # We call it success because that is how it's parsed by the recorder manager, and set time_out = True
    # because that makes it set truncated instead of terminated. This makes sense because it is only True on the last
    # timestep, so that the lifted cube actually has to *stay* lifted.
    success = TerminationTermCfg(func=lift_success, params={"position_threshold": 0.05}, time_out=True)


@configclass
class RecordedLiftEventCfg(lift_env_cfg.EventCfg):
    randomize_cube_scale = EventTermCfg(
        func=randomize_rigid_body_scale,
        mode="prestartup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "scale_range": SCALE_RANGE
        }
    )

    reset_object_position = EventTermCfg(
        func=reset_object_on_surface,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
            "surface_z": TABLE_SURFACE_Z,
            "nominal_height": BASE_OBJECT_HEIGHT,
            "clearance": SPAWN_CLEARANCE,
            "xy_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25)},
            "yaw_range": (-2.0, 2.0),
            "velocity_range": {},
        },
    )


@configclass
class RecordedLiftCurriculumCfg:
    """Curriculum terms for the MDP."""

    action_rate_curriculum = CurriculumTermCfg(
        func=linear_reward_weight,
        params={
            "term_name": "action_rate",
            "start_weight": -1e-4,
            "end_weight": -0.1,
            "start_step": 50_000,
            "end_step": 150_000,
        },
    )


@configclass
class RecordedLiftActionsCfg(lift_env_cfg.ActionsCfg):
    # Discrete -> continuous gripper.
    # Raw action in [-1, 1] maps linearly onto the finger joint limits [0, 0.04].
    # +1 is still fully open (0.04) and -1 still fully closed (0.0)
    gripper_action: JointPositionToLimitsActionCfg = JointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=["panda_finger_joint1"],
        scale=1.0,
        rescale_to_limits=True,
    )

    # Use relative pose commands for the IK controller instead of absolute and squash them.
    # The policy output is mapped through scale * tanh(raw) on the 6D [pos, rot] command,
    # which bounds the per-step delta and keeps the response linear around the goal.
    arm_action = TanhRelativeIKCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.107)),
        pos_scale=0.05,  # Max translation per step (m)
        rot_scale=0.1,   # Max rotation per axis per step (rad)
    )


@configclass
class RecordedLiftObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=joint_pos_rel)
        joint_vel = ObsTerm(func=joint_vel_rel)
        object_position = ObsTerm(func=object_position_in_robot_root_frame)
        # object_orientation = ObsTerm(func=object_orientation_in_robot_root_frame)
        # object_scale = ObsTerm(func=object_scale)
        target_object_position = ObsTerm(func=generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RecordedLiftEnvCfg(FrankaCubeLiftEnvCfg):
    # No recorder here: PPO training uses this task too and must not write a dataset. collect.py enables it.
    observations: object = RecordedLiftObservationsCfg()
    events: object = RecordedLiftEventCfg()
    terminations: object = RecordedLiftTerminationsCfg()
    curriculum: object = RecordedLiftCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.decimation = 2

        # Required for prestartup USD randomization
        self.scene.replicate_physics = False

        # +---------+
        # | ACTIONS |
        # +---------+
        # Parent __post_init__ installs its own arm/gripper terms; replace them afterward.
        self.actions = RecordedLiftActionsCfg()

        # +---------+
        # | CONTACT |
        # +---------+
        # Enable PhysxContactReportAPI on all rigid body links of the robot and object.
        self.scene.robot.spawn.activate_contact_sensors = True
        self.scene.object.spawn.activate_contact_sensors = True

        # Monitor arm + hand links (excluding panda_link0 base and fingers).
        # Since these links should never touch anything (table or cube), it
        # is enough to monitor net_forces_w_history only.
        self.scene.panda_body_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_(link[1-7]|hand)",
            update_period=0.0,
            history_length=self.decimation,
            # debug_vis=True,
        )

        # Spawn a rigid cuboid instead of the table prop.
        # Done because contacts cannot be filtered against non-rigid body entities.
        self.scene.table = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, -0.525]),
            spawn=sim_utils.CuboidCfg(
                size=(1.5, 1.0, 1.05),
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.01, 0.01, 0.01)),
            ),
        )

        # Monitor contacts between the object and the two gripper fingers
        self.scene.object_contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            update_period=0.0,
            history_length=self.decimation,
            filter_prim_paths_expr=[
                "{ENV_REGEX_NS}/Robot/panda_leftfinger",
                "{ENV_REGEX_NS}/Robot/panda_rightfinger",
                "{ENV_REGEX_NS}/Table",
            ],
            # debug_vis=True,
        )

        # +---------+
        # | REWARDS |
        # +---------+
        # Restore contacts_1 reward settings.
        self.rewards.object_goal_tracking.weight = 35
        self.rewards.object_goal_tracking_fine_grained.weight = 25
        self.rewards.action_rate.weight = -1e-4
        self.rewards.joint_vel.weight = -1e-4
        self.rewards.lifting_object = RewardTermCfg(
            func=object_is_lifted,
            params={
                "base_height": BASE_OBJECT_HEIGHT
            },
            weight=15.0
        )

        # Table-body collision penalty (present in contacts_1).
        self.rewards.undesired_contacts = RewardTermCfg(
            func=undesired_contacts,
            weight=-2.0,
            params={
                "sensor_cfg": SceneEntityCfg("panda_body_contact"),
                "threshold": 0.2,
            },
        )