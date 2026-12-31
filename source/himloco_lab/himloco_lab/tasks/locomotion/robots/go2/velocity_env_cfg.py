import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg

from himloco_lab.assets.unitree import UNITREE_GO2_CFG as ROBOT_CFG
from himloco_lab.assets.unitree_actuators import DelayedUnitreeActuatorCfg_Go2HV
from himloco_lab.sensors import FOOT_NAMES, Go2FootSensorCfg
from himloco_lab.tasks.locomotion import mdp
import himloco_lab.terrains as him_terrains

# Default pose, the same as in e24 and e25 of unitree_rl_lab: vertical hips and the feet almost under the thigh joints, so
# the front and rear feet carry nearly the same weight. It is the spawn pose, the zero of the actions and the target of
# the joint_pos and hip rewards.
DEFAULT_JOINT_POS = {
    ".*_hip_joint": 0.0,
    ".*_thigh_joint": 0.72,
    ".*_calf_joint": -1.40,
}
BASE_HEIGHT = 0.349
"""Height of the base in the default pose on flat ground, from the kinematics of the robot model. Change it together with
the pose."""

# Joint dynamics of a real Go2, identified by IIT with PACE and averaged over the four legs
# (https://github.com/iit-DLSLab/sim2real-robot-identification, robot_model/go2/isaaclab_identified_parameters.py).
# Same motor model as e24 in unitree_rl_lab. The dry friction of the calves is lower than the 0.70 N m of IIT: with a fixed
# 0.70 the policies relied on it to stand and swayed in MuJoCo, which has 0.20. The randomization covers both.
# Dynamic and viscous friction need Isaac Sim 5.0 or newer.
JOINT_FRICTION = {".*_hip_joint": 0.24, ".*_thigh_joint": 0.22, ".*_calf_joint": 0.45}
GO2_MOTORS = DelayedUnitreeActuatorCfg_Go2HV(
    joint_names_expr=[".*"],
    stiffness=25.0,
    damping=1.5,  # 0.5 made the robot sway at zero command in MuJoCo
    armature={".*_hip_joint": 0.017, ".*_thigh_joint": 0.019, ".*_calf_joint": 0.036},  # kg m^2
    friction=JOINT_FRICTION,  # static, N m
    dynamic_friction=JOINT_FRICTION,  # N m
    viscous_friction={".*_hip_joint": 0.22, ".*_thigh_joint": 0.24, ".*_calf_joint": 0.20},  # N m s/rad
    # The linkage of the calf, 45.43 / 23.7 N m in the MuJoCo model of Unitree: up to 44.9 N m and 15.7 rad/s.
    gear_ratio={".*_hip_joint": 1.0, ".*_thigh_joint": 1.0, ".*_calf_joint": 1.917},
    max_delay=1,  # physics steps, so 0 or 5 ms, as identified by IIT
)


def noise_with_offset(limit: float, offset_std: float) -> NoiseModelWithAdditiveBiasCfg:
    """Uniform noise at every step plus an offset that stays the same for the whole episode, one per component.

    The offset stands for an encoder zero or an IMU mount that is slightly off.
    """
    return NoiseModelWithAdditiveBiasCfg(
        noise_cfg=Unoise(n_min=-limit, n_max=limit),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=offset_std, operation="abs"),
        sample_bias_per_component=True,
    )


STEPS_PER_ITERATION = 100
"""num_steps_per_env of the runner, to give the curriculum in iterations."""

STAIRS = {
    "step_width_range": (0.20, 0.40),
    "step_height_range": (0.05, 0.23),
    "max_incline": math.tan(math.radians(42.0)),
}

# 40 columns, so a proportion of 0.025 is one column. Everything here can be walked without seeing the ground. Gaps,
# stepping stones and beams come once the policy gets a height map.
TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,  # number of difficulty levels
    num_cols=40,  # number of terrain types
    horizontal_scale=0.1,  # [m] grid resolution
    vertical_scale=0.005,  # [m] height scale
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,  # the cache does not notice changes of the terrain functions
    sub_terrains={
        # -- continuous ground, 35%
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
        "rough": him_terrains.HfPyramidSlopeWithNoiseCfg(
            proportion=0.05,
            slope_range=(0.0, 0.0),
            platform_width=2.0,
            noise_amplitude_range=(0.01, 0.04),
            noise_step=0.005,
            downsampled_scale=0.2,
        ),
        "wave": terrain_gen.HfWaveTerrainCfg(proportion=0.05, amplitude_range=(0.02, 0.16), num_waves=3),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.025, slope_range=(0.0, 0.42), platform_width=2.0),
        "slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.025, slope_range=(0.0, 0.42), platform_width=2.0
        ),
        "rough_slope": him_terrains.HfPyramidSlopeWithNoiseCfg(
            proportion=0.025,
            slope_range=(0.0, 0.42),
            platform_width=2.0,
            noise_amplitude_range=(0.01, 0.04),
            noise_step=0.005,
            downsampled_scale=0.2,
        ),
        "rough_slope_inv": him_terrains.HfPyramidSlopeWithNoiseCfg(
            proportion=0.025,
            slope_range=(0.0, 0.42),
            platform_width=2.0,
            noise_amplitude_range=(0.01, 0.04),
            noise_step=0.005,
            downsampled_scale=0.2,
            inverted=True,
        ),
        # -- stairs, 30%
        "stairs_down": him_terrains.MeshRandomStairsTerrainCfg(proportion=0.15, **STAIRS),
        "stairs_up": him_terrains.MeshRandomStairsTerrainCfg(proportion=0.15, inverted=True, **STAIRS),
        # -- height differences, 25%
        "platform": terrain_gen.MeshBoxTerrainCfg(proportion=0.05, box_height_range=(0.05, 0.25), platform_width=2.5),
        "pit": terrain_gen.MeshPitTerrainCfg(proportion=0.05, pit_depth_range=(0.05, 0.25), platform_width=2.5),
        "blocks": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.05, grid_width=0.45, grid_height_range=(0.02, 0.10), platform_width=2.0
        ),
        "obstacles": him_terrains.HfDiscreteObstaclesTerrainCfg(
            proportion=0.05,
            max_height_range=(0.05, 0.15),
            obstacle_size_range=(1.0, 2.0),
            num_obstacles=20,
            platform_width=2.0,
        ),
        "thresholds": terrain_gen.MeshRailsTerrainCfg(
            proportion=0.05, rail_thickness_range=(0.05, 0.15), rail_height_range=(0.03, 0.12), platform_width=2.0
        ),
        # -- all of the above in one tile, 10%
        "mixed": him_terrains.HfMixedRingsTerrainCfg(proportion=0.10, max_slope=0.42, noise_range=(0.01, 0.04), **STAIRS),
    },
)
# Terrain on which a robot has to keep up with the command before the velocity limits rise.
EASY_TERRAINS = ["flat", "rough", "wave", "slope", "slope_inv", "rough_slope", "rough_slope_inv"]


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=TERRAIN_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ROBOT_CFG.init_state.replace(joint_pos=DEFAULT_JOINT_POS),
        actuators={"GO2HV": GO2_MOTORS},
    )

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],  
    )
    base_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.3, 0.4]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],  
    )
    # Contacts of all bodies, and height, speed and last step of the feet.
    contact_forces = Go2FootSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 1.25),
            "dynamic_friction_range": (0.2, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,  # dynamic friction at most as high as static friction
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 3.0),  # kg
            "operation": "add",
        },
    )

    # Without the base: this function starts from the default masses and would undo the term above.
    scale_leg_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_hip", ".*_thigh", ".*_calf", ".*_foot"]),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )

    # Less to the side, where the robot could only balance the offset with its hips.
    randomize_rigid_body_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.02, 0.02), "z": (-0.03, 0.03)},
        },
    )

    # Drawn once per robot. Isaac Lab sets these values through the CPU, which would slow down every reset.
    joint_dynamics = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            # Also scales the viscous friction. Covers the friction of the MuJoCo model and the values of IIT.
            "friction_distribution_params": (0.4, 1.6),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # reset. The command delay is also drawn at every reset, by the actuator itself.

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )

    reset_robot_joints = EventTerm(
        # An offset, because a scale would leave the hips at their default of zero.
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),  # rad
            "velocity_range": (0.0, 0.0),
        },
    )

    # interval
    external_force = EventTerm(
        func=mdp.apply_periodic_external_force_torque,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        params={
            "period_step": 8,
            "force_range": (-30.0, 30.0),
            "torque_range": (-0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={
            "velocity_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
        },
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    # The shares of standing, turning, walking and so on are the defaults of MixedVelocityCommandCfg.
    base_velocity = mdp.MixedVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0),
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.MixedVelocityCommandCfg.Ranges(lin_vel_x=(-0.6, 1.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-2.0, 2.0)),
        limit_ranges=mdp.MixedVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 1.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-2.0, 2.0)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True, clip={".*": (-100.0, 100.0)}
    )

# observation compute step in lab: noise clip scale
# observation compute step in gym: clip scale noise
@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=noise_with_offset(0.05, 0.01))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=noise_with_offset(0.01, 0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(PolicyCfg):
        """Observations for critic group."""
        # The estimator takes its targets from the next two terms, which must stay right after the policy terms.
        # They have no noise, as in the original HIMLoco.
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, scale=2.0, clip=(-100, 100))
        foot_state = ObsTerm(func=mdp.foot_state, params={"sensor_name": "contact_forces"})
        base_external_force = ObsTerm(
            func=mdp.base_external_force,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base")},
            clip=(-100, 100),
        )
        height_scanner = ObsTerm(func=mdp.height_scan_clip,
            scale=5.0,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-100, 100),
            noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        last_step = ObsTerm(func=mdp.last_step, params={"sensor_name": "contact_forces", "max_interval": 0.75})

        def __post_init__(self):
            self.enable_corruption = True
            # The critic and the estimator targets see the noise, but not the sensor offsets of the policy.
            self.projected_gravity.noise = self.projected_gravity.noise.noise_cfg
            self.joint_pos_rel.noise = self.joint_pos_rel.noise.noise_cfg

    # privileged observations
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task. A tolerance (std squared) of 0.10 did not improve the tracking in unitree_rl_lab.
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # The score above hardly changes for small errors. With -2.0 for both (v3), the robot began to fall on the stairs of
    # the training after 1,300 iterations. Slow walking in MuJoCo comes mostly from the twisting and rolling friction of
    # its feet (condim 6), which PhysX does not have.
    lin_vel_xy_error = RewTerm(func=mdp.lin_vel_xy_error, weight=-1.0, params={"command_name": "base_velocity"})
    ang_vel_z_error = RewTerm(func=mdp.ang_vel_z_error, weight=-0.5, params={"command_name": "base_velocity"})

    # Times the step of 0.02 s, so 4 per fall. Without it, falling can pay off where the other penalties add up.
    is_terminated = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # -- base. On flat ground the weights add up to -10 and -0.5, as in e27 of unitree_rl_lab.
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_base_linear_velocity = RewTerm(
        func=mdp.flat_lin_vel_z_l2, weight=-8.0, params={"scanner_name": "height_scanner", "max_step": 0.03}
    )
    flat_base_angular_velocity = RewTerm(
        func=mdp.flat_ang_vel_xy_l2, weight=-0.45, params={"scanner_name": "height_scanner", "max_step": 0.03}
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.2)
    base_height_l2 = RewTerm(
        func=mdp.base_height,
        weight=-5.0,
        params={"target_height": BASE_HEIGHT, "sensor_cfg": SceneEntityCfg("base_height_scanner")},
    )

    # -- joints
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    action_rate = RewTerm(func=mdp.BoundedActionRate, weight=-0.1, params={"max_penalty": 50.0})
    smoothness = RewTerm(func=mdp.smoothness, weight=-0.01)
    joint_pos = RewTerm(
        func=mdp.joint_position_penalty,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 35.0,  # -3.5 in total, as in e18 of unitree_rl_lab
            "foot_sensor_name": "contact_forces",
        },
    )
    hip_deviation = RewTerm(
        func=mdp.hip_deviation,
        weight=-5.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
            "free_angle": 0.05,  # rad
            "free_angle_per_speed": 0.4,  # rad per m/s
        },
    )

    # -- feet
    foot_lift = RewTerm(
        func=mdp.foot_lift,
        weight=1.5,  # with 0.5 the robots of unitree_rl_lab lifted their feet only 10 to 15 mm
        params={
            "sensor_name": "contact_forces",
            "command_name": "base_velocity",
            "tolerance": 0.25,
            "min_height": 0.03,
            "max_interval": 0.75,
        },
    )
    soft_landing = RewTerm(
        func=mdp.soft_landing,
        weight=1.5,
        params={
            "sensor_name": "contact_forces",
            "command_name": "base_velocity",
            "tolerance": 0.25,
            "speed_scale": 0.4,  # landing speed that halves the score (m/s)
            "max_interval": 0.75,
        },
    )
    soft_impact = RewTerm(
        func=mdp.soft_impact,
        weight=1.5,
        params={
            "sensor_name": "contact_forces",
            "command_name": "base_velocity",
            "tolerance": 0.25,
            "force_scale": 60.0,  # peak force of the first 30 ms that halves the score (N)
            "max_interval": 0.75,
        },
    )
    # Without these two, the stronger foot_lift made the robot of e24 in unitree_rl_lab drop its feet. The curriculum
    # raises them from zero, because here the robot has to learn to walk first.
    landing_speed_penalty = RewTerm(
        func=mdp.landing_speed_penalty,
        weight=-0.5,
        params={
            "sensor_name": "contact_forces",
            "free": 0.2,  # no penalty below (m/s)
            "full": 0.8,  # full penalty from here on (m/s)
            "max_interval": 0.75,
        },
    )
    impact_force_penalty = RewTerm(
        func=mdp.impact_force_penalty,
        weight=-0.5,
        params={
            "sensor_name": "contact_forces",
            "free": 60.0,  # no penalty below (N)
            "full": 300.0,  # full penalty from here on (N)
            "max_interval": 0.75,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    air_time_variance = RewTerm(
        func=mdp.air_time_variance_penalty,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    flat_foot_reach = RewTerm(
        func=mdp.flat_foot_reach,
        weight=-100.0,
        params={
            "command_name": "base_velocity",
            "scanner_name": "height_scanner",
            "max_step": 0.03,
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
            # In the default pose, in the order of FOOT_NAMES (m).
            "default_positions": [(0.187, 0.142), (0.187, -0.142), (-0.200, 0.142), (-0.200, -0.142)],
            "free_distance": 0.04,
            "free_time": 0.2,
        },
    )
    stand_contact = RewTerm(
        func=mdp.feet_contact_without_cmd,
        weight=0.25,  # counts the feet, so 1.0 with all four on the ground
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            # The same order in both, as each velocity is multiplied by the contact of the same foot.
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Head_.*", ".*_hip", ".*_thigh", ".*_calf"]),
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_walk,
        params={"command_name": "base_velocity", "min_distance": 3.0, "up_share": 0.75, "down_share": 0.5},
    )
    command_limits = CurrTerm(
        func=mdp.command_limits,
        params={
            "command_name": "base_velocity",
            "terrain_names": EASY_TERRAINS,
            "share": 0.8,
            "vx_step": 0.1,
            "yaw_step": 0.1,
            "interval": 1000,  # environment steps, so 10 iterations
        },
    )
    landing_penalties = CurrTerm(
        func=mdp.reward_weight_ramp,
        params={
            "term_names": ["landing_speed_penalty", "impact_force_penalty"],
            "start_step": 2000 * STEPS_PER_ITERATION,
            "end_step": 4000 * STEPS_PER_ITERATION,
        },
    )


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        
        # simulation settings 
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        
        # PhysX settings
        self.sim.physx.solver_type = 1  # TGS solver
        self.sim.physx.max_position_iteration_count = 4
        self.sim.physx.max_velocity_iteration_count = 0
        self.sim.physx.bounce_threshold_velocity = 0.5
        
        self.sim.physx.gpu_max_rigid_patch_count = 2**23 
        self.sim.physx.gpu_max_rigid_contact_count = 2**23 
        # self.sim.physx.gpu_found_lost_pairs_capacity = 2**23

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        # Landing speed and impact force are measured at every physics step.
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation
        self.scene.base_height_scanner.update_period = self.sim.dt * self.decimation

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.terrain.terrain_generator.num_cols = 40
        self.scene.terrain.max_init_terrain_level = 10
        self.scene.terrain.terrain_generator.curriculum = True
        # Walk straight ahead at 1 m/s. play_interactive.py overwrites this with the keyboard.
        command = self.commands.base_velocity
        command.stand = command.turn = command.heading = command.arc = 0.0
        command.omni = 1.0
        command.omni_vx, command.omni_vy, command.omni_yaw = (1.0, 1.0), (0.0, 0.0), (0.0, 0.0)
        self.curriculum.command_limits = None

        # Disable randomization events for play mode
        self.events.add_base_mass = None
        self.events.randomize_rigid_body_com = None
        self.events.push_robot = None
