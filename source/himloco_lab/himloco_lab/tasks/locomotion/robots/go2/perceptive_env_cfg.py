"""p01: the task of the blind policy v2 with terrain that needs eyes, and rewards for the places where the feet stand."""

import copy

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import himloco_lab.terrains as him_terrains
from himloco_lab.sensors import FOOT_NAMES
from himloco_lab.tasks.locomotion.mdp import footholds

from .velocity_env_cfg import BASE_HEIGHT, TERRAIN_CFG, RewardsCfg, RobotEnvCfg, TerminationsCfg

HOLES = ["gaps", "beams", "stones"]

# 40 columns, so 0.025 is one column.
SHARES = {
    # -- continuous ground, 22.5%
    "flat": 0.075, "rough": 0.025, "wave": 0.025, "slope": 0.025, "slope_inv": 0.025, "rough_slope": 0.025, "rough_slope_inv": 0.025,
    # -- stairs, 20%
    "stairs_down": 0.10, "stairs_up": 0.10,
    # -- height differences, 17.5%
    "platform": 0.025, "pit": 0.025, "blocks": 0.025, "obstacles": 0.025, "thresholds": 0.025, "mixed": 0.05,
}  # fmt: skip


def _feet() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True)


def _terrain():
    terrain = copy.deepcopy(TERRAIN_CFG)
    if set(SHARES) != set(terrain.sub_terrains):
        raise ValueError("Every terrain of the blind policy needs a share.")
    for name, share in SHARES.items():
        terrain.sub_terrains[name].proportion = share
    # -- holes, 40%. The first value of each range is the easiest level.
    terrain.sub_terrains["gaps"] = him_terrains.MeshRingGapsTerrainCfg(
        proportion=0.15, ring_width_range=(1.0, 0.6), gap_width_range=(0.06, 0.30)
    )
    terrain.sub_terrains["beams"] = him_terrains.MeshRingGapsTerrainCfg(
        proportion=0.10, ring_width_range=(0.45, 0.20), gap_width_range=(0.05, 0.20)
    )
    terrain.sub_terrains["stones"] = him_terrains.MeshSteppingStonesTerrainCfg(
        proportion=0.15, stone_width_range=(0.50, 0.22), gap_width_range=(0.05, 0.18)
    )
    return terrain


@configclass
class PerceptiveRewardsCfg(RewardsCfg):
    foot_edge = RewTerm(
        func=footholds.foot_edge,
        weight=-1.0,  # as in START
        params={"sensor_name": "contact_forces", "asset_cfg": _feet(), "drop": 0.04},
    )
    steppable_landing = RewTerm(
        func=footholds.steppable_landing,
        weight=1.0,
        params={
            "sensor_name": "contact_forces",
            "asset_cfg": _feet(),
            "command_name": "base_velocity",
            "tolerance": 0.25,
            "max_interval": 0.75,
        },
    )
    base_height_l2 = RewTerm(
        func=footholds.base_height_above_solid_ground,
        weight=-5.0,
        params={"target_height": BASE_HEIGHT, "sensor_cfg": SceneEntityCfg("base_height_scanner")},
    )

    def __post_init__(self):
        # The same as for the blind policy, except for the robots on terrain with holes.
        self.joint_pos.func = footholds.joint_position_penalty
        self.joint_pos.params["terrain_names"] = HOLES
        self.hip_deviation.func = footholds.hip_deviation
        self.hip_deviation.params |= {"terrain_names": HOLES, "hole_free_angle": 0.25}  # rad, 8 cm at the foot


@configclass
class PerceptiveTerminationsCfg(TerminationsCfg):
    foot_in_hole = DoneTerm(
        func=footholds.foot_in_hole, params={"terrain_names": HOLES, "asset_cfg": _feet(), "depth": 0.2}
    )
    # An error of the simulation, not of the robot: a time out costs nothing and keeps its terrain level.
    below_ground = DoneTerm(
        func=footholds.below_ground, params={"sensor_name": "contact_forces", "depth": 0.3}, time_out=True
    )


@configclass
class PerceptiveEnvCfg(RobotEnvCfg):
    rewards: PerceptiveRewardsCfg = PerceptiveRewardsCfg()
    terminations: PerceptiveTerminationsCfg = PerceptiveTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = _terrain()
        # The parent has only set this for its own terrain. Without it every tile gets a random type and difficulty.
        self.scene.terrain.terrain_generator.curriculum = True
        self.scene.terrain.max_init_terrain_level = 3
        # The critic judges single footholds now, for which +-10 cm of noise are too much.
        self.observations.critic.height_scanner.noise = None
        # Walk ahead on terrain with holes instead of turning and side steps, and do not get pushed off the stones there.
        self.commands.base_velocity.careful_terrains = HOLES
        self.events.push_robot.func = footholds.push_robots
        self.events.push_robot.params |= {"terrain_names": HOLES, "hole_scale": 0.3}
        # The blind policy has been through this ramp.
        self.curriculum.landing_penalties = None


@configclass
class PerceptivePlayEnvCfg(PerceptiveEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.terrain.max_init_terrain_level = 9
        # Walk straight ahead at 0.6 m/s. play_interactive.py overwrites this with the keyboard.
        command = self.commands.base_velocity
        command.stand = command.turn = command.heading = command.arc = 0.0
        command.omni = 1.0
        command.careful_terrains = []
        command.omni_vx, command.omni_vy, command.omni_yaw = (0.6, 0.6), (0.0, 0.0), (0.0, 0.0)
        self.curriculum.command_limits = None
        self.events.add_base_mass = None
        self.events.randomize_rigid_body_com = None
        self.events.push_robot = None
