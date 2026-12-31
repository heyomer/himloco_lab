"""Everything that the training, the map fusion and the robot must agree on. Lengths in m, angles in rad."""

from dataclasses import dataclass, field
from math import radians


@dataclass(frozen=True)
class GridCfg:
    """Local grid in front of the robot: gravity aligned, x along the heading of the base, origin at the base."""

    resolution: float = 0.04
    size_x: int = 48
    size_y: int = 32
    x_min: float = 0.28
    empty: float = -1.0
    """Height given to cells without a point. Also the lowest height that is told apart, so the floor of deep gaps."""
    max_height: float = 0.6

    @property
    def y_min(self) -> float:
        return -0.5 * self.size_y * self.resolution


@dataclass(frozen=True)
class CameraCfg:
    """Intel RealSense D435 on the head of the Go2. Intrinsics, range and position from sensors2heightmap-isaaclab
    (IIT, BSD-3-Clause). The 848x480 stream is decimated by 8. Set ``position`` and ``pitch`` to your own mount."""

    width: int = 106
    height: int = 60
    focal: float = 53.19  # px, fx = fy = 425.49 at 848x480
    position: tuple[float, float, float] = (0.33, 0.0, 0.08)  # in the base frame
    pitch: float = radians(30.0)  # downwards, as in other work with the Go2, see the README
    min_depth: float = 0.2
    max_depth: float = 3.0
    baseline: float = 0.0499

    def decimate(self, factor: int) -> "CameraCfg":
        """The same camera with fewer pixels, for tests on a CPU."""
        return CameraCfg(
            width=self.width // factor,
            height=self.height // factor,
            focal=self.focal / factor,
            position=self.position,
            pitch=self.pitch,
        )


@dataclass(frozen=True)
class NoiseCfg:
    """Half ranges unless stated otherwise. The depth terms are those of the D435 model of IIT and of the PHP noise in
    SuperVisualMimic, the grid terms those of AME-2."""

    depth_std: float = 0.01  # standard deviation is depth_std * depth^2
    dropout: float = 0.01  # largest share of single missing pixels in an image
    edge_jump: float = 0.10  # depth step between neighbours that makes an edge, beyond that of a plane [m]
    edge_shuffle: float = 0.5  # share of the edge pixels that take the depth of a neighbour
    edge_dropout: float = 0.3  # share of the edge pixels without depth
    hole_share: float = 0.013  # share of the pixels lost in blobs
    pitch_range: float = radians(5.0)
    """The tilt of the camera differs by up to this between the training images, and the projection knows it. The network
    then works for every tilt in this range, once the measured one is set."""
    mount_shift: float = 0.01  # error of the mount on every axis, which the projection does not know
    mount_tilt: float = radians(1.0)
    imu_tilt: float = radians(0.7)
    height_offset: float = 0.01  # whole image, in the direction of gravity
    missing_points: float = 0.15  # largest share of points removed before the projection
    outliers: float = 0.01  # largest share of points with a random height
    crop: float = 0.15  # chance of losing a border strip of the grid


@dataclass(frozen=True)
class FusionCfg:
    """Map around the robot in the odometry frame. Rules and numbers of the fusion from AME-2, section V."""

    resolution: float = 0.04
    size: int = 100  # cells per side, 4 m
    start_height: float = -0.349  # flat ground below a standing robot
    start_variance: float = 1.0
    prior_factor: float = 0.5
    accept_factor: float = 1.5
    accept_variance: float = 0.2**2
    keep_measured: bool = True
    """Not in AME-2, see fusion.py."""
    smooth_ratio: float = 0.5
    smooth_count: int = 3
    """A queried cell with at least ``smooth_count`` neighbours whose deviation is below ``smooth_ratio`` times its own
    takes their weighted mean. The idea is the soft export of ame2_minimal. A count of 0 turns it off."""


@dataclass(frozen=True)
class QueryCfg:
    """Points of the map that the policy gets: the area of the height scan of the h01 task, but twice as dense, because
    10 cm are too coarse to tell where a step ends."""

    resolution: float = 0.05
    length: float = 1.6
    width: float = 1.0


@dataclass(frozen=True)
class Config:
    grid: GridCfg = field(default_factory=GridCfg)
    camera: CameraCfg = field(default_factory=CameraCfg)
    noise: NoiseCfg = field(default_factory=NoiseCfg)
    fusion: FusionCfg = field(default_factory=FusionCfg)
    query: QueryCfg = field(default_factory=QueryCfg)
