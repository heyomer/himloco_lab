"""Training settings of p01, the policy with a map."""

from isaaclab.utils import configclass

from himloco_lab.rsl_rl.config import HIMPPOActorCriticCfg, HIMPPPOAlgorithmCfg

from .himloco_rsl_rl_cfg import PPORunnerCfg


@configclass
class PerceptiveActorCriticCfg(HIMPPOActorCriticCfg):
    blind_checkpoint: str | None = None
    """model_*.pt of the blind policy, set with --blind."""
    map_encoder_checkpoint: str | None = None
    """model.pt of depth2map/scripts/pretrain_map_encoder.py, set with --map_encoder."""
    start_checkpoint: str | None = None
    """model_*.pt of an earlier perceptive policy, set with --start_from. Replaces the two above."""
    new_weight_scale: float = 0.01


@configclass
class PerceptivePPOCfg(HIMPPPOAlgorithmCfg):
    critic_only_iterations: int = 150
    """Iterations in which the policy stays the blind one, while the critic gets used to the new terrain and rewards.
    With --start_from it is at most 50."""
    old_layer_rate: float = 0.3
    """Learning rate of the layers of the blind policy, as a share of that of the new parts."""
    start_rate: float = 2.0e-4
    """Learning rate when the policy begins to learn. The KL divergence adapts it from there."""
    prediction_coef: tuple[float, float] = (1.0, 0.1)
    """Weight of the foothold predictions at the start and after ``prediction_fade`` iterations."""
    prediction_fade: int = 3000
    approach_penalty: float = 0.5
    """Per second, if all four feet are in the air and going to land on bad ground."""
    missing_maps: float = 0.2
    """Share of the robots without a map, on the terrain that can be walked blind."""
    map_terrains: list[str] = ["gaps", "beams", "stones"]
    """Sub-terrains where every robot has a map. A blind robot can only fall there."""
    camera_map: str | None = None
    """model.pt of m03, set with --camera_map, for j01. Without it every map comes from the true ground."""
    micro_batch: int = 8192
    """Samples that go through the networks at once. A smaller number needs less GPU memory and gives the same result."""


@configclass
class PerceptiveRunnerCfg(PPORunnerCfg):
    policy_class_name = "PerceptiveActorCritic"
    algorithm_class_name = "PerceptivePPO"
    num_steps_per_env = 24
    experiment_name = "go2_perceptive"
    policy = PerceptiveActorCriticCfg(init_noise_std=1.0)
    algorithm = PerceptivePPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,  # with 0.01 the noise of p01 grew, which is bad for exact steps
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        mirror="himloco_lab.tasks.locomotion.robots.go2.symmetry:Go2Mirror",
    )
