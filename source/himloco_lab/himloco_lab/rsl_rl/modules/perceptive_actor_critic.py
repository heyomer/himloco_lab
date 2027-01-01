"""Policy and critic of p01: those of the blind HIMLoco policy plus a map, foot maps and footholds.

    actor   76 (45 measurements, 31 of the estimator) + 64 map summary + 32 footholds + 36 foot maps -> 512 -> 256 -> 128 -> 12
    critic 266 (as for v2)  + 64 true map + 4 edge distances + 1 confidence + 32 footholds + 36 foot maps -> ... -> 1

The new inputs have layers of their own into the first hidden layer, so the weights of the blind policy load unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import himloco_lab.perception  # noqa: F401  makes depth2map importable
from depth2map.footholds import SUMMARY, MapEncoder, steppable_cells
from depth2map.model import CENTRE, SCALE
from depth2map.robot import DEFAULT_JOINT_POS, feet_in_base, soles_from_gravity

from .him_actor_critic import HIMActorCritic
from torch.distributions import Normal

FOOTHOLDS, FOOT_MAPS = 32, 36


def load_weights(path: str, device="cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=True)


class PerceptiveActorCritic(HIMActorCritic):
    def __init__(self, num_actor_obs, num_critic_obs, num_one_step_obs, num_actions, blind_checkpoint: str | None = None,
                 map_encoder_checkpoint: str | None = None, start_checkpoint: str | None = None,
                 new_weight_scale: float = 0.01, **kwargs):
        super().__init__(num_actor_obs, num_critic_obs, num_one_step_obs, num_actions, **kwargs)
        width_actor, width_critic = self.actor[0].out_features, self.critic[0].out_features
        self.encoder = MapEncoder()
        self.actor_new = nn.Linear(SUMMARY + FOOTHOLDS + FOOT_MAPS, width_actor, bias=False)
        size = 32 * ((self.encoder.num_y + 3) // 4) * ((self.encoder.num_x + 3) // 4)
        self.critic_map = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ELU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(size, SUMMARY), nn.ELU(),
        )  # fmt: skip
        self.critic_new = nn.Linear(SUMMARY + 4 + 1 + FOOTHOLDS + FOOT_MAPS, width_critic, bias=False)
        self.register_buffer("default_joint_pos", torch.tensor(DEFAULT_JOINT_POS), persistent=False)
        self.landing = None
        self.trained = start_checkpoint is not None
        if self.trained:
            self.load_state_dict(load_weights(start_checkpoint)["model_state_dict"])
            return

        if blind_checkpoint:
            missing, unexpected = self.load_state_dict(load_weights(blind_checkpoint)["model_state_dict"], strict=False)
            own = ("encoder.", "actor_new.", "critic_map.", "critic_new.")
            if unexpected or any(not k.startswith(own) for k in missing):
                raise ValueError(f"{blind_checkpoint} does not fit: missing {missing}, unexpected {unexpected}")
        if map_encoder_checkpoint:
            self.encoder.load_state_dict(load_weights(map_encoder_checkpoint)["model"])
        # Very small, so that the robot starts as the blind policy, but not zero, as zero would stop the gradient.
        for new, old in ((self.actor_new, self.actor[0]), (self.critic_new, self.critic[0])):
            nn.init.normal_(new.weight, std=new_weight_scale * old.weight.std().item())

    def new_parameters(self) -> list[nn.Parameter]:
        return [p for m in (self.encoder, self.actor_new, self.critic_map, self.critic_new) for p in m.parameters()]

    def old_parameters(self) -> list[nn.Parameter]:
        """The layers of the blind policy, without its estimator, which has an optimizer of its own."""
        return [*self.actor.parameters(), *self.critic.parameters(), self.std]

    def _soles(self, obs: torch.Tensor) -> torch.Tensor:
        return soles_from_gravity(feet_in_base(obs[:, 9:21] + self.default_joint_pos), obs[:, 6:9])

    def update_distribution(self, obs_history, view: dict | None = None):
        """``view`` holds the map of the policy, "height" and "sure" (B, P)."""
        obs = obs_history[:, : self.num_one_step_obs]
        with torch.no_grad():
            state = torch.cat((obs, self.estimator(obs_history)), dim=-1)
        height, sure = view["height"], view["sure"]
        summary, self.steppable, self.landing = self.encoder(height, sure, state)
        footholds = self.encoder.foot_values(height, self.steppable, self.landing).flatten(1)
        around = self.encoder.foot_surroundings(height, self._soles(obs)).flatten(1)
        hidden = self.actor[0](state) + self.actor_new(torch.cat((summary, footholds, around), dim=-1))
        mean = self.actor[1:](hidden)
        if not torch.isfinite(mean).all():
            raise ValueError("The policy returned a value that is not finite.")
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, obs_history=None, view=None, **kwargs):
        self.update_distribution(obs_history, view)
        return self.distribution.sample()

    def act_inference(self, obs_history, view=None):
        self.update_distribution(obs_history, view)
        return self.distribution.mean

    def evaluate(self, critic_observations, view=None, landing=None, **kwargs):
        """``view`` with the true map "truth", "edge" (B, 4) and "sure", and the ``landing`` that the policy predicted."""
        truth, e = view["truth"], self.encoder
        steppable = torch.where(steppable_cells(truth, e.num_y, e.num_x), 6.0, -6.0)
        footholds = e.foot_values(truth, steppable, landing).flatten(1)
        # The critic gets joint angles and gravity at the same places as the policy.
        around = e.foot_surroundings(truth, self._soles(critic_observations)).flatten(1)
        image = ((truth - CENTRE) / SCALE).view(-1, 1, e.num_y, e.num_x)
        sure = view["sure"].mean(dim=1, keepdim=True)
        new = torch.cat((self.critic_map(image), view["edge"], sure, footholds, around), dim=-1)
        return self.critic[1:](self.critic[0](critic_observations) + self.critic_new(new))


__all__ = ["PerceptiveActorCritic"]
