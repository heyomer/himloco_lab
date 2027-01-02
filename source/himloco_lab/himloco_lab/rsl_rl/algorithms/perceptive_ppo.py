"""PPO of p01. Compared with HIMPPO:

- The maps are stored in half precision and go through the networks in small pieces, whose gradients are added up.
- The map encoder also learns the next footholds and the steppable ground from what the robots did, less and less so.
- At first only the critic and these predictions learn. Then the layers of the blind policy get a lower learning rate.
- Half of every mini-batch is mirrored, instead of adding the mirror image of all of it.
- A foot in the air that is going to land on bad ground costs a little.
- For j01 most episodes get the map of m03 from a simulated camera. The others keep the true map, with the chance
  tanh(standard deviation / mean) of the episode rewards, as in START: the less even the rewards, the more true maps.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from himloco_lab.perception import TerrainView
from depth2map.footholds import landing_labels, steppable_ground

from .him_ppo import HIMPPO

MAX_TIME = 50
EDGE_WEIGHT = 8.0
FEET = [1, 0, 3, 2]
CONTACTS = slice(52, 56)
"""Contacts of the feet in the critic observations: 45 policy terms, velocity 3, foot height 4."""
MAPS = ("truth", "height", "sure")
EPISODES, ENOUGH = 4096, 500
"""Episodes whose rewards set the share of true maps, and how many it takes until that begins."""


class PerceptivePPO(HIMPPO):
    def __init__(self, actor_critic, critic_only_iterations: int = 150, old_layer_rate: float = 0.3, start_rate: float = 2e-4,
                 prediction_coef: tuple[float, float] = (1.0, 0.1), prediction_fade: int = 3000,
                 approach_penalty: float = 0.5, missing_maps: float = 0.2, map_terrains: list[str] | tuple[str, ...] = (),
                 micro_batch: int = 8192, camera_map: str | None = None, **kwargs):
        super().__init__(actor_critic, **kwargs)
        self.optimizer = optim.Adam([
            {"params": actor_critic.new_parameters(), "share": 1.0}, {"params": actor_critic.old_parameters(), "share": old_layer_rate}
        ], lr=self.learning_rate)  # fmt: skip
        self.critic_only_iterations, self.old_layer_rate, self.start_rate = critic_only_iterations, old_layer_rate, start_rate
        self.prediction_coef, self.prediction_fade = prediction_coef, prediction_fade
        self.approach_penalty, self.missing_maps, self.micro_batch = approach_penalty, missing_maps, micro_batch
        self.map_terrains, self.camera_map = map_terrains, camera_map
        self.iteration = 0
        self.metrics: dict[str, float] = {}
        self._first_rate, self._view = self.learning_rate, None

    def attach(self, env):
        """Called by the runner with the wrapped environment, before the storage is made."""
        e = self.actor_critic.encoder
        self.wrapped, self.env = env, env.unwrapped
        can_miss = None
        if self.map_terrains:
            from himloco_lab.tasks.locomotion.mdp.curriculums import on_terrain

            can_miss = ~on_terrain(self.env, self.map_terrains)
        self.view = TerrainView(self.env, e.points, e.num_y, e.num_x, self.missing_maps, can_miss, self.camera_map)
        self._episode_return = torch.zeros(self.env.num_envs, device=self.device)
        self._returns, self._finished = torch.zeros(EPISODES, device=self.device), 0
        # Episodes and falls, by terrain with holes and by map: true, camera, none. Then the error of the camera map.
        self._falls = torch.zeros(2, 3, 2, device=self.device)
        self._camera_error = torch.zeros(2, 2, device=self.device)

    def init_storage(self, num_envs, num_transitions_per_env, *shapes):
        super().init_storage(num_envs, num_transitions_per_env, *shapes)
        t, n, p = num_transitions_per_env, num_envs, len(self.actor_critic.encoder.points)
        shape = {"edge": (4,), "landing": (4, 4), "soles": (4, 2), "base": (2,), "cos": (), "sin": (), "contact": (4,)}
        self.extra = {k: torch.zeros(t, n, *s, device=self.device) for k, s in shape.items()}
        self.extra |= {k: torch.zeros(t, n, p, dtype=torch.float16, device=self.device) for k in MAPS}
        self.extra["started"] = torch.zeros(t, n, dtype=torch.bool, device=self.device)
        self._approach, self._airborne = (torch.zeros((), device=self.device) for _ in range(2))

    # -- rollout

    def act(self, obs, critic_obs):
        view = self._view if self._view is not None else self.view.observe(obs[:, :45])
        self._view = None
        net, t = self.actor_critic, self.transition
        t.actions = net.act(obs, view).detach()
        landing = tuple(v.detach() for v in net.landing)
        t.values = net.evaluate(critic_obs, view, landing).detach()
        t.actions_log_prob = net.get_actions_log_prob(t.actions).detach()
        t.action_mean, t.action_sigma = net.action_mean.detach(), net.action_std.detach()
        t.observations, t.critic_observations = obs, critic_obs
        self._now = view | {"landing": torch.cat((landing[0], landing[1].unsqueeze(-1), landing[2].unsqueeze(-1)), -1),
                            "contact": critic_obs[:, CONTACTS]}  # fmt: skip
        return t.actions

    def process_env_step(self, rewards, dones, infos, next_critic_obs):
        now, step = self._now, self.storage.step
        for k, store in self.extra.items():
            store[step].copy_(now[k])
        # The predicted landing point of the feet that are in the air, where the robot has a map to see it.
        at = self.view.to_world(now["landing"][..., :2], now)
        air = (now["contact"] < 0.5) & ~self.view_off
        bad = air & ~steppable_ground(self.view.mesh.height, at)
        self._approach += bad.sum()
        self._airborne += air.sum()
        self._count_episodes(rewards, dones, infos)
        rewards = rewards - self.approach_penalty * self.env.step_dt * bad.float().mean(dim=1)
        super().process_env_step(rewards, dones, infos, next_critic_obs)

    def _count_episodes(self, rewards, dones, infos):
        now, done = self._now, dones.bool()
        self._episode_return += rewards
        ended = self._episode_return[done]
        if len(ended):
            place = (self._finished + torch.arange(len(ended), device=self.device)) % EPISODES
            self._returns[place] = ended
            self._finished += len(ended)
            self._episode_return[done] = 0.0
        holes = (~self.view.can_miss).long()
        fallen = done & ~infos["time_outs"].bool() if "time_outs" in infos else done
        kind = torch.where(now["off"], 2, now["by_camera"].long())
        for k, which in enumerate((done, fallen)):
            self._falls[..., k].index_put_((holes, kind), which.float(), accumulate=True)
        if "camera_error" in now:
            self._camera_error[0].index_add_(0, holes, now["camera_error"])
            self._camera_error[1].index_add_(0, holes, torch.ones_like(now["camera_error"]))

    def _map_metrics(self) -> dict[str, float]:
        """Set the share of the true maps for the next episodes, and say how the robots do with every map."""
        metrics = {}
        if self.camera_map is not None:
            if self._finished >= ENOUGH:
                returns = self._returns[: self._finished]
                mean, spread = returns.mean().item(), returns.std().item()
                self.view.true_share = math.tanh(spread / mean) if mean > 0.0 else 1.0
            metrics["Map/true_share"] = self.view.true_share
            for name, (error, count) in zip(("other", "holes"), self._camera_error.T.tolist()):
                if count:
                    metrics[f"Map/camera_error_{name}_cm"] = 100.0 * error / count
        for where, rows in zip(("other", "holes"), self._falls.tolist()):
            for name, (episodes, falls) in zip(("true", "camera", "none"), rows):
                if episodes:
                    metrics[f"Map/falls_{where}_{name}"] = falls / episodes
        self._falls.zero_()
        self._camera_error.zero_()
        return metrics

    @property
    def view_off(self) -> torch.Tensor:
        return (self._now["sure"].amax(dim=1, keepdim=True) < 0.01).expand(-1, 4)

    def compute_returns(self, last_critic_obs):
        # What the policy is going to get in the next step. The camera map may only see every step once.
        self._view = self.view.observe(self.wrapped.get_observations()[:, :45])
        # The landing points of the last policy step are close enough for the value of the state after it.
        landing = self._now["landing"]
        values = self.actor_critic.evaluate(last_critic_obs, self._view, (landing[..., :2], landing[..., 2], landing[..., 3]))
        self.storage.compute_returns(values.detach(), self.gamma, self.lam)

    # -- update

    @torch.no_grad()
    def _labels(self, every: int = 8, robots: int = 1024) -> dict[str, torch.Tensor]:
        """What the predictions should have been: the next landings, and the steppable ground for some of the maps."""
        x, e = self.extra, self.actor_critic.encoder
        started = x["started"].clone()
        started[0] = False
        landing, left, known = landing_labels(x["contact"], started, x["soles"], x["base"], x["cos"], x["sin"])
        t, n = known.shape[:2]
        ids = torch.randperm(n, device=self.device)[:robots]
        index = torch.full((t, n), -1, dtype=torch.long, device=self.device)
        maps = []
        for step in range(0, t, every):
            index[step, ids] = torch.arange(len(ids), device=self.device) + len(maps) * len(ids)
            view = {k: x[k][step, ids] for k in ("base", "cos", "sin")}
            at = self.view.to_world(e.points.expand(len(ids), -1, -1), view)
            maps.append(steppable_ground(self.view.mesh.height, at, whole_map=True))
        self._steppable = torch.cat(maps)
        return {"to": landing.flatten(0, 1), "left": left.flatten(0, 1).float() / MAX_TIME, "known": known.flatten(0, 1),
                "index": index.flatten()}  # fmt: skip

    def _mirror_part(self, b: dict, count: int):
        """Replace the first ``count`` samples by their mirror image."""
        e, m = self.actor_critic.encoder, self.mirror

        def swap(k, f):
            b[k] = torch.cat((f(b[k][:count]), b[k][count:]))

        for k, name in (("obs", "policy"), ("critic", "critic"), ("next", "critic"), ("actions", "action"), ("mu", "action")):
            swap(k, lambda v, name=name: m(name, v))
        swap("sigma", lambda v: m("action", v).abs())
        for k in (*MAPS, "steppable"):
            swap(k, lambda v: v.view(-1, e.num_y, e.num_x).flip(1).flatten(1))
        for k in ("edge", "left", "known"):
            swap(k, lambda v: v[:, FEET])
        side = torch.tensor([1.0, -1.0, 1.0, 1.0], device=self.device)
        swap("landing", lambda v: v[:, FEET] * side)
        swap("to", lambda v: v[:, FEET] * side[:2])

    def _batch(self, ids, flat, labels) -> dict[str, torch.Tensor]:
        b = {k: v[ids] for k, v in flat.items()} | {k: v[ids] for k, v in labels.items()}
        for k in MAPS:
            b[k] = b[k].float()
        index = b.pop("index")
        b["has_map"] = index >= 0
        b["steppable"] = self._steppable[index.clamp_min(0)]
        b["original"] = torch.ones(len(ids), dtype=torch.bool, device=self.device)
        if self.mirror is not None:
            self._mirror_part(b, len(ids) // 2)
            b["original"][: len(ids) // 2] = False
        return b

    def _prediction_loss(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        """The losses of the pre-training, per sample, and the error of the landing point."""
        net = self.actor_critic
        position, deviation, time = net.landing
        known = b["known"].float()
        error = (position - b["to"]).square().sum(-1)
        place = (2.0 * torch.log(deviation) + 0.5 * error / deviation**2).clamp(max=20.0)
        distance = (error + 1e-6).sqrt()
        loss = (known * (0.1 * place + 5.0 * distance + (time - b["left"]).abs())).sum(-1) / known.sum(-1).clamp_min(1.0)
        step = F.binary_cross_entropy_with_logits(net.steppable, b["steppable"].float(), reduction="none")
        step = torch.where(b["steppable"], step, EDGE_WEIGHT * step).mean(-1)
        seen = b["has_map"] & (b["sure"].amax(-1) > 0.01)
        # Few samples have this label, so they count more.
        share = seen.float().mean().clamp_min(0.02)
        return loss + step * seen / share, (distance.detach() * known).sum() / known.sum().clamp_min(1.0)

    def _set_rates(self):
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate * group["share"]

    def update(self):
        s, net = self.storage, self.actor_critic
        flat = {"obs": s.observations, "critic": s.privileged_observations, "next": s.next_privileged_observations,
                "actions": s.actions, "values": s.values, "returns": s.returns, "log_prob": s.actions_log_prob,
                "advantages": s.advantages, "mu": s.mu, "sigma": s.sigma} | {k: self.extra[k] for k in (*MAPS, "edge", "landing")}  # fmt: skip
        flat, labels = {k: v.flatten(0, 1) for k, v in flat.items()}, self._labels()
        total = len(flat["obs"])
        critic_only = self.iteration < self.critic_only_iterations
        if self.iteration == self.critic_only_iterations:
            self.learning_rate = self.start_rate
        elif critic_only:
            self.learning_rate = self._first_rate
        high, low = self.prediction_coef
        coef = high + (low - high) * min(1.0, self.iteration / self.prediction_fade)
        if critic_only and net.trained:
            coef = 0.0  # a trained policy relies on the encoder, which must not change before the policy can follow
        sums, estimator_sums, updates = {}, {}, 0

        for _ in range(self.num_learning_epochs):
            for ids in torch.randperm(total, device=self.device).split(total // self.num_mini_batches):
                if len(ids) < total // self.num_mini_batches:
                    continue
                b = self._batch(ids, flat, labels)
                self.optimizer.zero_grad(set_to_none=True)
                # Only from the original samples. A mirrored one also shows how unsymmetric the policy is.
                kl_mean, originals = torch.zeros((), device=self.device), b["original"].sum()
                for start in range(0, len(ids), self.micro_batch):
                    m = {k: v[start : start + self.micro_batch] for k, v in b.items()}
                    share = len(m["obs"]) / len(ids)
                    loss, parts, kl = self._losses(m, critic_only, coef)
                    (loss * share).backward()
                    kl_mean += kl / originals
                    for k, v in parts.items():
                        sums[k] = sums.get(k, 0.0) + v.detach() * share
                if self.desired_kl is not None and self.schedule == "adaptive" and not critic_only:
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif 0.0 < kl_mean < self.desired_kl / 2.0:
                        self.learning_rate = min(1e-3, self.learning_rate * 1.5)
                self._set_rates()
                # Each on its own: a large error of the predictions must not slow down the policy.
                for parameters in (list(net.encoder.parameters()), self._rest):
                    norm = nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("A gradient of p01 is not finite.")
                self.optimizer.step()
                rate = (self.start_rate if critic_only else self.learning_rate) * self.old_layer_rate
                for k, v in net.estimator.update(b["obs"], b["next"], lr=rate).items():
                    estimator_sums[k] = estimator_sums.get(k, 0.0) + v
                sums["kl"] = sums.get("kl", 0.0) + kl_mean
                updates += 1

        s.clear()
        mean = {k: float(v) / updates for k, v in sums.items()}
        self.metrics = {
            "Footholds/landing_error_cm": 100.0 * mean["landing_error"],
            "Footholds/prediction_loss": mean["prediction"],
            "Footholds/unsafe_predictions": float(self._approach / self._airborne.clamp_min(1)),
            "Policy/kl": mean["kl"],
            "Policy/critic_only": float(critic_only),
        } | self._map_metrics()
        self._approach.zero_()
        self._airborne.zero_()
        return mean["value"], mean["surrogate"], {k: float(v) / updates for k, v in estimator_sums.items()}

    @property
    def _rest(self) -> list[nn.Parameter]:
        inside = {id(p) for p in self.actor_critic.encoder.parameters()}
        return [p for g in self.optimizer.param_groups for p in g["params"] if id(p) not in inside]

    def _losses(self, m: dict, critic_only: bool, coef: float):
        net = self.actor_critic
        net.update_distribution(m["obs"], m)
        landing = m["landing"]
        value = net.evaluate(m["critic"], m, (landing[..., :2], landing[..., 2], landing[..., 3]))
        if self.use_clipped_value_loss:
            clipped = m["values"] + (value - m["values"]).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.max((value - m["returns"]).square(), (clipped - m["returns"]).square()).mean()
        else:
            value_loss = (m["returns"] - value).square().mean()
        prediction, error = self._prediction_loss(m)
        prediction = prediction.mean()
        loss = self.value_loss_coef * value_loss + coef * prediction
        mu, sigma = net.action_mean, net.action_std
        with torch.no_grad():
            kl = (torch.log(sigma / m["sigma"] + 1e-5) + (m["sigma"].square() + (m["mu"] - mu).square())
                  / (2.0 * sigma.square()) - 0.5).sum(-1)[m["original"]].sum()  # fmt: skip
        ratio = torch.exp(net.get_actions_log_prob(m["actions"]) - m["log_prob"].squeeze(-1))
        advantage = m["advantages"].squeeze(-1)
        limited = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate = torch.max(-advantage * ratio, -advantage * limited).mean()
        if not critic_only:
            loss = loss + surrogate - self.entropy_coef * net.entropy.mean()
        return loss, {"value": value_loss, "surrogate": surrogate, "prediction": prediction, "landing_error": error}, kl

    def inference_policy(self):
        """Observation history in, mean action out. The map comes from the environment."""

        def policy(obs):
            return self.actor_critic.act_inference(obs, self.view.observe(obs[:, :45]))

        return policy
