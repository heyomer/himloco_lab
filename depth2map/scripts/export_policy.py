"""Write the policy with the map as one file for the C++ controller of unitree_rl_lab.

    python scripts/export_policy.py <run>/model_*.pt

Writes <run>/exported/policy_map.pt (TorchScript). It needs PyTorch, but no Isaac Lab and no GPU.

Inputs: the 6 newest observations (1, 270), the map (1, 693) as height of the ground relative to the base, whether there is a
map (1, 1), and the deviation of the map (1, 693) [m]. Without a map, the policy walks blind as in the training.
Outputs: the action (1, 12), and what the map encoder says, only to look at:
    steppable (1, 693)   chance that a point of the map is steppable ground
    attention (1, 187)   how much the policy looks at each cell of 10 x 10 cm, mean of the 4 heads, sum 1
    feet (1, 4, 7)       per foot: landing point x, y [m], its deviation [m], time until the landing [s], chance that it is
                         steppable, and x, y of the best point within 15 cm. Heading frame: x forward, origin below the base.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.footholds import CENTRE, SCALE, SUMMARY, MapEncoder, confidence, format_estimate, load_estimator  # noqa: E402
from depth2map.robot import DEFAULT_JOINT_POS, feet_in_base, soles_from_gravity  # noqa: E402

NAME = "policy_map.pt"
REACH = 0.15
"""``reach`` of MapEncoder.foot_values [m]."""


class PolicyWithMap(nn.Module):
    """``PerceptiveActorCritic.act_inference`` of himloco_lab, built from a checkpoint without Isaac Lab."""

    def __init__(self, path: str):
        super().__init__()
        weights = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        if "actor_new.weight" not in weights:
            raise ValueError(f"{path} is a blind policy. Use its exported/policy.pt.")
        self.estimator = load_estimator(path, "cpu")
        self.encoder = MapEncoder()
        self.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")})
        layers = sorted({int(k.split(".")[1]) for k in weights if k.startswith("actor.")})
        sizes = [weights[f"actor.{i}.weight"].shape for i in layers]
        self.actor = nn.ModuleList(nn.Linear(size[1], size[0]) for size in sizes)
        for layer, i in zip(self.actor, layers):
            layer.load_state_dict({k: weights[f"actor.{i}.{k}"] for k in ("weight", "bias")})
        self.actor_new = nn.Linear(weights["actor_new.weight"].shape[1], sizes[0][0], bias=False)
        self.actor_new.load_state_dict({"weight": weights["actor_new.weight"]})
        self.register_buffer("default_joint_pos", torch.tensor(DEFAULT_JOINT_POS), persistent=False)
        self.eval().requires_grad_(False)

    def forward(self, history: torch.Tensor, ground: torch.Tensor, has_map: torch.Tensor, deviation: torch.Tensor):
        obs, net = history[:, :45], self.encoder
        state = torch.cat((obs, format_estimate(self.estimator(history))), dim=-1)
        # As in the training (TerrainView): a flat map that is very unsure means that there is none.
        height = torch.where(has_map > 0.5, ground.clamp(-1.0, 0.6), CENTRE)
        sure = confidence(torch.where(has_map > 0.5, deviation, 0.3).square())
        summary, steppable, landing = net(height, sure, state)
        soles = soles_from_gravity(feet_in_base(obs[:, 9:21] + self.default_joint_pos), obs[:, 6:9])
        values = net.foot_values(height, steppable, landing, reach=REACH)
        around = net.foot_surroundings(height, soles)
        x = self.actor[0](state) + self.actor_new(torch.cat((summary, values.flatten(1), around.flatten(1)), dim=-1))
        for layer in self.actor[1:]:
            x = layer(F.elu(x))
        position, deviation, time = landing
        feet = torch.cat(
            (position, deviation.unsqueeze(-1), time.unsqueeze(-1), values[..., 4:5], position + REACH * values[..., 5:7]), -1
        )
        return x, torch.sigmoid(steppable), self._attention(height, sure, state), feet

    def _attention(self, height, sure, state):
        """The weights inside of scaled_dot_product_attention, which does not return them."""
        net = self.encoder
        image = torch.stack(((height - CENTRE) / SCALE, sure), dim=1).view(1, 2, net.num_y, net.num_x)
        cells = torch.cat((F.elu(net.coarse(net.fine(image))), net.place), dim=1).flatten(2).transpose(1, 2)
        size = SUMMARY // net.heads
        key = net.key_value(cells)[..., :SUMMARY].view(1, -1, net.heads, size).transpose(1, 2)
        query = net.to_query(state).view(1, 1, net.heads, size).transpose(1, 2)
        return torch.softmax(query @ key.transpose(-1, -2) / size**0.5, dim=-1).mean(1).flatten(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="model_*.pt of a perceptive policy")
    parser.add_argument("--out", type=Path, default=None, help=f"file to write, by default exported/{NAME} next to the model")
    args = parser.parse_args()
    out = args.out or args.checkpoint.parent / "exported" / NAME

    policy = PolicyWithMap(str(args.checkpoint))
    torch.manual_seed(0)

    def example(has_map):
        history = 0.1 * torch.randn(1, 270)
        history[:, 8::45] = -1.0  # gravity
        return history, CENTRE + 0.1 * torch.randn(1, 693), torch.full((1, 1), has_map), 0.1 * torch.rand(1, 693)

    program = torch.jit.trace(policy, example(1.0), check_inputs=[example(0.0), example(1.0)])
    for has_map in (0.0, 1.0):
        inputs = example(has_map)
        for a, b in zip(program(*inputs), policy(*inputs)):
            if not torch.allclose(a, b, atol=1e-5):
                raise RuntimeError("The written program does not behave like the network.")
    out.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(out))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
