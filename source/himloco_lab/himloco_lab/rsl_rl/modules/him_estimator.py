import copy
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributions as torchd
from torch.distributions import Normal, Categorical

VELOCITY_DIM = 3
NUM_FEET = 4
FOOT_DIM = 3 * NUM_FEET
"""Height above the ground, contact and vertical speed of the four feet."""
STATE_DIM = VELOCITY_DIM + FOOT_DIM
"""Values that are estimated explicitly. The latent vector follows them."""


def split_encoder_output(parts: torch.Tensor):
    """Base velocity, foot height, contact logits, foot speed and the raw latent vector."""
    velocity = parts[..., :3]
    height = parts[..., 3:7]
    contact = parts[..., 7:11]
    foot_speed = parts[..., 11:15]
    return velocity, height, contact, foot_speed, parts[..., 15:]


def format_encoder_output(parts: torch.Tensor) -> torch.Tensor:
    """What the policy gets: the state with contact probabilities, then the latent vector with unit length."""
    velocity, height, contact, foot_speed, z = split_encoder_output(parts)
    z = F.normalize(z, dim=-1, p=2.0)
    return torch.cat((velocity, height, torch.sigmoid(contact), foot_speed, z), dim=-1)


class HIMEstimator(nn.Module):
    """Estimates the base velocity, the state of the feet and a latent vector from the observation history.

    The targets are the values of the next step in the critic observations, right after the policy terms:
    ``base_lin_vel`` (3) and ``foot_state`` (12), with the scales of the environment. The latent vector is trained
    with the contrastive loss of HIMLoco.
    """

    def __init__(self,
                 temporal_steps,
                 num_one_step_obs,
                 enc_hidden_dims=[128, 64, 16],
                 tar_hidden_dims=[128, 64],
                 activation='elu',
                 learning_rate=1e-3,
                 max_grad_norm=10.0,
                 num_prototype=32,
                 temperature=3.0,
                 **kwargs):
        if kwargs:
            print("Estimator_CL.__init__ got unexpected arguments, which will be ignored: " + str(
                [key for key in kwargs.keys()]))
        super(HIMEstimator, self).__init__()
        activation = get_activation(activation)

        self.temporal_steps = temporal_steps
        self.num_one_step_obs = num_one_step_obs
        self.num_latent = enc_hidden_dims[-1]
        self.max_grad_norm = max_grad_norm
        self.temperature = temperature

        # Encoder
        enc_input_dim = self.temporal_steps * self.num_one_step_obs
        enc_layers = []
        for l in range(len(enc_hidden_dims) - 1):
            enc_layers += [nn.Linear(enc_input_dim, enc_hidden_dims[l]), activation]
            enc_input_dim = enc_hidden_dims[l]
        enc_layers += [nn.Linear(enc_input_dim, STATE_DIM + enc_hidden_dims[-1])]
        self.encoder = nn.Sequential(*enc_layers)

        # Target
        tar_input_dim = self.num_one_step_obs
        tar_layers = []
        for l in range(len(tar_hidden_dims)):
            tar_layers += [nn.Linear(tar_input_dim, tar_hidden_dims[l]), activation]
            tar_input_dim = tar_hidden_dims[l]
        tar_layers += [nn.Linear(tar_input_dim, enc_hidden_dims[-1])]
        self.target = nn.Sequential(*tar_layers)

        # Prototype
        self.proto = nn.Embedding(num_prototype, enc_hidden_dims[-1])

        # Optimizer
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

    @property
    def output_dim(self) -> int:
        return STATE_DIM + self.num_latent

    def forward(self, obs_history):
        return format_encoder_output(self.encoder(obs_history.detach())).detach()

    def update(self, obs_history, next_critic_obs, lr=None):
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.learning_rate
                
        n = self.num_one_step_obs
        target_velocity, target_height, target_contact, target_speed, _ = split_encoder_output(
            next_critic_obs[:, n : n + STATE_DIM].detach()
        )
        next_obs = next_critic_obs.detach()[:, 3 : n + 3]

        velocity, height, contact, foot_speed, z_s = split_encoder_output(self.encoder(obs_history))
        z_t = self.target(next_obs)

        z_s = F.normalize(z_s, dim=-1, p=2)
        z_t = F.normalize(z_t, dim=-1, p=2)

        with torch.no_grad():
            w = self.proto.weight.data.clone()
            w = F.normalize(w, dim=-1, p=2)
            self.proto.weight.copy_(w)

        score_s = z_s @ self.proto.weight.T
        score_t = z_t @ self.proto.weight.T

        with torch.no_grad():
            q_s = sinkhorn(score_s)
            q_t = sinkhorn(score_t)

        log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)

        swap_loss = -0.5 * (q_s * log_p_t + q_t * log_p_s).mean()
        velocity_loss = F.mse_loss(velocity, target_velocity)
        height_loss = F.mse_loss(height, target_height)
        contact_loss = F.binary_cross_entropy_with_logits(contact, target_contact)
        speed_loss = F.mse_loss(foot_speed, target_speed)
        losses = velocity_loss + height_loss + contact_loss + speed_loss + swap_loss

        self.optimizer.zero_grad()
        losses.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Detached tensors, so that logging does not wait for the GPU in every mini-batch.
        return {
            "velocity": velocity_loss.detach(),
            "foot_height": height_loss.detach(),
            "foot_contact": contact_loss.detach(),
            "foot_speed": speed_loss.detach(),
            "contact_accuracy": ((contact > 0) == (target_contact > 0.5)).float().mean(),
            "swap": swap_loss.detach(),
        }


@torch.no_grad()
def sinkhorn(out, eps=0.05, iters=3):
    Q = torch.exp(out / eps).T
    K, B = Q.shape[0], Q.shape[1]
    Q /= Q.sum()

    for it in range(iters):
        # normalize each row: total weight per prototype must be 1/K
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= K

        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B
    return (Q * B).T


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "silu":
        return nn.SiLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None