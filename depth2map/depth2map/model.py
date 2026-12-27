"""Small U-Net that completes and cleans a local height grid and says how sure it is, after AME-2, section V."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GridCfg

CENTRE = -0.345
SCALE = 0.3
"""The network sees heights around those of a standing robot, in units of SCALE."""
GATE_START = 4.0


def _block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU()
    )


class MapNet(nn.Module):
    """Input (B, X, Y): highest measured point of each cell relative to the base, ``grid.empty`` without a point.
    Output: height (B, X, Y) and log variance (B, X, Y)."""

    def __init__(self, grid: GridCfg | None = None, channels: tuple[int, int, int] = (24, 48, 96)):
        super().__init__()
        grid = grid or GridCfg()
        self.empty = float(grid.empty)
        self.channels = tuple(channels)
        a, b, c = channels
        self.enter = _block(2, a)
        self.down1 = _block(a, b)
        self.down2 = _block(b, c)
        self.middle = _block(c, c)
        self.up1 = _block(c + b, b)
        self.up2 = _block(b + a, a)
        self.head = nn.Conv2d(a, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        known = (observed > self.empty).to(observed.dtype)
        height = (observed - CENTRE) / SCALE
        x0 = self.enter(torch.stack((height, known), dim=1))
        x1 = self.down1(F.max_pool2d(x0, 2))
        x2 = self.middle(self.down2(F.max_pool2d(x1, 2)))
        x = self.up1(torch.cat((F.interpolate(x2, scale_factor=2.0, mode="nearest"), x1), dim=1))
        x = self.up2(torch.cat((F.interpolate(x, scale_factor=2.0, mode="nearest"), x0), dim=1))
        # Full precision here: half precision would round the heights to steps of up to 5 mm.
        with torch.autocast(x.device.type, enabled=False):
            raw, gate, log_variance = self.head(x.float()).unbind(1)
        # The training starts from the measurement where there is one and from the network elsewhere. AME-2 has no such
        # start. In a short test on equal data it cut the error of measured cells from about 5 cm to 2 cm.
        gate = torch.sigmoid(gate + GATE_START * (1.0 - 2.0 * known))
        estimate = gate * raw + (1.0 - gate) * height
        # In m^2, between (3 mm)^2 and (1 m)^2.
        log_variance = -5.8 + 5.8 * torch.tanh(log_variance / 4.0)
        return estimate * SCALE + CENTRE, log_variance


def map_loss(height, log_variance, truth, beta: float = 0.5) -> torch.Tensor:
    """Beta-NLL (Seitzer et al. 2022), averaged with the total variation of the true map as weight, as in AME-2."""
    variance = log_variance.exp()
    nll = 0.5 * (log_variance + (truth - height) ** 2 / variance)
    per_map = (variance.detach() ** beta * nll).mean(dim=(1, 2))
    variation = truth.diff(dim=1).abs().mean(dim=(1, 2)) + truth.diff(dim=2).abs().mean(dim=(1, 2))
    # The constant keeps flat ground in the training.
    weight = variation + 0.01
    return (weight / weight.sum() * per_map).sum()
