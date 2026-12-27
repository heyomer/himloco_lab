"""Map errors in numbers that mean something for a foot."""

import torch

from .config import GridCfg


def near_edge(truth: torch.Tensor, step: float = 0.04) -> torch.Tensor:
    """Cells that touch a height step, from maps (B, X, Y)."""
    edge = torch.zeros_like(truth, dtype=torch.bool)
    jump = truth.diff(dim=1).abs() > step
    edge[:, 1:] |= jump
    edge[:, :-1] |= jump
    jump = truth.diff(dim=2).abs() > step
    edge[:, :, 1:] |= jump
    edge[:, :, :-1] |= jump
    return edge


def map_errors(height, log_variance, observed, truth, grid: GridCfg) -> dict[str, float]:
    """Mean errors in cm and the share of good cells in percent, for cells with and without a measurement."""
    error = (height - truth).abs()
    seen, edge = observed > grid.empty, near_edge(truth)
    inside = error < 2.0 * (0.5 * log_variance).exp()

    def mean(x, mask):
        return float(x[mask].float().mean()) if mask.any() else float("nan")

    return {
        "seen cm": 100 * mean(error, seen & ~edge),
        "seen edge cm": 100 * mean(error, seen & edge),
        "hidden cm": 100 * mean(error, ~seen),
        "raw seen cm": 100 * mean((observed - truth).abs(), seen & ~edge),
        "raw edge cm": 100 * mean((observed - truth).abs(), seen & edge),
        "within 3 cm %": 100 * mean(error < 0.03, seen),
        "inside 2 sigma %": 100 * mean(inside, torch.ones_like(seen)),
    }
