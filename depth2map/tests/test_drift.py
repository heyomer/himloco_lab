import torch

from depth2map.estimators import drift


def test_drift_adds_up_and_skips_restarts():
    velocity, started = torch.zeros(100, 2, 3), torch.zeros(100, 2, dtype=torch.bool)
    velocity[..., 0], started[30, 1] = 0.6, True
    estimate = velocity + torch.tensor([0.05, 0.0, 0.0])
    estimate[::2, :, 1] += 0.2  # noise without a mean does not move the robot
    estimate[1::2, :, 1] -= 0.2
    way, whole = drift(estimate, velocity, started, steps=50)
    assert way.shape == (2, 2, 3) and whole.tolist() == [[True, False], [True, True]]
    assert torch.allclose(way[..., 0], torch.tensor(0.05)) and way[..., 1].abs().max() < 1e-6
