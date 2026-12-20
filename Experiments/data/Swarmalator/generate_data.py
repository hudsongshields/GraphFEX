import math

import torch

from Experiments.data.HR.generate_data import add_gaussian_noise_db, make_adjacency
from FEX.helpers import numerical_deriv


def swarmalator_rhs(
    state: torch.Tensor,
    adjacency: torch.Tensor,
    J: float = 1.0,
    K: float = 1.0,
    omega: float | torch.Tensor = 0.0,
):
    """Evaluate spatial and phase dynamics for states ordered as x, y, z, theta."""
    differences = state.unsqueeze(0) - state.unsqueeze(1)
    dx = differences[:, :, 0]
    dy = differences[:, :, 1]
    dz = differences[:, :, 2]
    dtheta = differences[:, :, 3]

    active = adjacency != 0
    active = active & ~torch.eye(state.size(0), dtype=torch.bool, device=state.device)
    distance_squared = dx.square() + dy.square() + dz.square()
    if torch.any(active & (distance_squared == 0)):
        raise ValueError("Connected swarmalators cannot occupy the same position.")

    safe_distance_squared = torch.where(active, distance_squared, 1.0)
    weights = torch.where(active, adjacency, 0.0)
    spatial = weights * (1.0 + J * torch.cos(dtheta) - 1.0 / safe_distance_squared)

    return torch.stack(
        (
            (spatial * dx).sum(dim=1),
            (spatial * dy).sum(dim=1),
            (spatial * dz).sum(dim=1),
            omega + (weights * K * torch.sin(dtheta) / safe_distance_squared).sum(dim=1),
        ),
        dim=-1,
    )


def rk4_step(
    state: torch.Tensor,
    adjacency: torch.Tensor,
    dt: float,
    J: float = 1.0,
    K: float = 1.0,
    omega: float | torch.Tensor = 0.0,
):
    k1 = swarmalator_rhs(state, adjacency, J, K, omega)
    k2 = swarmalator_rhs(state + 0.5 * dt * k1, adjacency, J, K, omega)
    k3 = swarmalator_rhs(state + 0.5 * dt * k2, adjacency, J, K, omega)
    k4 = swarmalator_rhs(state + dt * k3, adjacency, J, K, omega)
    return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def make_timeseries(
    num_samples: int,
    adjacency: torch.Tensor,
    snr: int | None = None,
    dt: float = 0.01,
    smoothing: bool = False,
    J: float = 1.0,
    K: float = 1.0,
    omega: float | torch.Tensor = 0.0,
    num_trajectories: int = 1,
):
    """Generate observations and derivatives with coordinates x, y, z, theta."""

    if num_samples < (11 if smoothing else 5):
        raise ValueError("At least 5 samples are required, or 11 with smoothing.")
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if num_trajectories < 1:
        raise ValueError("num_trajectories must be positive.")

    num_nodes = adjacency.size(0)
    all_states = []
    all_derivatives = []
    
    for _ in range(num_trajectories):
        states = torch.empty(num_samples, num_nodes, 4, device=adjacency.device, dtype=adjacency.dtype)
        states[0, :, :3].uniform_(-2.0, 2.0)
        states[0, :, 3].uniform_(-math.pi, math.pi)

        with torch.no_grad():
            for t in range(1, num_samples):
                states[t] = rk4_step(states[t - 1], adjacency, dt, J, K, omega)

        observed_states = states.clone()
        if snr is not None:
            observed_states = add_gaussian_noise_db(observed_states, snr)
        if smoothing:
            observed_states, observed_derivatives = numerical_deriv.smoothed_five_point(observed_states, dt=dt)
        else:
            observed_states, observed_derivatives = numerical_deriv.five_point(observed_states, dt=dt)
        all_states.append(observed_states)
        all_derivatives.append(observed_derivatives)

    return torch.cat(all_states, dim=0).cpu(), torch.cat(all_derivatives, dim=0).cpu()