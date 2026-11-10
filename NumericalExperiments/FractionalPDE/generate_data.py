"""Data generation for a graph-discretized fractional diffusion equation."""

from dataclasses import dataclass
import math

import torch


@dataclass
class FractionalDiffusionData:
    grid: torch.Tensor
    times: torch.Tensor
    states: torch.Tensor
    derivatives: torch.Tensor
    adjacency: torch.Tensor
    length: float
    periodic: bool


def spatial_grid(
    num_nodes: int,
    length: float = 2.0 * math.pi,
    *,
    periodic: bool = True,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    if num_nodes < 4:
        raise ValueError("num_nodes must be at least 4")
    if periodic:
        return torch.arange(num_nodes, dtype=dtype) * (length / num_nodes)
    return torch.linspace(0.0, length, num_nodes, dtype=dtype)


def periodic_grid(
    num_nodes: int,
    length: float = 2.0 * math.pi,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    return spatial_grid(num_nodes, length, periodic=True, dtype=dtype)


def fractional_normalization(alpha: float) -> float:
    """Return the one-dimensional fractional-Laplacian normalization."""
    if not 0.0 < alpha < 2.0:
        raise ValueError("alpha must lie in (0, 2)")
    numerator = 2.0**alpha * math.gamma((1.0 + alpha) / 2.0)
    denominator = math.sqrt(math.pi) * abs(math.gamma(-alpha / 2.0))
    return numerator / denominator


def fractional_adjacency(
    num_nodes: int,
    alpha: float,
    length: float = 2.0 * math.pi,
    *,
    periodic: bool = True,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build dense periodic quadrature weights for order ``alpha``.

    For grid spacing h and periodic distance d_ij, the off-diagonal weight is
    C(alpha) h / d_ij**(1 + alpha). The diagonal is zero because the pairwise
    interaction is represented as u_j - u_i.
    """
    grid = spatial_grid(num_nodes, length, periodic=periodic, dtype=dtype)
    separation = torch.abs(grid[:, None] - grid[None, :])
    distance = (
        torch.minimum(separation, length - separation)
        if periodic
        else separation
    )
    mask = ~torch.eye(num_nodes, dtype=torch.bool)
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=dtype)
    h = length / (num_nodes if periodic else num_nodes - 1)
    adjacency[mask] = (
        fractional_normalization(alpha)
        * h
        / distance[mask].pow(1.0 + alpha)
    )
    return adjacency


def graph_laplacian(adjacency: torch.Tensor) -> torch.Tensor:
    """Return L such that (L u)_i = sum_j A_ij (u_j - u_i)."""
    return adjacency - torch.diag(adjacency.sum(dim=1))


def initial_condition(grid: torch.Tensor) -> torch.Tensor:
    """Use several Fourier modes so alpha and diffusivity are identifiable."""
    return (
        torch.sin(grid)
        + 0.5 * torch.sin(3.0 * grid)
        + 0.25 * torch.cos(5.0 * grid)
    )


def add_gaussian_noise_db(data: torch.Tensor, snr_db: float) -> torch.Tensor:
    signal_power = data.var(correction=1)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    return data + torch.sqrt(noise_power) * torch.randn_like(data)


def five_point_derivative(
    states: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if states.size(0) < 5:
        raise ValueError("five-point derivatives need at least 5 time samples")
    derivatives = (
        states[:-4]
        - 8.0 * states[1:-3]
        + 8.0 * states[3:-1]
        - states[4:]
    ) / (12.0 * dt)
    return states[2:-2], derivatives


def local_polynomial_derivative(
    states: torch.Tensor,
    dt: float,
    window_length: int = 21,
    polynomial_order: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth and differentiate each trajectory with a local polynomial fit."""
    if window_length % 2 != 1:
        raise ValueError("window_length must be odd")
    if polynomial_order >= window_length:
        raise ValueError("polynomial_order must be smaller than window_length")
    if states.size(0) < window_length:
        raise ValueError("states has fewer samples than window_length")

    half_window = window_length // 2
    offsets = torch.arange(
        -half_window,
        half_window + 1,
        dtype=states.dtype,
        device=states.device,
    )
    design = torch.stack(
        [offsets.pow(order) for order in range(polynomial_order + 1)],
        dim=1,
    )
    coefficients = torch.linalg.pinv(design)
    smooth_weights = coefficients[0]
    derivative_weights = coefficients[1] / dt
    windows = states.unfold(0, window_length, 1)
    smoothed = torch.einsum("tnw,w->tn", windows, smooth_weights)
    derivatives = torch.einsum("tnw,w->tn", windows, derivative_weights)
    return smoothed, derivatives


def evolve_fractional_diffusion(
    initial_state: torch.Tensor,
    times: torch.Tensor,
    adjacency: torch.Tensor,
    diffusivity: float,
) -> torch.Tensor:
    """Evaluate the exact solution of the finite-dimensional linear system."""
    operator = graph_laplacian(adjacency)
    eigenvalues, eigenvectors = torch.linalg.eigh(operator)
    coefficients = eigenvectors.T @ initial_state
    decay = torch.exp(diffusivity * times[:, None] * eigenvalues[None, :])
    return (decay * coefficients[None, :]) @ eigenvectors.T


def make_timeseries(
    num_samples: int = 201,
    num_nodes: int = 64,
    alpha: float = 1.8,
    diffusivity: float = 0.05,
    final_time: float = 1.0,
    snr_db: float | None = None,
    smoothing_window: int = 71,
    periodic: bool = False,
    length: float = 2.0 * math.pi,
    seed: int = 42,
) -> FractionalDiffusionData:
    """Generate states and either exact or five-point time derivatives."""
    if num_samples < 5:
        raise ValueError("num_samples must be at least 5")
    torch.manual_seed(seed)
    grid = spatial_grid(num_nodes, length, periodic=periodic)
    times = torch.linspace(0.0, final_time, num_samples, dtype=grid.dtype)
    adjacency = fractional_adjacency(
        num_nodes,
        alpha,
        length,
        periodic=periodic,
        dtype=grid.dtype,
    )
    states_2d = evolve_fractional_diffusion(
        initial_condition(grid), times, adjacency, diffusivity
    )

    if snr_db is None:
        derivatives_2d = diffusivity * states_2d @ graph_laplacian(adjacency).T
    else:
        states_2d = add_gaussian_noise_db(states_2d, snr_db)
        dt = float(times[1] - times[0])
        window_length = min(
            smoothing_window,
            num_samples if num_samples % 2 == 1 else num_samples - 1,
        )
        states_2d, derivatives_2d = local_polynomial_derivative(
            states_2d,
            dt,
            window_length=window_length,
        )
        half_window = window_length // 2
        times = times[half_window:-half_window]

    return FractionalDiffusionData(
        grid=grid,
        times=times,
        states=states_2d.unsqueeze(-1).to(torch.float32),
        derivatives=derivatives_2d.unsqueeze(-1).to(torch.float32),
        adjacency=adjacency.to(torch.float32),
        length=length,
        periodic=periodic,
    )
