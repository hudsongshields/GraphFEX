from pathlib import Path

import numpy as np
import torch
from scipy.signal import hilbert

from FEX.helpers import numerical_deriv


DATA_DIR = Path(__file__).parent
DEFAULT_DT = 1.0 / 30000.0
NUM_NODES = 28


def make_data(
    data_dir: str | Path = DATA_DIR,
    network: int = 1,
    coupling: int = 20,
    repetition: int = 1,
    dt: float = DEFAULT_DT,
    timesteps: int | None = None,
    smoothing: bool = False,
    phase: bool = False, # Extract unwrapped phase instead of raw voltage
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:


    if not 1 <= repetition <= 3:
        raise ValueError("repetition must be between 1 and 3")

    data_dir = Path(data_dir)

    adjacency_path = (data_dir / "Structure" / f"Net_{network}.dat")

    timeseries_path = (
        data_dir / f"R{network}" /
        f"ST_{coupling}_{repetition}.dat"
    )

    edges = np.loadtxt(adjacency_path, ndmin=2)
    states = np.loadtxt(timeseries_path)

    edges = edges.astype(int) - 1
    adjacency = np.zeros((NUM_NODES, NUM_NODES))
    adjacency[edges[:, 0], edges[:, 1]] = 1
    adjacency[edges[:, 1], edges[:, 0]] = 1

    if states.ndim != 2 or states.shape[1] != NUM_NODES:
        raise ValueError(
            f"Unexpected timeseries shape: {states.shape}"
        )

    if not np.isfinite(states).all():
        raise ValueError("Nonfinite values in experimental data")

    # Optional phase extraction along the temporal dimension.
    # Perform before truncation to reduce boundary artifacts.
    if phase:
        states = states - states.mean(axis=0, keepdims=True)
        states = np.unwrap(
            np.angle(hilbert(states, axis=0)),
            axis=0,
        )

    if timesteps is not None:
        if timesteps > states.shape[0]:
            raise ValueError(
                f"Requested {timesteps} timesteps, "
                f"but only {states.shape[0]} are available"
            )

        states = states[:timesteps]

    min_timesteps = 11 if smoothing else 5

    if states.shape[0] < min_timesteps:
        raise ValueError(
            f"At least {min_timesteps} timesteps are required"
        )

    adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
    states = torch.as_tensor(states, dtype=torch.float32).unsqueeze(-1)

    if smoothing:
        timeseries, derivatives = numerical_deriv.smoothed_five_point(states, dt=dt)
    else:
        timeseries, derivatives = numerical_deriv.five_point(states, dt=dt)

    return adjacency, timeseries, derivatives