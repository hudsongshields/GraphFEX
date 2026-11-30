
import math
from typing import List, Optional
from ..helpers.maximin import maximin_group_ids
from ..models.learnable_tree import FEX
import torch
import torch.nn.functional as F

# the easy loop way
def test_total_loss(batch_x, batch_dy_val, self_tree, inter_tree, adj_matrix):
    device = batch_x.device
    B, G, D = batch_x.shape

    # forcing: run each node independently
    group_inputs = batch_x.reshape(B * G, D)
    forcing_out = self_tree(group_inputs).reshape(B, G, 1)  # [B, G, 1]
    forcing_out = forcing_out.squeeze(-1) # [B, G]

    # interaction: explicit loop, no scatter
    interaction_out = torch.zeros(B, G, device=device)
    for i in range(G):
        neighbors = adj_matrix[i].nonzero(as_tuple=True)[0]
        for j in neighbors:
            inter_input = torch.cat([batch_x[:, i, :], batch_x[:, j, :]], dim=-1)  # [B, 6]
            interaction_out[:, i] += adj_matrix[i, j] * inter_tree(inter_input).reshape(B)

    pred = forcing_out # + interaction_out
    
    loss = F.mse_loss(pred, batch_dy_val[:, :, 0])
    return loss


def predict_derivatives(
    batch_x,
    self_tree,
    inter_tree=None,
    adj_mat_nodes=None,
    adj_mat_edges=None,
    edge_weights=None,
    score_nodes=None,
):
    B, G, D = batch_x.shape
    if score_nodes is not None:
        score_nodes = score_nodes.to(device=batch_x.device, dtype=torch.long)
        score_x = batch_x[:, score_nodes, :]
        forcing_out = self_tree(score_x.reshape(B * score_nodes.numel(), D)).reshape(B, score_nodes.numel(), 1)
    else:
        forcing_out = self_tree(batch_x.reshape(B * G, D)).reshape(B, G, 1)
    batch_dy = forcing_out

    if inter_tree is not None and adj_mat_nodes.numel() > 0:
        num_edges = adj_mat_nodes.numel()
        inter_sources = batch_x[:, adj_mat_nodes, :]
        inter_edges = batch_x[:, adj_mat_edges, :]
        edge_inputs = torch.cat([inter_sources, inter_edges], dim=-1)
        inter_out = inter_tree(edge_inputs.reshape(B * num_edges, -1)).reshape(B, num_edges, 1)
        if edge_weights is not None:
            inter_out = inter_out * edge_weights.view(1, num_edges, 1)

        if score_nodes is not None:
            global_to_local = torch.full((G,), -1, device=batch_x.device, dtype=torch.long)
            global_to_local[score_nodes] = torch.arange(score_nodes.numel(), device=batch_x.device)
            local_nodes = global_to_local[adj_mat_nodes]
            if torch.any(local_nodes < 0):
                raise ValueError("adj_mat_nodes must be filtered to score_nodes when score_nodes is provided")
            scatter_size = score_nodes.numel()
        else:
            local_nodes = adj_mat_nodes
            scatter_size = G

        local_idx = local_nodes.view(1, num_edges, 1).expand(B, num_edges, 1)
        interaction_out = torch.zeros(B, scatter_size, 1, device=batch_x.device, dtype=forcing_out.dtype)
        interaction_out.scatter_add_(1, local_idx, inter_out)
        batch_dy = forcing_out + interaction_out

    return batch_dy


def total_loss(
    batch_x,
    batch_dy_val,
    self_tree,
    inter_tree=None,
    adj_mat_nodes=None,
    adj_mat_edges=None,
    edge_weights=None,
    score_nodes=None,
):
    batch_dy = predict_derivatives(
        batch_x,
        self_tree,
        inter_tree,
        adj_mat_nodes,
        adj_mat_edges,
        edge_weights,
        score_nodes,
    )
    if score_nodes is not None:
        score_nodes = score_nodes.to(device=batch_x.device, dtype=torch.long)
        batch_dy_val = batch_dy_val[:, score_nodes, :]
    return F.mse_loss(batch_dy, batch_dy_val)


def group_loss(
    batch_x,
    batch_dy_val,
    self_tree,
    inter_tree,
    adj_mat_nodes,
    adj_mat_edges,
    edge_weights,
    num_groups,
    *,
    reweight_edges: bool = False,
    score_nodes=None,
    grouping: str = "random",
    group_id=None,
):
    device = batch_x.device
    num_nodes = batch_x.size(1)

    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    if num_groups > num_nodes:
        raise ValueError("num_groups cannot exceed num_nodes")

    min_group_size = num_nodes // num_groups
    if min_group_size <= 1:
        raise ValueError("num_groups leaves singleton batches; RBM interaction estimates need group_size > 1")

    adj_mat_nodes = adj_mat_nodes.to(device=device, dtype=torch.long)
    adj_mat_edges = adj_mat_edges.to(device=device, dtype=torch.long)

    if grouping not in {"random", "maximin"}:
        raise ValueError("grouping must be 'random' or 'maximin'")

    if group_id is None:
        if grouping == "maximin":
            group_id = maximin_group_ids(num_nodes, adj_mat_nodes, adj_mat_edges, num_groups)
        else:
            permutation = torch.randperm(num_nodes, device=device)
            group_id = torch.empty(num_nodes, device=device, dtype=torch.long)
            group_id[permutation] = (
                torch.arange(num_nodes, device=device, dtype=torch.long) * num_groups // num_nodes
            )
    group_id = group_id.to(device=device, dtype=torch.long)
    group_sizes = torch.bincount(group_id, minlength=num_groups)

    # Retain only edges whose endpoints belong to the same group
    edge_mask = (group_id[adj_mat_nodes] == group_id[adj_mat_edges])

    group_adj_nodes = adj_mat_nodes[edge_mask]
    group_adj_edges = adj_mat_edges[edge_mask]
    group_edge_weights = edge_weights[edge_mask]
    # The keep probability below is for a uniform random partition. A maximin
    # partition puts each pair together either always or never, so that factor
    # is not an importance weight.
    if reweight_edges and grouping == "random":
        # A fixed pair of distinct nodes lands in the same random batch with
        # probability (s_b - 1) / (num_nodes - 1), where s_b is the retained
        # batch size.  Reweight retained edges so the sampled interaction sum is
        # unbiased for the full graph sum.
        retained_group_sizes = group_sizes[group_id[group_adj_nodes]].to(group_edge_weights.dtype)
        keep_prob = (retained_group_sizes - 1.0) / (num_nodes - 1)
        group_edge_weights = group_edge_weights / keep_prob

    return total_loss(
        batch_x,
        batch_dy_val,
        self_tree,
        inter_tree,
        group_adj_nodes,
        group_adj_edges,
        group_edge_weights,
        score_nodes=score_nodes,
    )


def build_variational_windows(
    real_x_timeseries,
    times,
    dt,
    window_width,
    window_stride=1,
    trajectory_ids=None,
    target_dim=0,
):
    """Precompute valid chronological windows, test function integrals, and observed integrals

    """
    if real_x_timeseries.ndim != 3:
        raise ValueError("real_x_timeseries must have shape (timesteps, nodes, state_dim)")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not isinstance(window_width, int) or window_width < 3 or window_width % 2 == 0:
        raise ValueError("window_width must be an odd integer of at least 3")
    if not isinstance(window_stride, int) or window_stride <= 0:
        raise ValueError("window_stride must be a positive integer")

    num_timesteps, num_nodes, state_dim = real_x_timeseries.shape
    if target_dim < 0 or target_dim >= state_dim:
        raise ValueError("target_dim must identify a state dimension in real_x_timeseries")
    times = torch.as_tensor(times, device=real_x_timeseries.device, dtype=torch.float64)
    if times.ndim != 1 or times.numel() != num_timesteps:
        raise ValueError("times must be a one-dimensional timestamp for every observation")


    if trajectory_ids is None:
        trajectory_ids = torch.zeros(num_timesteps, device=times.device, dtype=torch.long)
    else:
        trajectory_ids = torch.as_tensor(trajectory_ids, device=times.device).reshape(-1)
        if trajectory_ids.numel() != num_timesteps:
            raise ValueError("trajectory_ids must contain one ID for every observation")

    radius = window_width // 2
    centers = torch.arange(radius, num_timesteps - radius, window_stride,
        device=real_x_timeseries.device,
    )
    
    offsets = torch.arange(-radius, radius + 1, device=centers.device)
    window_indices = centers[:, None] + offsets[None, :]
    window_times = times[window_indices]
    # check that all windows belong to the same trajectory
    window_ids = trajectory_ids[window_indices]
    same_trajectory = torch.all(window_ids == window_ids[:, :1], dim=1)

    # Check for dropped frames or sensor hiccups within windows
    correct_spacing = torch.isclose(
        window_times[:, 1:] - window_times[:, :-1],
        torch.as_tensor(dt, device=times.device, dtype=times.dtype),
        rtol=1e-4,
        atol=max(1e-8, abs(dt) * 1e-6),
    ).all(dim=1)
    valid = same_trajectory & correct_spacing
    window_indices = window_indices[valid]
    if window_indices.numel() == 0:
        raise ValueError("no valid windows remain after checking timestamps and trajectory boundaries")

    # Compute test function
    relative_times = offsets.to(dtype=times.dtype) * dt
    half_width = radius * dt
    normalized = relative_times / half_width
    test_function = (1 - normalized.square()).square().to(real_x_timeseries.dtype)
    test_function_deriv = (-4 * relative_times / (half_width ** 2) * (1 - normalized.square())).to(real_x_timeseries.dtype)

    observed_windows = real_x_timeseries[window_indices]
    observed_integrals = -dt * torch.einsum(
        "w,kwnd->knd",
        test_function_deriv,
        observed_windows[..., target_dim:target_dim + 1],
    )
    return window_indices[:, 0], test_function, test_function_deriv, observed_integrals


def variational_loss_formulation(
    real_x_timeseries,
    predicted_dy_timeseries,
    test_function,
    test_function_deriv,
    dt,
    *,
    window_starts=None,
    observed_data_integrals=None,
    target_dim=0,
    node_indices=None,
):
    """
    Compute the weak-form residual MSE over chronological windows.

    ``real_x_timeseries`` has shape (T, N, D), while predictions may be either
    (T, N, D_out) or already gathered as (K, W, N, D_out). ``window_starts``
    identifies windows in the former case and is also required when gathering
    observed states. Precomputed ``observed_data_integrals`` may be supplied
    with shape (K, N, 1).
    """
    if test_function.ndim != 1 or test_function_deriv.ndim != 1:
        raise ValueError("test_function and test_function_deriv must be one-dimensional")
    if test_function.shape != test_function_deriv.shape:
        raise ValueError("test_function and test_function_deriv must have the same shape")
    if predicted_dy_timeseries.ndim == 3:
        if window_starts is None:
            raise ValueError("window_starts are required for full-timeseries predictions")
        window_offsets = torch.arange(
            test_function.numel(), device=predicted_dy_timeseries.device
        )
        prediction_indices = window_starts.to(
            device=predicted_dy_timeseries.device, dtype=torch.long
        )[:, None] + window_offsets[None, :]
        predicted_windows = predicted_dy_timeseries[prediction_indices]
    elif predicted_dy_timeseries.ndim == 4:
        predicted_windows = predicted_dy_timeseries
    else:
        raise ValueError("predicted_dy_timeseries must have 3 or 4 dimensions")

    if predicted_windows.size(1) != test_function.numel():
        raise ValueError("prediction window width must match the test-function weights")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    weights = test_function.to(
        device=predicted_windows.device, dtype=predicted_windows.dtype
    )
    if observed_data_integrals is None:
        if real_x_timeseries.ndim != 3 or window_starts is None:
            raise ValueError("window_starts are required to compute observed-data integrals")
        window_offsets = torch.arange(
            weights.numel(), device=real_x_timeseries.device
        )
        state_indices = window_starts.to(
            device=real_x_timeseries.device, dtype=torch.long
        )[:, None] + window_offsets[None, :]
        observed_windows = real_x_timeseries[state_indices]
        if target_dim < 0 or target_dim >= observed_windows.size(-1):
            raise ValueError("target_dim must identify a state dimension")
        deriv_weights = test_function_deriv.to(
            device=observed_windows.device, dtype=observed_windows.dtype
        )
        observed_data_integrals = -dt * torch.einsum(
            "w,kwnd->knd",
            deriv_weights,
            observed_windows[..., target_dim:target_dim + 1],
        )

    observed_data_integrals = observed_data_integrals.to(
        device=predicted_windows.device, dtype=predicted_windows.dtype
    )
    if node_indices is not None:
        node_indices = node_indices.to(device=predicted_windows.device, dtype=torch.long)
        predicted_windows = predicted_windows[:, :, node_indices, :]
        observed_data_integrals = observed_data_integrals[:, node_indices, :]
    if observed_data_integrals.shape != (
        predicted_windows.size(0),
        predicted_windows.size(2),
        predicted_windows.size(3),
    ):
        raise ValueError(
            "observed-data integrals must match the prediction window, node, and output dimensions"
        )

    predicted_integrals = dt * torch.einsum(
        "w,kwnd->knd", weights, predicted_windows
    )
    residual = (predicted_integrals - observed_data_integrals) / (dt * weights.sum())
    return residual.square().mean()