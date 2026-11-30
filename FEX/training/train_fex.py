from pathlib import Path
from typing import List, Optional

from ..models.learnable_tree import FEX
from .train_configs import FEXConfig
import torch
import torch.nn.functional as F
import math
from torch.utils.data import DataLoader, SequentialSampler
from ..helpers.maximin import maximin_group_ids
from .loss_funcs import (
    build_variational_windows,
    group_loss,
    predict_derivatives,
    total_loss,
    variational_loss_formulation,
)
from .tree_helpers import copy_fex_state_, get_noise_stds


def _expression_summary(tree: FEX):
    if hasattr(tree, "expression_summary"):
        return tree.expression_summary()
    return str(tree)


def _clone_fex_state(tree: FEX) -> dict:
    return {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in tree.state_dict().items()
    }


def _prepare_variational_data(dataloader, config: FEXConfig, device):
    if not isinstance(dataloader, DataLoader) or not isinstance(
        dataloader.sampler, SequentialSampler
    ):
        raise ValueError("weak formulation requires a DataLoader with shuffle=False and chronological sampling")
    
    dataset = dataloader.dataset

    states, targets, times = dataset.tensors[:3]

    trajectory_ids = dataset.tensors[3] if len(dataset.tensors) > 3 else None
    states = states.to(device)
    if trajectory_ids is not None:
        trajectory_ids = trajectory_ids.to(device)

    starts, test_function, test_function_deriv, observed_integrals = (
        build_variational_windows(
            states,
            times.to(device),
            config.weak_dt,
            config.weak_window_width,
            1 if config.weak_window_stride is None else config.weak_window_stride,
            trajectory_ids=trajectory_ids,
            target_dim=config.target_dim,
        )
    )
    return {
        "states": states,
        "starts": starts,
        "test_function": test_function,
        "test_function_deriv": test_function_deriv,
        "observed_integrals": observed_integrals,
    }


def _variational_batch_loss(
    window_data,
    window_ids,
    forcing_tree,
    inter_tree=None,
    adj_mat_nodes=None,
    adj_mat_edges=None,
    edge_weights=None,
    *,
    dt,
    target_dim=0,
    score_nodes=None,
):
    window_ids = window_ids.to(device=window_data["states"].device, dtype=torch.long)
    starts = window_data["starts"][window_ids]
    offsets = torch.arange(window_data["test_function"].numel(), device=starts.device)
    timestep_indices = starts[:, None] + offsets[None, :]
    unique_timesteps, inverse = torch.unique(timestep_indices.reshape(-1), sorted=True, return_inverse=True)

    unique_states = window_data["states"][unique_timesteps]
    unique_predictions = predict_derivatives(
        unique_states,
        forcing_tree,
        inter_tree,
        adj_mat_nodes,
        adj_mat_edges,
        edge_weights,
        score_nodes=score_nodes,
    )
    predicted_windows = unique_predictions[
        inverse.reshape(timestep_indices.shape)
    ]
    observed_integrals = window_data["observed_integrals"][window_ids]
    if score_nodes is not None:
        observed_integrals = observed_integrals[:, score_nodes, :]
    return variational_loss_formulation(
        window_data["states"],
        predicted_windows,
        window_data["test_function"],
        window_data["test_function_deriv"],
        dt,
        window_starts=starts,
        observed_data_integrals=observed_integrals,
        target_dim=target_dim,
    )


def _window_batches(num_windows, batch_size, *, shuffle):
    if shuffle:
        order = torch.randperm(num_windows)
    else:
        order = torch.arange(num_windows)
    return order.split(batch_size)


def _variational_lbfgs(window_data, batch_size, config, forcing_tree,
                       inter_tree=None, nodes=None, edges=None, edge_weights=None,
                       score_nodes=None):
    parameters = list(forcing_tree.parameters())
    if inter_tree is not None:
        parameters += list(inter_tree.parameters())
    optimizer = torch.optim.LBFGS(
        parameters, lr=config.bfgs_lr, max_iter=config.bfgs_epochs,
        line_search_fn="strong_wolfe",
    )
    batches = _window_batches(len(window_data["starts"]), batch_size, shuffle=False)
    total_windows = len(window_data["starts"])

    def objective(backward):
        total_loss_value = window_data["states"].new_zeros(())
        for window_ids in batches:
            batch_loss = _variational_batch_loss(
                window_data, window_ids, forcing_tree, inter_tree, nodes, edges,
                edge_weights, dt=config.weak_dt, target_dim=config.target_dim,
                score_nodes=score_nodes,
            )
            if not torch.isfinite(batch_loss):
                raise FloatingPointError("Non-finite weak-form loss during L-BFGS")
            weighted_loss = batch_loss * (len(window_ids) / total_windows)
            if backward:
                weighted_loss.backward()
            total_loss_value += weighted_loss.detach()
        return total_loss_value

    def closure():
        optimizer.zero_grad()
        return objective(backward=True)

    optimizer.step(closure)
    with torch.no_grad():
        return objective(backward=False).item()


def train_network_fex(
    forcing_tree: FEX,
    inter_dynam_tree: FEX,
    dataloader,
    eval_loader,
    adj_matrix,
    config: FEXConfig,
    *,
    num_groups=1,
    rbm_reweight: bool = False,
    grouping: str = "random",
    score_nodes=None,
    device="cuda" if torch.cuda.is_available() else "cpu",
    verbose: bool = False,
    log_every: int = 0,
):
    if config.loss_formulation not in {"strong", "weak"}:
        raise ValueError("loss_formulation must be 'strong' or 'weak'")

    forcing_tree = forcing_tree.to(device)
    forcing_tree.train()
    inter_dynam_tree = inter_dynam_tree.to(device)
    inter_dynam_tree.train()

    adam_optim_self = torch.optim.Adam(forcing_tree.parameters(), lr=config.lr)
    adam_optim_inter = torch.optim.Adam(inter_dynam_tree.parameters(), lr=config.inter_lr)


    # Precompute edge indices - used by both group_loss
    adj_matrix = adj_matrix.to(device)
    nodes, edges = adj_matrix.nonzero(as_tuple=True)
    interaction_indices = nodes != edges # remove diagonal
    nodes = nodes[interaction_indices].to(device)
    edges = edges[interaction_indices].to(device)
    edge_weights = adj_matrix[nodes, edges] # nonzero Aij values
    fixed_group_id = None
    if num_groups > 1 and grouping == "maximin":
        fixed_group_id = maximin_group_ids(
            adj_matrix.size(0), nodes, edges, num_groups
        ).to(device)
    score_nodes_tensor = None
    if score_nodes is not None:
        score_nodes_tensor = torch.as_tensor(score_nodes, device=device, dtype=torch.long)
        score_node_mask = torch.zeros(adj_matrix.size(0), device=device, dtype=torch.bool)
        score_node_mask[score_nodes_tensor] = True
        edge_keep = score_node_mask[nodes]
        nodes = nodes[edge_keep]
        edges = edges[edge_keep]
        edge_weights = edge_weights[edge_keep]

    window_data = None
    if config.loss_formulation == "weak":
        window_data = _prepare_variational_data(dataloader, config, device)

    best_epoch_loss = float('inf')

    inter_dynam_tree.train()
    forcing_tree.train()
    for epoch in range(config.num_epochs):
        epoch_pred_loss = 0.0
        num_batches = 0
        if config.loss_formulation == "weak":
            batch_size = dataloader.batch_size or len(window_data["starts"])
            window_batches = _window_batches(
                len(window_data["starts"]), batch_size, shuffle=True
            )
            for window_ids in window_batches:
                adam_optim_self.zero_grad()
                adam_optim_inter.zero_grad()
                pred_batch_loss = _variational_batch_loss(
                    window_data,
                    window_ids,
                    forcing_tree,
                    inter_dynam_tree,
                    nodes,
                    edges,
                    edge_weights,
                    dt=config.weak_dt,
                    target_dim=config.target_dim,
                    score_nodes=score_nodes_tensor,
                )
                if not torch.isfinite(pred_batch_loss):
                    continue
                epoch_pred_loss += pred_batch_loss.detach().item()
                pred_batch_loss.backward()
                adam_optim_self.step()
                adam_optim_inter.step()
                num_batches += 1
        else:
            for batch_x, batch_dy_val in dataloader:
                batch_dy_val = batch_dy_val[:, :, config.target_dim:config.target_dim+1]
                if device == 'cuda':
                    batch_x = batch_x.to(device, non_blocking=True)
                    batch_dy_val = batch_dy_val.to(device, non_blocking=True)
                else:
                    batch_x = batch_x.to(device)
                    batch_dy_val = batch_dy_val.to(device)

                adam_optim_self.zero_grad()
                adam_optim_inter.zero_grad()

                if num_groups > 1:
                    pred_batch_loss = group_loss(
                        batch_x,
                        batch_dy_val,
                        forcing_tree,
                        inter_dynam_tree,
                        nodes,
                        edges,
                        edge_weights,
                        num_groups,
                        reweight_edges=rbm_reweight,
                        score_nodes=score_nodes_tensor,
                        grouping=grouping,
                        group_id=fixed_group_id,
                    )
                else:
                    pred_batch_loss = total_loss(
                        batch_x,
                        batch_dy_val,
                        forcing_tree,
                        inter_dynam_tree,
                        nodes,
                        edges,
                        edge_weights,
                        score_nodes=score_nodes_tensor,
                    )
                if not torch.isfinite(pred_batch_loss):
                    continue
                epoch_pred_loss += pred_batch_loss.detach().item()
                pred_batch_loss.backward()
                adam_optim_self.step()
                adam_optim_inter.step()
                num_batches += 1
            
        if num_batches == 0:
            continue
        mean_epoch_pred_loss = epoch_pred_loss / max(1, num_batches)

        if mean_epoch_pred_loss < best_epoch_loss:
            best_epoch_loss = mean_epoch_pred_loss


        if log_every > 0 and (
            (epoch + 1) % log_every == 0
            or epoch + 1 == config.num_epochs
        ):

            print(
                f"Adam epoch {epoch + 1:>5}/{config.num_epochs}: "
                f"pred_loss={mean_epoch_pred_loss:.8e}, "
            )
    
    if config.bfgs_epochs > 0 and config.loss_formulation == "weak":
        batch_size = dataloader.batch_size or len(window_data["starts"])
        bfgs_loss = _variational_lbfgs(
            window_data, batch_size, config, forcing_tree, inter_dynam_tree,
            nodes, edges, edge_weights, score_nodes_tensor,
        )
        if log_every > 0:
            print(f"BFGS loss: {bfgs_loss:.8e}")
    elif config.bfgs_epochs > 0:
        bfgs_parameters = list(forcing_tree.parameters()) + list(inter_dynam_tree.parameters())
        bfgs_optim = torch.optim.LBFGS(
            bfgs_parameters,
            lr=config.bfgs_lr,
            max_iter=config.bfgs_epochs,
            line_search_fn="strong_wolfe",
        )

        bfgs_batches = []
        for batch_x, batch_dy_val in dataloader:
            batch_x = batch_x.to(device)
            batch_dy_val = batch_dy_val[
                :, :, config.target_dim:config.target_dim + 1
            ].to(device)
            bfgs_batches.append((batch_x, batch_dy_val))

        def closure():
            bfgs_optim.zero_grad()
            accumulated_loss = None
            valid_batches = 0
            for batch_x, batch_dy_val in bfgs_batches:
                batch_loss = total_loss(
                    batch_x,
                    batch_dy_val,
                    forcing_tree,
                    inter_dynam_tree,
                    nodes,
                    edges,
                    edge_weights,
                    score_nodes=score_nodes_tensor,
                )
                if not torch.isfinite(batch_loss):
                    continue
                accumulated_loss = (
                    batch_loss if accumulated_loss is None
                    else accumulated_loss + batch_loss
                )
                valid_batches += 1

            if valid_batches == 0 or accumulated_loss is None:
                return torch.tensor(float("inf"), device=device)

            mean_loss = accumulated_loss / valid_batches
            mean_loss.backward()
            return mean_loss

        bfgs_optim.step(closure)

        # Evaluate BFGS loss after optimization
        with torch.no_grad():
            bfgs_loss = 0.0
            valid_batches = 0
            for batch_x, batch_dy_val in bfgs_batches:
                batch_loss = total_loss(
                    batch_x,
                    batch_dy_val,
                    forcing_tree,
                    inter_dynam_tree,
                    nodes,
                    edges,
                    edge_weights,
                    score_nodes=score_nodes_tensor,
                )
                if not torch.isfinite(batch_loss):
                    continue
                bfgs_loss += batch_loss.item()
                valid_batches += 1
            bfgs_loss = bfgs_loss / valid_batches if valid_batches > 0 else float('inf')
        if log_every > 0:
            print(f"BFGS loss: {bfgs_loss:.8e}")

    forcing_tree.eval()
    inter_dynam_tree.eval()
    score_loader = eval_loader if eval_loader is not None else dataloader
    if config.loss_formulation == "weak":
        eval_window_data = _prepare_variational_data(score_loader, config, device)
        eval_batch_size = score_loader.batch_size or len(eval_window_data["starts"])
        final_loss = 0.0
        total_windows = 0
        with torch.no_grad():
            for window_ids in _window_batches(
                len(eval_window_data["starts"]), eval_batch_size, shuffle=False
            ):
                batch_loss = _variational_batch_loss(
                    eval_window_data,
                    window_ids,
                    forcing_tree,
                    inter_dynam_tree,
                    nodes,
                    edges,
                    edge_weights,
                    dt=config.weak_dt,
                    target_dim=config.target_dim,
                    score_nodes=score_nodes_tensor,
                )
                final_loss += batch_loss.item() * len(window_ids)
                total_windows += len(window_ids)
        final_loss = final_loss / total_windows if total_windows else float('inf')
    else:
        final_pred_losses = []
        with torch.no_grad():
            for batch_x, batch_dy_val in score_loader:
                batch_x = batch_x.to(device)
                batch_dy_val = batch_dy_val[:, :, config.target_dim:config.target_dim+1].to(device)
                final_pred_losses.append(
                    total_loss(batch_x, batch_dy_val, forcing_tree, inter_dynam_tree, nodes, edges, edge_weights).item()
                )
        final_loss = sum(final_pred_losses) / len(final_pred_losses) if final_pred_losses else float('inf')

    if log_every > 0:
        print(
            f"loss={final_loss:.8e}"
            f"FEX sequence: {_expression_summary(forcing_tree)} FEX operator sequence: {forcing_tree.sample_indices}\n"
            f"Inter FEX sequence: {_expression_summary(inter_dynam_tree)} Inter FEX operator sequence: {inter_dynam_tree.sample_indices}\n"
        )

    return float(final_loss)


def train_fex(forcing_tree, dataloader, config: FEXConfig, device="cuda" if torch.cuda.is_available() else "cpu", verbose=False, every_n_epochs=0):
    if config.loss_formulation not in {"strong", "weak"}:
        raise ValueError("loss_formulation must be 'strong' or 'weak'")

    forcing_tree.train()
    forcing_tree = forcing_tree.to(device)
    optim = torch.optim.Adam(forcing_tree.parameters(), lr=config.lr)

    window_data = None
    if config.loss_formulation == "weak":
        window_data = _prepare_variational_data(dataloader, config, device)

    best_epoch_loss = float('inf')
    best_forcing_state = None
    for epoch in range(config.num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        if config.loss_formulation == "weak":
            batch_size = dataloader.batch_size or len(window_data["starts"])
            window_batches = _window_batches(
                len(window_data["starts"]), batch_size, shuffle=True
            )
            for window_ids in window_batches:
                optim.zero_grad()
                loss = _variational_batch_loss(
                    window_data,
                    window_ids,
                    forcing_tree,
                    dt=config.weak_dt,
                    target_dim=config.target_dim,
                )
                if not loss.requires_grad or not torch.isfinite(loss):
                    return float('inf')
                loss.backward()
                optim.step()
                epoch_loss += loss.item()
                num_batches += 1
        else:
            for batch_x, batch_dy_val in dataloader:
                batch_x = batch_x.to(device)
                batch_dy_val = batch_dy_val[:, :, config.target_dim:config.target_dim+1].to(device)

                optim.zero_grad()
                loss = total_loss(batch_x, batch_dy_val, forcing_tree)
                if not loss.requires_grad:
                    return float('inf')
                if not torch.isfinite(loss):
                    return float('inf')
                loss.backward()
                optim.step()

                epoch_loss += loss.item()
                num_batches += 1
        
        if num_batches == 0:
            continue
        mean_epoch_loss = epoch_loss / num_batches
        if mean_epoch_loss < best_epoch_loss:
            best_epoch_loss = mean_epoch_loss
            best_forcing_state = _clone_fex_state(forcing_tree)
            
        if every_n_epochs and (epoch+1) % every_n_epochs == 0:
            print(f"Epoch {epoch+1}, Loss: {epoch_loss/max(1, num_batches):.4f}")

    if config.bfgs_epochs > 0 and config.loss_formulation == "weak":
        if best_forcing_state is not None:
            forcing_tree.load_state_dict(best_forcing_state, strict=False)
        batch_size = dataloader.batch_size or len(window_data["starts"])
        best_epoch_loss = _variational_lbfgs(
            window_data, batch_size, config, forcing_tree,
        )
        best_forcing_state = _clone_fex_state(forcing_tree)
    elif config.bfgs_epochs > 0:
        all_parameters = list(forcing_tree.parameters())
        bfgs_optim = torch.optim.LBFGS(
            all_parameters,
            lr=config.bfgs_lr,
            max_iter=config.bfgs_epochs,
            line_search_fn="strong_wolfe"
        )

        bfgs_batches = []
        for batch_x, batch_dy_val in dataloader:
            batch_dy_val = batch_dy_val[:, :, config.target_dim:config.target_dim+1]

            if device == 'cuda':
                batch_x = batch_x.to(device, non_blocking=True)
                batch_dy_val = batch_dy_val.to(device, non_blocking=True)
            else:
                batch_x = batch_x.to(device)
                batch_dy_val = batch_dy_val.to(device)

            bfgs_batches.append((batch_x, batch_dy_val))

        def closure():
            bfgs_optim.zero_grad()

            accumulated_loss = 0.0
            total_pred_error = 0.0
            valid_batches = 0
            for batch_x, batch_dy_val in bfgs_batches:
                pred_error = total_loss(batch_x, batch_dy_val, forcing_tree)
                if not torch.isfinite(pred_error):
                    continue
                accumulated_loss = accumulated_loss + pred_error
                valid_batches += 1

            if valid_batches == 0:
                return torch.tensor(float('inf'), device=device)
            mean_loss = accumulated_loss / max(1, valid_batches)
            mean_loss.backward()
            
            return mean_loss

        bfgs_optim.step(closure)

        with torch.no_grad():
            final_pred_losses = [
                total_loss(
                    batch_x,
                    batch_dy_val,
                    forcing_tree,
                ).item()
                for batch_x, batch_dy_val in bfgs_batches
            ]
        bfgs_loss_val = sum(final_pred_losses) / len(final_pred_losses) 
        if best_epoch_loss > bfgs_loss_val:
            best_epoch_loss = bfgs_loss_val
            best_forcing_state = _clone_fex_state(forcing_tree)

    if best_forcing_state is not None:
        forcing_tree.load_state_dict(best_forcing_state, strict=False)

    if every_n_epochs > 0:
        print(f"Final FEX: {_expression_summary(forcing_tree)}")
        print(f"Final Loss: {best_epoch_loss}")
        print(f"fex operator sequence: {forcing_tree.sample_indices}")
    return best_epoch_loss
        
