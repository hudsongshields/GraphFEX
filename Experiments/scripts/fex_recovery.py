import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from FEX.utils import fex
from FEX.helpers.plots import plot_dynamics
from FEX.helpers import operations as ops


def hr_data(args):
    from Experiments.data.HR.generate_data import make_static_sf_adjacency, make_timeseries

    adj_matrix = make_static_sf_adjacency(100, 500, gamma_in=3.5, gamma_out=3.5)
    timeseries, t_derivs = make_timeseries(num_samples=args.timesteps, adjacency=adj_matrix, snr=args.snr, smoothing=args.smoothing)
    return adj_matrix, timeseries, t_derivs


def hr_fex_specs(device, args):
    ops.UNARY_OPS[:] = [
        ops.identity,
        ops.square,
        ops.cube,
        ops.fourth_power,
        ops.safe_exp,
        ops.sigmoid,
    ]
    return {
        0: ("coupled", dict(
            self_fex_struct="depth_3_leaves_4_config", inter_fex_struct="depth_2_tree_config", target_dim=0,
            controller_epochs=100, controller_lr=0.002, finetune_epochs=10000, finetune_lr=1e-3,
            num_fex_epochs=80, self_lr=0.2, inter_lr=0.2, bfgs_epochs=0, bfgs_lr=1.0, poolsize=8,
            device=device, expression_threshold=0.1,
        ), dict(num_workers=args.num_workers, finetune_bs=64)),
        1: ("single", dict(
            self_fex_struct="depth_2_tree_config", target_dim=1, num_finetune_epochs=5000,
            controller_epochs=200, num_fex_epochs=60, device=device, expression_threshold=0.01,
        ), dict(num_workers=args.num_workers)),
        2: ("single", dict(
            self_fex_struct="depth_2_tree_config", target_dim=2, controller_lr=0.01, controller_epochs=250,
            num_finetune_epochs=10000, finetune_lr=0.002, self_lr=0.04, num_fex_epochs=80, device=device,
            expression_threshold=0.001,
        ), dict(num_workers=args.num_workers)),
    }


def lorenz_data(args):
    from Experiments.data.Lorenz.generate_data import make_adjacency, make_data

    adj_matrix = make_adjacency(100, 3)
    timeseries, t_derivs = make_data(num_samples=args.timesteps, adjacency=adj_matrix, snr=args.snr, coupling=0.8, smoothing=args.smoothing)
    return adj_matrix, timeseries, t_derivs


def lorenz_fex_specs(device, args):
    return {
        0: ("coupled", dict(
            self_fex_struct="depth_2_tree_config", inter_fex_struct="depth_2_tree_config", target_dim=0,
            controller_epochs=200, controller_lr=0.005, finetune_epochs=20000, finetune_lr=1e-4,
            num_fex_epochs=120, self_lr=0.02, inter_lr=0.02, bfgs_epochs=20, bfgs_lr=1.0, poolsize=8,
            device=device, expression_threshold=0.1,
        ), dict(num_workers=5, finetune_bs=512)),
        1: ("single", dict(
            self_fex_struct="depth_3_leaves_4_config", target_dim=1, num_finetune_epochs=10000,
            controller_epochs=200, num_fex_epochs=80, finetune_lr=0.002, device=device,
        ), dict(num_workers=5)),
        2: ("single", dict(
            self_fex_struct="depth_3_leaves_4_config", target_dim=2, num_finetune_epochs=10000,
            num_fex_epochs=100, finetune_lr=4e-4, device=device,
        ), dict(num_workers=5)),
    }


def kuramoto_data(args):
    from Experiments.data.Kuramoto.generate_data import make_arni_adjacency, make_data

    adj_matrix = make_arni_adjacency(100, 5)
    timeseries, t_derivs = make_data(num_samples=args.timesteps, adjacency=adj_matrix, snr=args.snr, coupling=1.0, smoothing=args.smoothing)
    return adj_matrix, timeseries, t_derivs


def kuramoto_fex_specs(device, args):
    return {
        0: ("coupled", dict(
            self_fex_struct="depth_2_tree_config", inter_fex_struct="depth_2_tree_config", target_dim=0,
            controller_epochs=100, inter_lr=0.02, self_lr=0.02, num_fex_epochs=80, finetune_epochs=5000,
            finetune_lr=1e-4, poolsize=8, device=device, expression_threshold=0.01,
        ), dict(num_workers=args.num_workers)),
    }


def traffic_sensors_data(args):
    from Experiments.data.TrafficSensors.generate_data import make_data

    adjacency, timeseries, derivatives = make_data(
        timesteps=args.timesteps, smoothing=args.smoothing
    )
    speed_scale = 65.0
    return adjacency, timeseries / speed_scale, derivatives / speed_scale


def traffic_sensors_fex_specs(device, args):
    return {
        0: ("coupled", dict(
            self_fex_struct="depth_2_tree_config", inter_fex_struct="depth_2_tree_config",
            target_dim=0, controller_epochs=300, controller_lr=0.005,num_fex_epochs=80, finetune_epochs=10000,
            finetune_lr=2e-4, self_lr=0.1, inter_lr=0.1, bfgs_epochs=0, bfgs_lr=0.5,
            poolsize=8, device=device, expression_threshold=0.05,
        ), dict(num_workers=args.num_workers, finetune_bs=64)),
    }


def obs_rossler_data(args):
    from Experiments.data.obsRossler.generate_data import DEFAULT_DT, make_data

    return make_data(
        network=args.network,
        coupling=args.coupling,
        repetition=args.repetition,
        dt=args.weak_dt if args.loss_formulation == "weak" and args.weak_dt is not None else DEFAULT_DT,
        timesteps=args.timesteps,
        smoothing=False,
        phase=True,
    )


def obs_rossler_fex_specs(device, args):
    return {
        0: ("coupled", dict(
            self_fex_struct="depth_2_tree_config", inter_fex_struct="depth_2_tree_config",
            target_dim=0, controller_epochs=150, controller_lr=0.01, num_fex_epochs=100, finetune_epochs=5000,
            finetune_lr=2e-4, self_lr=0.2, inter_lr=0.2, bfgs_epochs=0, bfgs_lr=0.5,
            poolsize=8, device=device, expression_threshold=0.05,
        ), dict(num_workers=args.num_workers, finetune_bs=64)),
    }


def swarmalator_data(args):
    import sys
    from pathlib import Path
    repo_root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'FEX').is_dir())
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from Experiments.data.Swarmalator.generate_data import make_timeseries
    from Experiments.networks import random_undirected_adjacency

    num_nodes = 50
    num_trajectories = 5
    adj_matrix = random_undirected_adjacency(num_nodes, target_degree=4)
    timeseries, t_derivs = make_timeseries(
        num_samples=args.timesteps,
        adjacency=adj_matrix,
        dt=0.01,
        J=0.4,
        K=-0.8,
        omega=0.0,
        snr=args.snr,
        num_trajectories=num_trajectories,
    )
    return adj_matrix, timeseries, t_derivs


def swarmalator_fex_specs(device, args):
    from FEX.helpers.operations import add, safe_div, sin, square
    from FEX.helpers.tree_configs import TreeConfig
    from FEX.models.nodes import Node

    def phase_tree(_):
        def leaf(i):
            return Node(operation_type='leaf', leaf_idx=i)
        def unary(op, child):
            return Node(operation_type='unary', operation=op, left=child)
        def binary(op, left, right):
            return Node(operation_type='binary', operation=op, left=left, right=right)
        distance_squared = binary(add, unary(square, leaf(1)), unary(square, leaf(2)))
        return binary(safe_div, unary(sin, leaf(0)), distance_squared)

    phase_config = TreeConfig(phase_tree, lambda: [], num_leaves=3)
    return {
        2: ("coupled", dict(
            self_fex_struct="depth_1_tree_config", inter_fex_struct="depth_1_tree_config",
            target_dim=2, controller_epochs=300, controller_lr=0.002, num_fex_epochs=100,
            finetune_epochs=10000, finetune_lr=1e-4, self_lr=2e-3, inter_lr=2e-3, bfgs_epochs=0,
            bfgs_lr=0.5, poolsize=8, device=device, expression_threshold=0.01,
        ), dict(num_workers=args.num_workers, finetune_bs=64)),
    }


DATA_FNS = {
    "hr": hr_data,
    "lorenz": lorenz_data,
    "kuramoto": kuramoto_data,
    "traffic_sensors": traffic_sensors_data,
    "obs_rossler": obs_rossler_data,
    "swarmalator": swarmalator_data,
}
SPEC_FNS = {
    "hr": hr_fex_specs,
    "lorenz": lorenz_fex_specs,
    "kuramoto": kuramoto_fex_specs,
    "traffic_sensors": traffic_sensors_fex_specs,
    "obs_rossler": obs_rossler_fex_specs,
    "swarmalator": swarmalator_fex_specs,
}


def build_and_fit(
    kind,
    model_kwargs,
    fit_kwargs,
    timeseries,
    t_derivs,
    adj_matrix,
    *,
    grouping="random",
    num_groups=1,
    test_size=0.3,
):
    model_kwargs = dict(model_kwargs)
    if kind == "coupled":
        model = fex.CoupledFEX(
            model_kwargs.pop("self_fex_struct"), model_kwargs.pop("inter_fex_struct"),
            model_kwargs.pop("target_dim"), **model_kwargs,
        )
        model.fit(
            timeseries,
            t_derivs,
            adj_matrix,
            grouping=grouping,
            num_groups=num_groups,
            test_size=test_size,
            **fit_kwargs,
        )
    else:
        model = fex.SingleFEX(model_kwargs.pop("self_fex_struct"), model_kwargs.pop("target_dim"), **model_kwargs)
        model.fit(timeseries, t_derivs, **fit_kwargs)
    return model



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=list(DATA_FNS),
        required=True,
    )
    parser.add_argument("--snr", type=float, default=None)
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--network", type=int, default=1, help="Observed Rossler network index")
    parser.add_argument("--coupling", type=int, default=20, help="Observed Rossler coupling index")
    parser.add_argument("--repetition", type=int, default=1, help="Observed Rossler repetition")
    parser.add_argument("--phase", action="store_true", help="Use observed Rossler unwrapped phase")
    parser.add_argument(
        "--smoothing",
        type=bool,
        help="Use smoothed finite differences",
    )
    parser.add_argument("--test_size", type=float, default=0.3)
    parser.add_argument("--target_dim", type=int, default=None, help="Only train a single dimension (default: all)")
    parser.add_argument(
        "--loss-formulation",
        "--loss_formulation",
        choices=["strong", "weak"],
        default="strong",
        help="Derivative-matching loss formulation",
    )
    parser.add_argument(
        "--weak-dt",
        type=float,
        default=None,
        help="Sampling interval required for weak loss (in the time units of the selected experiment)",
    )
    parser.add_argument(
        "--weak-window-width",
        type=int,
        default=5,
        help="Odd number of observations in each weak-form window",
    )
    parser.add_argument(
        "--weak-window-stride",
        type=int,
        default=None,
        help="Optional stride between weak-form window centers, in observations",
    )
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument(
        "--grouping",
        choices=["random", "maximin"],
        default="random",
        help="Grouping strategy for coupled FEX training",
    )
    parser.add_argument(
        "--num_groups",
        "--num-groups",
        type=int,
        default=1,
        help="Number of groups used during coupled FEX training",
    )
    parser.add_argument("--checkpoint", type=bool, default=True)

    args = parser.parse_args()
    checkpoint = None
    if args.checkpoint:
        checkpoint = f'{args.experiment}_snr{args.snr}_dim{args.target_dim}'
        if args.experiment == "obs_rossler":
            checkpoint += f'_net{args.network}_coupling{args.coupling}_rep{args.repetition}_phase{args.phase}'
    if args.experiment == "obs_rossler" and args.weak_dt is None:
        from Experiments.data.obsRossler.generate_data import DEFAULT_DT

        args.weak_dt = DEFAULT_DT
    if args.loss_formulation == "weak":
        if args.weak_window_width < 3 or args.weak_window_width % 2 == 0:
            parser.error("--weak-window-width must be an odd integer of at least 3")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    adj_matrix, timeseries, t_derivs = DATA_FNS[args.experiment](args)
    fex_specs = SPEC_FNS[args.experiment](device, args)

    dims = [args.target_dim] if args.target_dim is not None else sorted(fex_specs)

    models = {}
    for dim in dims:
        kind, model_kwargs, fit_kwargs = fex_specs[dim]
        model_kwargs = dict(model_kwargs)
        fit_kwargs = dict(fit_kwargs)
        model_kwargs.update(
            loss_formulation=args.loss_formulation,
            weak_dt=args.weak_dt if args.weak_dt is not None else 0.01,
            weak_window_width=args.weak_window_width,
            weak_window_stride=args.weak_window_stride,
        )
        if args.loss_formulation == "weak":
            fit_kwargs["times"] = (
                torch.arange(timeseries.size(0), dtype=torch.float64) * args.weak_dt
            )
        models[dim] = build_and_fit(
            kind,
            model_kwargs,
            fit_kwargs,
            timeseries,
            t_derivs,
            adj_matrix,
            grouping=args.grouping,
            num_groups=args.num_groups,
            test_size=args.test_size,
        )
        print_output = f"Dim {dim}: {models[dim]}"
        print(print_output)
        if args.checkpoint:
            with open(checkpoint, mode='a', encoding='utf-8') as f:
                f.write(print_output + '\n')



if __name__ == "__main__":
    main()
