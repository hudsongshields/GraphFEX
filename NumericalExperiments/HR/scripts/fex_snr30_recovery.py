"""Real CoupledFEX recovery of the noisy Hindmarsh-Rose x equation.

The script keeps the noisy-observation problem separate from the symbolic
search: it first reports derivative-estimation error against the known clean
trajectory, then optionally runs the same joint self/interaction controller
used by the HR experiment.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import savgol_filter


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from FEX.utils.fex import CoupledFEX
from NumericalExperiments.HR.generate_data import (
    add_gaussian_noise_db,
    hindmarsh_rose_rhs,
    make_static_sf_adjacency,
    rk4_step,
)


SELF_VARIABLES = ["x_i", "y_i", "z_i"]
INTERACTION_VARIABLES = ["x_i", "y_i", "z_i", "x_j", "y_j", "z_j"]


def parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def relative_l2(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(
        (torch.linalg.vector_norm(prediction - target) / torch.linalg.vector_norm(target))
        .detach()
        .cpu()
    )


def correlation(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction.reshape(-1).double()
    target = target.reshape(-1).double()
    prediction = prediction - prediction.mean()
    target = target - target.mean()
    denominator = torch.linalg.vector_norm(prediction) * torch.linalg.vector_norm(target)
    return float(torch.dot(prediction, target) / denominator.clamp_min(1e-15))


def generate_clean_trajectory(
    *, num_samples: int, adjacency: torch.Tensor, dt: float
) -> torch.Tensor:
    states = torch.empty(num_samples, adjacency.size(0), 3, dtype=adjacency.dtype)
    states[0, :, 0].uniform_(-2.0, 2.0)
    states[0, :, 1].uniform_(-8.0, 4.0)
    states[0, :, 2].uniform_(0.0, 5.0)
    with torch.no_grad():
        for step in range(1, num_samples):
            states[step] = rk4_step(states[step - 1], adjacency, dt)
    return states


def estimate_savgol(
    observed: torch.Tensor,
    *,
    dt: float,
    window: int,
    polyorder: int,
) -> tuple[torch.Tensor, torch.Tensor, slice]:
    if window % 2 != 1:
        raise ValueError("Savitzky-Golay window must be odd")
    if window <= polyorder:
        raise ValueError("Savitzky-Golay window must exceed the polynomial order")
    values = observed.detach().cpu().numpy()
    smooth = savgol_filter(values, window, polyorder, deriv=0, axis=0, mode="interp")
    derivative = savgol_filter(
        values,
        window,
        polyorder,
        deriv=1,
        delta=dt,
        axis=0,
        mode="interp",
    )
    margin = window // 2
    interior = slice(margin, -margin)
    return (
        torch.as_tensor(smooth[interior], dtype=observed.dtype),
        torch.as_tensor(derivative[interior], dtype=observed.dtype),
        interior,
    )


def derivative_diagnostics(
    observed: torch.Tensor,
    clean: torch.Tensor,
    adjacency: torch.Tensor,
    *,
    dt: float,
    windows: list[int],
    polyorder: int,
) -> list[dict[str, float]]:
    rows = []
    print("\nDerivative diagnostics against the clean HR right-hand side")
    print("window  state_rel_l2  dx_rel_l2  dx_corr")
    for window in windows:
        smooth, derivative, interior = estimate_savgol(
            observed, dt=dt, window=window, polyorder=polyorder
        )
        clean_interior = clean[interior]
        truth = torch.stack(
            [hindmarsh_rose_rhs(state, adjacency) for state in clean_interior]
        )
        row = {
            "window": float(window),
            "state_relative_l2": relative_l2(smooth, clean_interior),
            "dx_relative_l2": relative_l2(derivative[..., 0], truth[..., 0]),
            "dx_correlation": correlation(derivative[..., 0], truth[..., 0]),
        }
        rows.append(row)
        print(
            f"{window:6d}  {row['state_relative_l2']:12.6f}  "
            f"{row['dx_relative_l2']:9.6f}  {row['dx_correlation']:7.4f}"
        )
    return rows


def write_diagnostics(rows: list[dict[str, float]], path: Path) -> None:
    lines = ["window,state_relative_l2,dx_relative_l2,dx_correlation"]
    lines.extend(
        f"{int(row['window'])},{row['state_relative_l2']:.8e},"
        f"{row['dx_relative_l2']:.8e},{row['dx_correlation']:.8f}"
        for row in rows
    )
    path.write_text("\n".join(lines) + "\n")


def run_controller(
    args: argparse.Namespace,
    observed: torch.Tensor,
    clean: torch.Tensor,
    adjacency: torch.Tensor,
) -> None:
    states, derivatives, interior = estimate_savgol(
        observed,
        dt=args.dt,
        window=args.window,
        polyorder=args.polyorder,
    )
    clean_states = clean[interior]
    if args.max_training_samples and states.size(0) > args.max_training_samples:
        indices = torch.linspace(
            0, states.size(0) - 1, args.max_training_samples
        ).round().long()
        states = states[indices]
        derivatives = derivatives[indices]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoupledFEX(
        "depth_3_leaves_4_config",
        "depth_2_tree_config",
        target_dim=0,
        controller_epochs=args.controller_epochs,
        cands_per_cycle=args.candidates_per_epoch,
        controller_lr=args.controller_lr,
        num_fex_epochs=args.fex_epochs,
        bfgs_epochs=args.bfgs_epochs,
        finetune_epochs=args.finetune_epochs,
        finetune_lr=args.finetune_lr,
        poolsize=args.poolsize,
        expression_threshold=args.expression_threshold,
        device=device,
    )
    if args.known_structure:
        # Gate the statistical problem independently of controller search.
        # depth_3_leaves_4: add(add(cube(.), square(.)), add(id(.), id(.)))
        # depth_2: identity(.) * sigmoid(.)
        model.init(
            torch.tensor([0, 0, 0, 2, 1, 0, 0]),
            torch.tensor([1, 0, 5]),
            leaf_dim=states.size(-1),
        )
        model.finetune(
            states,
            derivatives,
            adjacency,
            finetune_bs=args.batch_size,
        )
    else:
        model.fit(
            states,
            derivatives,
            adjacency,
            batch_size=args.batch_size,
            finetune_bs=args.batch_size,
            num_workers=args.workers,
        )

    self_expression = model.best_model.forcing_tree.symbolic_expression(SELF_VARIABLES)
    interaction_expression = model.best_model.inter_tree.symbolic_expression(
        INTERACTION_VARIABLES
    )

    evaluation_indices = torch.linspace(
        0, clean_states.size(0) - 1, min(args.evaluation_samples, clean_states.size(0))
    ).round().long()
    evaluation_states = clean_states[evaluation_indices]
    clean_target = torch.stack(
        [hindmarsh_rose_rhs(state, adjacency)[:, 0:1] for state in evaluation_states]
    )
    prediction = torch.stack(
        [model.predict(state, adjacency).cpu() for state in evaluation_states]
    )
    clean_dx_relative_l2 = relative_l2(prediction, clean_target)
    clean_dx_correlation = correlation(prediction, clean_target)

    report = (
        f"snr_db: {args.snr:.2f}\n"
        f"nodes: {args.nodes}\n"
        f"edges: {args.edges}\n"
        f"samples: {args.samples}\n"
        f"dt: {args.dt:.8f}\n"
        f"savgol_window: {args.window}\n"
        f"savgol_polyorder: {args.polyorder}\n"
        f"search_mode: {'known_structure_gate' if args.known_structure else 'controller'}\n"
        f"controller_epochs: {args.controller_epochs}\n"
        f"candidates_per_epoch: {args.candidates_per_epoch}\n"
        "true_self: y_i - x_i**3 + 3*x_i**2 - z_i + 3.24\n"
        "true_interaction: 0.15*(2-x_i)*sigmoid(x_j)\n"
        f"recovered_self: {self_expression}\n"
        f"recovered_interaction: {interaction_expression}\n"
        f"clean_dx_relative_l2: {clean_dx_relative_l2:.8e}\n"
        f"clean_dx_correlation: {clean_dx_correlation:.8f}\n"
    )
    report_path = args.output_dir / "fex_snr30_recovery.txt"
    report_path.write_text(report)

    truth = clean_target.reshape(-1).numpy()
    estimate = prediction.reshape(-1).numpy()
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.9))
    axes[0].scatter(truth, estimate, s=5, alpha=0.25)
    limits = [min(truth.min(), estimate.min()), max(truth.max(), estimate.max())]
    axes[0].plot(limits, limits, "--", color="black", linewidth=1)
    axes[0].set_xlabel("Clean HR derivative")
    axes[0].set_ylabel("FEX derivative")
    axes[0].set_title("Clean-target agreement")

    node = min(args.plot_node, args.nodes - 1)
    axes[1].plot(clean_target[:, node, 0], label="Clean HR")
    axes[1].plot(prediction[:, node, 0], "--", label="FEX")
    axes[1].set_xlabel("Evaluation sample")
    axes[1].set_ylabel(r"$\dot{x}_i$")
    axes[1].set_title(f"Node {node}")
    axes[1].legend(frameon=False)
    figure.tight_layout()
    figure_path = args.output_dir / "fex_snr30_recovery.png"
    figure.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print("\nRecovered real CoupledFEX model")
    print(f"self:        {self_expression}")
    print(f"interaction: {interaction_expression}")
    print(f"clean dx relative L2: {clean_dx_relative_l2:.6e}")
    print(f"clean dx correlation: {clean_dx_correlation:.6f}")
    print(f"report: {report_path}")
    print(f"figure: {figure_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snr", type=float, default=30.0)
    parser.add_argument("--nodes", type=int, default=100)
    parser.add_argument("--edges", type=int, default=500)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=71)
    parser.add_argument("--diagnostic-windows", type=parse_int_list, default=parse_int_list("11,21,31,51,71,101"))
    parser.add_argument("--polyorder", type=int, default=3)
    parser.add_argument("--diagnose-only", action="store_true")
    parser.add_argument(
        "--known-structure",
        action="store_true",
        help="Fit coefficients for the true operator sequence without controller search.",
    )
    parser.add_argument("--max-training-samples", type=int, default=2000)
    parser.add_argument("--evaluation-samples", type=int, default=256)
    parser.add_argument("--plot-node", type=int, default=10)
    parser.add_argument("--controller-epochs", type=int, default=300)
    parser.add_argument("--candidates-per-epoch", type=int, default=10)
    parser.add_argument("--controller-lr", type=float, default=0.005)
    parser.add_argument("--fex-epochs", type=int, default=120)
    parser.add_argument("--bfgs-epochs", type=int, default=30)
    parser.add_argument("--finetune-epochs", type=int, default=20000)
    parser.add_argument("--finetune-lr", type=float, default=0.0008)
    parser.add_argument("--poolsize", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--expression-threshold", type=float, default=0.001)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "NumericalExperiments/HR/results_snr30_fex",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.workers))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adjacency = make_static_sf_adjacency(args.nodes, args.edges, gamma_in=3.5, gamma_out=3.5)
    clean = generate_clean_trajectory(
        num_samples=args.samples,
        adjacency=adjacency,
        dt=args.dt,
    )
    observed = add_gaussian_noise_db(clean, args.snr)
    rows = derivative_diagnostics(
        observed,
        clean,
        adjacency,
        dt=args.dt,
        windows=args.diagnostic_windows,
        polyorder=args.polyorder,
    )
    diagnostics_path = args.output_dir / "derivative_diagnostics.csv"
    write_diagnostics(rows, diagnostics_path)
    print(f"diagnostics: {diagnostics_path}")

    if not args.diagnose_only:
        run_controller(args, observed, clean, adjacency)


if __name__ == "__main__":
    main()
