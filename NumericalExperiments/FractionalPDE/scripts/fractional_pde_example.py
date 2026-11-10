"""Recover a fractional diffusion order and optionally run GraphFEX."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from NumericalExperiments.FractionalPDE.generate_data import (
    evolve_fractional_diffusion,
    fractional_adjacency,
    graph_laplacian,
    make_timeseries,
)


def fit_fractional_order(
    states: torch.Tensor,
    derivatives: torch.Tensor,
    candidate_alphas: np.ndarray,
    *,
    periodic: bool,
    length: float,
) -> list[tuple[float, float, float]]:
    """Profile out diffusivity and return (alpha, kappa_hat, relative MSE)."""
    states_2d = states[..., 0].double()
    target = derivatives[..., 0].double()
    target_power = torch.mean(target.square()).clamp_min(torch.finfo(target.dtype).eps)
    rows = []
    for alpha in candidate_alphas:
        adjacency = fractional_adjacency(
            states.size(1),
            float(alpha),
            length,
            periodic=periodic,
        )
        feature = states_2d @ graph_laplacian(adjacency).T
        diffusivity = torch.sum(feature * target) / torch.sum(feature.square())
        diffusivity = diffusivity.clamp_min(0.0)
        residual = target - diffusivity * feature
        relative_mse = torch.mean(residual.square()) / target_power
        rows.append((float(alpha), float(diffusivity), float(relative_mse)))
    return rows


def save_results(
    data,
    rows: list[tuple[float, float, float]],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "alpha_profile.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["alpha", "diffusivity", "relative_mse"])
        writer.writerows(rows)

    best_alpha, best_diffusivity, _ = min(rows, key=lambda row: row[2])
    recovered_adjacency = fractional_adjacency(
        data.states.size(1),
        best_alpha,
        data.length,
        periodic=data.periodic,
    )
    recovered = evolve_fractional_diffusion(
        data.states[0, :, 0].double(),
        data.times.double() - data.times[0].double(),
        recovered_adjacency,
        best_diffusivity,
    )

    grid = data.grid.cpu().numpy()
    times = data.times.cpu().numpy()
    states = data.states[..., 0].cpu().numpy()
    alphas = np.asarray([row[0] for row in rows])
    losses = np.asarray([row[2] for row in rows])

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    for index in [0, len(times) // 2, len(times) - 1]:
        axes[0].plot(grid, states[index], label=rf"$t={times[index]:.2f}$")
    axes[0].set_xlabel(r"Position $x$")
    axes[0].set_ylabel(r"Field $u(x,t)$")
    axes[0].set_title("Fractional diffusion")
    axes[0].legend(frameon=False)

    axes[1].semilogy(alphas, losses, marker="o", markersize=3)
    axes[1].axvline(
        best_alpha,
        color="tab:red",
        linestyle="--",
        label=rf"$\hat\alpha={best_alpha:.3f}$",
    )
    axes[1].set_xlabel(r"Candidate order $\alpha$")
    axes[1].set_ylabel("Relative derivative MSE")
    axes[1].set_title("Profile recovery")
    axes[1].legend(frameon=False)

    node = data.states.size(1) // 7
    axes[2].plot(times, states[:, node], label="Observed")
    axes[2].plot(times, recovered[:, node].cpu().numpy(), "--", label="Recovered")
    axes[2].set_xlabel(r"Time $t$")
    axes[2].set_ylabel(rf"$u_{{{node}}}(t)$")
    axes[2].set_title("Recovered evolution")
    axes[2].legend(frameon=False)

    fig.tight_layout()
    figure_path = output_dir / "fractional_pde_recovery.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return csv_path, figure_path


def run_fex(data, args) -> None:
    if not args.full_library:
        from FEX.helpers import operations

        operations.UNARY_OPS[:] = [operations.identity]
        operations.BINARY_OPS[:] = [operations.add, operations.mul, operations.sub]

    from FEX.utils.fex import CoupledFEX

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        "FEX operator library:",
        "full" if args.full_library else "linear fractional-diffusion library",
    )
    model = CoupledFEX(
        "depth_1_tree_config",
        "depth_2_tree_config",
        target_dim=0,
        controller_epochs=args.controller_epochs,
        cands_per_cycle=args.candidates_per_epoch,
        num_fex_epochs=args.fex_epochs,
        bfgs_epochs=args.bfgs_epochs,
        finetune_epochs=args.finetune_epochs,
        poolsize=args.poolsize,
        device=device,
        expression_threshold=1e-3,
    )
    model.fit(
        data.states,
        data.derivatives,
        data.adjacency,
        num_workers=args.workers,
    )
    print("GraphFEX recovered structure:")
    print(model)

    predictions = torch.stack(
        [
            model.predict(state, data.adjacency).detach().cpu()
            for state in data.states
        ],
        dim=0,
    )
    target = data.derivatives.cpu()
    error = predictions - target
    relative_l2 = torch.linalg.vector_norm(error) / torch.linalg.vector_norm(target)
    denominator = predictions.abs() + target.abs()
    smape = 100.0 * torch.mean(
        2.0 * error.abs() / denominator.clamp_min(torch.finfo(target.dtype).eps)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "fex_recovery.txt"
    report = (
        f"geometry: {args.geometry}\n"
        f"alpha: {args.alpha:.8f}\n"
        f"diffusivity: {args.diffusivity:.8f}\n"
        "true_self_tree: 0\n"
        f"true_interaction_tree: {args.diffusivity:.8f}*(x2-x1)\n"
        f"controller_epochs: {args.controller_epochs}\n"
        f"candidates_per_epoch: {args.candidates_per_epoch}\n"
        f"fex_epochs: {args.fex_epochs}\n"
        f"bfgs_epochs: {args.bfgs_epochs}\n"
        f"finetune_epochs: {args.finetune_epochs}\n"
        f"self_tree: {model.best_model.forcing_tree}\n"
        f"interaction_tree: {model.best_model.inter_tree}\n"
        f"relative_l2: {float(relative_l2):.8e}\n"
        f"smape_percent: {float(smape):.8f}\n"
    )
    report_path.write_text(report)

    truth = target[..., 0].numpy().reshape(-1)
    estimate = predictions[..., 0].numpy().reshape(-1)
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    axes[0].scatter(truth, estimate, s=7, alpha=0.35)
    limits = [min(truth.min(), estimate.min()), max(truth.max(), estimate.max())]
    axes[0].plot(limits, limits, "--", color="black", linewidth=1)
    axes[0].set_xlabel("True derivative")
    axes[0].set_ylabel("FEX derivative")
    axes[0].set_title("Derivative agreement")

    middle = len(data.times) // 2
    axes[1].plot(data.grid.numpy(), target[middle, :, 0].numpy(), label="True")
    axes[1].plot(
        data.grid.numpy(),
        predictions[middle, :, 0].numpy(),
        "--",
        label="FEX",
    )
    axes[1].set_xlabel(r"Position $x$")
    axes[1].set_ylabel(r"$\partial_t u$")
    axes[1].set_title(rf"Derivative at $t={float(data.times[middle]):.2f}$")
    axes[1].legend(frameon=False)
    figure.tight_layout()
    figure_path = args.output_dir / "fex_derivative_recovery.png"
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(f"FEX relative L2: {float(relative_l2):.6e}")
    print(f"FEX sMAPE:      {float(smape):.6f}%")
    print(f"FEX report:     {report_path}")
    print(f"FEX figure:     {figure_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=64)
    parser.add_argument("--samples", type=int, default=201)
    parser.add_argument("--alpha", type=float, default=1.8)
    parser.add_argument("--diffusivity", type=float, default=0.05)
    parser.add_argument("--final-time", type=float, default=1.0)
    parser.add_argument("--geometry", choices=["interval", "periodic"], default="interval")
    parser.add_argument("--snr", type=float, default=None)
    parser.add_argument("--smoothing-window", type=int, default=71)
    parser.add_argument("--alpha-min", type=float, default=1.1)
    parser.add_argument("--alpha-max", type=float, default=1.95)
    parser.add_argument("--alpha-steps", type=int, default=86)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "NumericalExperiments/FractionalPDE/results",
    )
    parser.add_argument("--run-fex", action="store_true")
    parser.add_argument("--controller-epochs", type=int, default=30)
    parser.add_argument("--candidates-per-epoch", type=int, default=10)
    parser.add_argument("--fex-epochs", type=int, default=30)
    parser.add_argument("--bfgs-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=300)
    parser.add_argument("--poolsize", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--full-library", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = make_timeseries(
        num_samples=args.samples,
        num_nodes=args.nodes,
        alpha=args.alpha,
        diffusivity=args.diffusivity,
        final_time=args.final_time,
        snr_db=args.snr,
        smoothing_window=args.smoothing_window,
        periodic=args.geometry == "periodic",
    )
    candidate_alphas = np.linspace(args.alpha_min, args.alpha_max, args.alpha_steps)
    rows = fit_fractional_order(
        data.states,
        data.derivatives,
        candidate_alphas,
        periodic=data.periodic,
        length=data.length,
    )
    best_alpha, best_diffusivity, best_loss = min(rows, key=lambda row: row[2])
    csv_path, figure_path = save_results(data, rows, args.output_dir)

    print(f"True alpha:            {args.alpha:.6f}")
    print(f"Recovered alpha:       {best_alpha:.6f}")
    print(f"True diffusivity:      {args.diffusivity:.6f}")
    print(f"Recovered diffusivity: {best_diffusivity:.6f}")
    print(f"Relative MSE:          {best_loss:.6e}")
    print(f"Profile:               {csv_path}")
    print(f"Figure:                {figure_path}")

    if args.run_fex:
        run_fex(data, args)


if __name__ == "__main__":
    main()
