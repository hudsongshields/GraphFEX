# Fractional PDE as a weighted network

This example adapts the one-dimensional fractional-diffusion setting used by
Pang, Lu, and Karniadakis to GraphFEX. Their fPINN method combines automatic
differentiation for integer derivatives with a numerical discretization of the
fractional operator. Here the numerical fractional operator is exposed as a
dense weighted graph so GraphFEX can treat it like a coupled dynamical system.

The continuum model on a periodic domain is

\[
\partial_t u(x,t)=-\kappa(-\Delta)^{\alpha/2}u(x,t),
\qquad 0<\alpha<2.
\]

Using the singular-integral representation and a uniform quadrature gives

\[
\dot u_i=\kappa\sum_{j\ne i}w_{ij}^{(\alpha)}(u_j-u_i),
\qquad
w_{ij}^{(\alpha)}=
\frac{C_{1,\alpha}h}{d(x_i,x_j)^{1+\alpha}}.
\]

This has exactly the GraphFEX form

\[
\dot u_i=F(u_i)+\sum_j A_{ij}G(u_i,u_j)
\]

with `F = 0`, `A_ij = w_ij`, and `G(u_i,u_j) = kappa * (u_j-u_i)`.
It is structurally the same as the HR experiment after discretization, but the
fractional graph is dense, weighted, and tied to spatial geometry. If alpha is
already used to build the weights, a FEX structure search recovers the pair
law but does not independently discover alpha. The included profile test scans
alpha, fits kappa analytically for each candidate, and then optionally runs the
full FEX controller.

The default geometry is a bounded interval, matching the setting of the
DeepXDE examples. Its boundary-dependent weighted degrees help distinguish a
self term from the `u_i` contribution inside the interaction. Use
`--geometry periodic` for a periodic domain. On a uniform periodic grid those
two contributions are not separately identifiable without an additional
conservation constraint because every node has the same weighted degree.

Several initial Fourier modes are used. With only one mode, alpha and kappa are
not separately identifiable because only their product through one eigenvalue
is observed.

Run the fast deterministic example:

```bash
python NumericalExperiments/FractionalPDE/scripts/fractional_pde_example.py
```

Use smoothed local-polynomial derivatives from noisy observations:

```bash
python NumericalExperiments/FractionalPDE/scripts/fractional_pde_example.py --snr 45
```

The noisy path uses a cubic local-polynomial derivative with a 71-sample
window by default. Change it with `--smoothing-window`; the window should be
chosen from the observation sampling scale, not fitted to the recovered alpha.

Run the GraphFEX structure search after the alpha profile:

```bash
python NumericalExperiments/FractionalPDE/scripts/fractional_pde_example.py --run-fex
```

This uses the same `CoupledFEX` route as HR: a `depth_1_tree_config` self tree
and a `depth_2_tree_config` interaction tree are sampled jointly by the
controller, candidate coefficients are optimized, retained candidates are
fine-tuned, and the final derivative error is evaluated over the full data.
The default controller library uses identity leaves and searches the binary
operators `add`, `mul`, and `sub`, matching the linear fractional-diffusion
model class. Pass `--full-library` to search all nonlinear unary operators.

The interval-geometry positive control was also run with the same real
`CoupledFEX` controller route used by the HR experiment:

```bash
python NumericalExperiments/FractionalPDE/scripts/fractional_pde_example.py \
  --nodes 16 --samples 101 --run-fex \
  --controller-epochs 15 --candidates-per-epoch 10 \
  --fex-epochs 40 --bfgs-epochs 40 --finetune-epochs 1000 \
  --poolsize 5 --workers 4
```

For the target

\[
F(u_i)=0,\qquad G(u_i,u_j)=0.05(u_j-u_i),
\]

the controller recovered

\[
\widehat F(u_i)=0,\qquad
\widehat G(u_i,u_j)=-0.05u_i+0.05u_j,
\]

with full-data relative derivative error (5.19\times10^{-6}) and sMAPE
(0.00203\%\). This is a joint discrete structure search over the self and
interaction trees followed by coefficient fine-tuning. It is not the analytic
least-squares alpha profile. Alpha is still profiled separately because it is
part of the weighted adjacency used by the FEX run.

References:

- Pang, Lu, and Karniadakis, "fPINNs: Fractional Physics-Informed Neural
  Networks," SIAM Journal on Scientific Computing 41(4), 2019:
  https://doi.org/10.1137/18M1229845
- DeepXDE fractional diffusion example:
  https://github.com/lululxvi/deepxde/blob/master/examples/pinn_forward/fractional_diffusion_1d.py
- DeepXDE fractional Poisson example:
  https://github.com/lululxvi/deepxde/blob/master/examples/pinn_forward/fractional_Poisson_1d.py
