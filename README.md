This repository provides two main ways to run and interact with the numerical experiments:

1. Jupyter notebooks: Each experiment directory under Experiments/data/ contains a fex_recovery.ipynb notebook for interactively running and analyzing FEX recovery.
2. Command-line interface: Experiments/scripts/fex_recovery.py provides a Python script for running experiments from the command line, with the desired experiment selected through command-line arguments. a Python script for running experiments from the command line, with the desired experiment selected through command-line arguments.

The relevant repository structure is shown below:

```mermaid
graph TD
    root[GraphFEX/] --> src[FEX/]
    src --> utils[utils/]
    utils --> fex[fex.py]

    root --> experiments[Experiments/]
    experiments --> data[data/]

    data --> HR[HR/]
    HR --> HRtest[fex_recovery.ipynb]

    data --> Lorenz[Lorenz/]
    Lorenz --> Lorenztest[fex_recovery.ipynb]

    data --> Kuramoto[Kuramoto/]
    Kuramoto --> Kuramototest[fex_recovery.ipynb]

    experiments --> scripts[scripts/]
    scripts --> script[fex_recovery.py]
```


### Hyperparameters

| Hyperparameter | Description |
| :--- | :--- |
| **- Controller Parameters -** | |
| controller lr | Step size for weight updates of controller |
| controller epochs | Number of training cycles for controller optimization |
| cands per cycle | Number of candidates evaluate per controller cycle |
| controller threshold | Fraction of candidates used in gradient computation |
| poolsize | Number of candidates saved for finetune optimization |
| **- Coupled FEX Parameters -** | |
| num fex epochs | Number of Adam epochs per candidate in score computation |
| bfgs epochs | Number of lbfgs epochs per candidate in score computation |
| self lr | Step size for weights of self-dynamics FEX |
| inter lr | Step size for weights of interaction-dynamics FEX |
| bfgs lr | Step size for weights of both FEX during lbfgs optim |
| finetune epochs | Number of training cycles for candidate optimization |
| finetune lr | Step size for weights of both FEX during finetuning optim |
| Batch Size | Samples per fex training step |
| Samples | Number of data samples (timesteps) used in training |

### Weak variational loss

Strong derivative-matching loss remains the default. To use the weak formulation,
set `loss_formulation="weak"` on `SingleFEX`, `CoupledFEX`, or `FEXConfig`.
Weak fitting requires chronological timestamps, supplied as `times=` to `fit`
or `finetune`; pass `trajectory_ids=` when the input contains multiple
trajectories. The weak DataLoader is kept sequential, while complete valid
windows may be sampled in random order during Adam training.

`weak_dt` is the sampling interval, `weak_window_width` is an odd number of
observations per window (at least 3), and `weak_window_stride` is the optional
stride between window centers in observations. With `bfgs_epochs > 0`,
weak training runs L-BFGS after Adam over all valid windows, including during
finetuning. Set `bfgs_epochs=0` to disable it.

For example, run weak-form HR recovery with a 0.01 sampling interval and
nine-observation windows:

```bash
python Experiments/scripts/fex_recovery.py \
  --experiment hr \
  --loss-formulation weak \
  --weak-dt 0.01 \
  --weak-window-width 9
```
| **- Single FEX Parameters -** | |
| num fex epochs | Number of Adam epochs per candidate in score computation |
| bfgs epochs | Number of lbfgs epochs per candidate in score computation |
| self lr | Step size for weights of self-dynamics FEX |
| bfgs lr | Step size for weights of both FEX during lbfgs optim |
| finetune epochs | Number of training cycles for candidate optimization |
| finetune lr | Step size for weights of both FEX during finetuning optim |
| Batch Size | Samples per fex training step |
| Samples | Number of data samples (timesteps) used in training |
