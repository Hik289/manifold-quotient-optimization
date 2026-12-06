<div align="center">

<h1>Gauge-Invariant Low-Rank Optimization:<br><sub>Balanced Quotient Geometry, Convergence, and Generalization</sub></h1>

<p>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square"></a>
<a href="#installation"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white"></a>
<a href="#installation"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
</p>

<p><b>QuotientOpt</b> is a momentum optimizer for low-rank factors whose trajectory<br>depends only on the product <i>X</i>&nbsp;=&nbsp;<i>BA</i>, not on how the product is factored.</p>

<p>
<a href="#overview">Overview</a> &nbsp;·&nbsp;
<a href="#method">Method</a> &nbsp;·&nbsp;
<a href="#theory-at-a-glance">Theory</a> &nbsp;·&nbsp;
<a href="#results">Results</a> &nbsp;·&nbsp;
<a href="#installation">Installation</a> &nbsp;·&nbsp;
<a href="#using-quotientopt">Usage</a> &nbsp;·&nbsp;
<a href="#reproducing-the-paper">Reproduction</a> &nbsp;·&nbsp;
<a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/quotientopt_overview.png" width="100%" alt="One iteration of QuotientOpt: the product path (balance, gradient at the balanced factors, horizontal and vertical split, factor step, rebalance) and the state path (transport, accumulation, and an r-by-r Sylvester solve)">
</p>
<p align="center"><sub><b>One iteration of QuotientOpt.</b> Upper row, the product path: balance the factors, take the gradient at the balanced pair, split the moment into horizontal and vertical parts, step, and rebalance. Lower row, the state path: transport and accumulate the moment, then remove its vertical part with an <i>r</i>&nbsp;×&nbsp;<i>r</i> Sylvester solve.</sub></p>

## Overview

Low-rank models write a weight matrix as a product $X=BA$ of thin factors $B\in\mathbb{R}^{m\times r}$ and $A\in\mathbb{R}^{r\times d}$. This form underlies LoRA and its many variants, memory-efficient training, and Burer–Monteiro methods for matrix sensing and completion. It is also redundant: for every invertible $Q\in\mathrm{GL}(r)$, the factors $(BQ, Q^{-1}A)$ represent the same matrix. The loss is constant along this *gauge orbit*, but standard optimizers are not. They act on the factors, so their steps and momentum buffers depend on an arbitrary choice of representative, and two runs that start from the same matrix can end at different products.

Gauge dependence enters a factor optimizer through two sources, and QuotientOpt removes both.

1. **The factors at which the gradient is evaluated.** QuotientOpt differentiates at *balanced* factors, $B^\top B=AA^\top$, which are unique up to a rotation and the best-conditioned representatives on the orbit.
2. **The state carried between steps.** The gradient of a product loss is always *horizontal*, that is, orthogonal to the orbit. Momentum accumulated across steps and changes of representative acquires *vertical* components along the orbit, which move the product at second order. QuotientOpt transports the moment into the new coordinates and projects out its vertical part with an $r\times r$ Sylvester solve.

The factors remain the trainable variables, and $X$ is never formed. In exact arithmetic the product trajectory does not depend on the initial factorization, and QuotientOpt is a momentum method on the manifold of matrices of rank $r$ under an explicit quotient metric, so the gauge drops out of the analysis as well.

### Highlights

- **Invariant by construction.** Started from twelve factorizations of the same matrix, QuotientOpt ends within $10^{-4}$ of the same product, while AdamW deviates by as much as the target itself.
- **Better models.** Under matched tuning budgets, QuotientOpt improves held-out performance over AdamW on all five tasks, by 12–82%, with a more than five-fold lower test MSE on a signed-distance field.
- **Sharp guarantees.** An explicit quotient geometry, a Hessian bound free of $1/\sigma_r(X)$, the exact stability region and optimal tuning of the local momentum dynamics, stochastic stationarity rates, a generalization bound for the full optimizer state, and a local excess risk that matches the Cramér–Rao bound.
- **Cheap.** One $r\times r$ Sylvester solve per step on top of SGD with momentum, for $\mathcal{O}((m+d)r^2+r^3)$ extra work.

## Method

QuotientOpt keeps one first-moment pair $M_t=(M_{B,t},M_{A,t})$, one array per factor, as SGD with momentum does, but it updates that state in the coordinates selected at the current step.

<p align="center">
  <img src="assets/algorithm.png" width="540" alt="Algorithm 1: QuotientOpt">
</p>

Here $\Phi_Q(B,A)=(BQ, Q^{-1}A)$ is the gauge action and $D\Phi_Q(\xi)=(\xi_BQ, Q^{-1}\xi_A)$ its differential; $\mathcal{P}$ is the set of full-rank factor pairs and $\mathcal{S}\subset\mathcal{P}$ the set of balanced pairs. For $p=(B,A)$, a direction $\xi=(\xi_B,\xi_A)$, and $\Omega\in\mathbb{R}^{r\times r}$,

$$
C_p(\xi)=B^\top\xi_B-\xi_AA^\top,
\qquad
V_p(\Omega)=(B\Omega, -\Omega A).
$$

The directions $V_p(\Omega)$ are vertical: they leave $BA$ unchanged to first order. A direction is horizontal exactly when its vertical load $C_p(\xi)$ vanishes.

- **Balance (line 3).** The factors are replaced by a balanced representative of the same product, with $\bar B_t^\top\bar B_t=\bar A_t\bar A_t^\top=H_t$. The gauge $Q_t$ needs only $r\times r$ matrix functions of the two Gram matrices. Balancing changes neither $X_t$ nor the network function, and both balanced factors have condition number $\kappa(X_t)^{1/2}$, the best on the orbit.
- **Transport (line 4).** The moment is a tangent vector at the previous factors, so it moves with the differential of the gauge action, which preserves the product direction it encodes. Reusing the old buffer, or transforming it like a gradient, would change that direction.
- **Horizontal memory (lines 5–8).** The fresh gradient $\widehat g_t$ is horizontal, but the transported moment generally is not, so the vertical load of $\widehat M_t$ comes from the memory alone. Lines 7–8 remove it.
- **Factor step (line 9).** The step starts from the balanced factors and is a second-order retraction on the manifold of matrices of rank $r$.

Since $H_t\succ 0$, the Sylvester equation in line 7 has a unique solution. The eigenvalues of $H_t$ are the singular values $\sigma_i$ of $X_t$, so in an orthonormal eigenbasis $E_t$ of $H_t$ the solve is entrywise:

$$
\bigl(E_t^\top\Omega_tE_t\bigr)_{ij}=\frac{\bigl(E_t^\top C_tE_t\bigr)_{ij}}{\sigma_i+\sigma_j+2\varepsilon},
\qquad
C_t=C_{\bar p_t}(\widehat M_t).
$$

With $\varepsilon=0$ this is the exact projection onto the horizontal space; a small $\varepsilon\gt 0$ damps it. Every operation acts on $m\times r$, $r\times d$, or $r\times r$ matrices, so a step costs $\mathcal{O}((m+d)r^2+r^3)$ on top of the gradient. *Balance-only*, the ablation in our experiments, skips lines 7–8.

## Theory at a glance

Informal statements of the main results; the paper gives the precise assumptions and constants.

| Result | Statement |
|:--|:--|
| **Gauge&nbsp;invariance** | In exact arithmetic, for every $Q\in\mathrm{GL}(r)$, the runs from $(B_0,A_0)$ and from $(B_0Q, Q^{-1}A_0)$ produce the same products $X_t$ at every step. |
| **Quotient&nbsp;geometry** | At balanced factors, the factor gradient is the horizontal lift of the Riemannian gradient $K_X(G)=U\Sigma U^\top G+GV\Sigma V^\top$ of an explicit quotient metric, where $X=U\Sigma V^\top$ and $G=\nabla f(X)$. |
| **Vertical&nbsp;memory** | A vertical moment leaves the product unchanged to first order, but it moves every finite step by $\mathcal{O}(\eta^2\lVert\Omega\rVert_F)$. The projection removes exactly this term. |
| **Curvature** | $\lVert\operatorname{Hess} f(X)\rVert\le 2b\lVert\nabla^2 f(X)\rVert+\lVert\nabla f(X)\rVert_2$ whenever $\sigma_1(X)\le b$. The bound has no factor $1/\sigma_r(X)$, and its last coefficient cannot be reduced. |
| **Deep&nbsp;factorizations** | For a balanced chain $X=W_L\cdots W_1$, the joint projection has condition number $\kappa(X)^{2/L}\cot^2\frac{\pi}{2L}$ and is solved by a discrete sine transform. |
| **Local&nbsp;dynamics** | At a nondegenerate minimizer, the linearized iteration is stable if and only if $0\lt\eta(1-\beta)\Lambda\lt 2(1+\beta)$, and optimal tuning attains the heavy-ball rate $(\sqrt{\Lambda}-\sqrt{\mu})/(\sqrt{\Lambda}+\sqrt{\mu})$ of the quotient Hessian, whatever the factorization. |
| **Stochastic&nbsp;convergence** | With biased stochastic gradients and transported momentum, the average squared Riemannian gradient norm decays as $\mathcal{O}(T^{-1/2})$. Under restricted isometry, the rate is linear. |
| **Generalization** | Balancing does not enlarge the predictor class, and an algorithmic-stability bound controls the generalization gap of the full optimizer state, momentum included. |
| **Statistical&nbsp;efficiency** | For low-rank sensing with noise variance $\sigma_w^2$, $n\mathbb{E}\bigl[R(\widehat X_n)-R(X_\star)\bigr]\to\frac{1}{2}r(m+d-r)\sigma_w^2$, the Cramér–Rao bound for Gaussian noise. |

## Results

We compare QuotientOpt with AdamW and SGD with momentum (SGD-M) applied to the same factors, and with *balance-only*. QuotientOpt and balance-only use $\beta=0.9$ and $\varepsilon=10^{-6}$. All methods share the search space of each task (13 settings per method on CiteSeer, the SDF, and matrix completion; six learning rates on Cora), and settings and checkpoints are selected on validation loss only. The five tasks are node classification on Cora and CiteSeer with a rank-4 GCN adapter, a sphere signed-distance field (SDF) fitted by a rank-8 SIREN, a Poisson problem solved by a rank-16 PINN, and rank-8 completion of a $128\times128$ matrix of condition number 100.

### Held-out performance

| Method | Cora<br><sub>CE ↓</sub> | CiteSeer<br><sub>CE ↓ (accuracy)</sub> | SDF<br><sub>MSE ×10⁻⁵ ↓</sub> | Poisson PINN<br><sub>error ×10⁻² ↓</sub> | Matrix completion<br><sub>epochs ↓</sub> |
|:--|:--:|:--:|:--:|:--:|:--:|
| AdamW | 1.14 ± 0.08 | 1.38 (45.7%) | 6.21 ± 0.17 | 6.16 ± 0.30 | 138 |
| SGD-M | **0.87 ± 0.06** | 1.25 (54.2%) | 26.2 ± 6.2 | 7.22 ± 0.70 | &gt;2000 |
| Balance-only (ablation) | 0.88 ± 0.06 | **1.22** (65.1%) | 1.18 ± 0.07 | 4.98 ± 0.30 | 117 |
| **QuotientOpt (ours)** | 0.88 ± 0.06 | **1.22** (65.1%) | **1.10 ± 0.26** | **4.97 ± 0.30** | **107** |
| *Change vs. AdamW* | *−23%* | *−12%* | *−82%* | *−19%* | *−22%* |

<sub>Held-out performance under matched tuning budgets (lower is better). Cora, SDF, and PINN: mean ± standard deviation over three initializations; CiteSeer and matrix completion: best of 13 settings. CiteSeer test accuracy is in parentheses, and matrix completion reports the epochs needed to reach 10⁻⁴ of the initial validation MSE. Best values are in bold.</sub>

QuotientOpt improves on AdamW on all five tasks, by 12–82%, and attains the best value on four of them. The gains are largest where optimization is hardest: on the SDF its test MSE is more than five times smaller than that of AdamW, and on CiteSeer its test accuracy is almost twenty points higher. On Cora, the SDF, and the PINN, QuotientOpt is ahead of AdamW for each of the three initializations.

<p align="center">
  <img src="assets/training_curves.png" width="100%" alt="Training curves on Cora, CiteSeer, the SDF, and matrix completion">
</p>
<p align="center"><sub><b>Training curves of the runs in the table.</b> Validation loss on (a) Cora, (b) CiteSeer, and (c) the SDF, and training MSE on (d) matrix completion. In (a) and (c), thin lines are the three initializations and thick lines their mean; balance-only is dotted.</sub></p>

On both graphs, the validation loss of AdamW rises early and settles far above that of QuotientOpt. On the SDF, AdamW becomes unstable after about 1000 epochs while QuotientOpt keeps improving, and on matrix completion QuotientOpt reaches the numerical floor within a few hundred epochs while AdamW oscillates.

<details>
<summary><b>Poisson PINN:</b> the balanced methods finish lowest for every initialization</summary>
<br>
<p align="center">
  <img src="assets/poisson_pinn.png" width="520" alt="Validation loss on the Poisson PINN">
</p>
<p align="center"><sub>Validation loss on the Poisson PINN (rank 16, learning rate 10⁻³). Thin lines are the three initializations and thick lines their mean.</sub></p>
</details>

### Invariance to the factorization

Every method starts from the same product written in twelve factorizations $\Phi_Q(B_0,A_0)$: scalar gauges $Q=qI$ and dense gauges with condition numbers up to $10^4$. After 1000 updates on a rank-16 sensing problem, we measure the disagreement $\Delta_T=\lVert X_T^{(Q)}-X_T^{(I)}\rVert_F/\lVert X_\star\rVert_F$ with the identity-gauge run.

<p align="center">
  <img src="assets/gauge_invariance.png" width="100%" alt="Product disagreement under twelve gauges and vertical update energy">
</p>
<p align="center"><sub><b>Product disagreement under twelve gauges</b> (rank-16 sensing). Final disagreement Δ<sub>T</sub> with the identity-gauge run for (a) scalar gauges <i>Q</i>&nbsp;=&nbsp;<i>qI</i> and (b) dense gauges of condition number κ(<i>Q</i>), and (c) mean vertical energy of the update direction. Crosses mark SGD-M runs that diverged.</sub></p>

Under every gauge, both balanced methods end within $10^{-4}$ of the identity-gauge product, as predicted for exact arithmetic. AdamW deviates by as much as the target itself, and SGD-M, whose unbalanced step depends on $QQ^\top$, diverges under five gauges. Panel (c) isolates the projection: the Sylvester correction lowers the vertical energy of the update by eight orders of magnitude, to numerical zero, so QuotientOpt is the only method that is both invariant to the factorization and exactly horizontal.

### Speed at fine accuracy

| Method | SDF, 10⁻⁴ | Matrix completion, 10⁻⁴ | Matrix completion, 10⁻⁶ |
|:--|:--:|:--:|:--:|
| AdamW | &gt;2000 | 138 | 215 |
| SGD-M | &gt;2000 | &gt;2000 | &gt;2000 |
| Balance-only | 1183 | 117 | 162 |
| **QuotientOpt (ours)** | **1142** | **107** | **150** |

<sub>Epochs until the best validation MSE over the 13 settings of a method first falls below the given fraction of its initial value (lower is better), within 2000 epochs.</sub>

QuotientOpt reaches every target first, as the local theory predicts: 22–30% earlier than AdamW on matrix completion, while on the SDF only the balanced methods reach $10^{-4}$ and SGD-M reaches no target.

### Robustness to the learning rate

| Method | 3·10⁻⁵ | 10⁻⁴ | 3·10⁻⁴ | 10⁻³ | 3·10⁻³ | 10⁻² |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| AdamW | 56.0 | 63.4 | 64.4 | 65.6 | 66.2 | 67.2 |
| SGD-M | 61.6 | 69.4 | 70.2 | **71.8** | 71.2 | **74.2** |
| Balance-only | **61.8** | **69.8** | **70.6** | 71.2 | **71.8** | 73.0 |
| **QuotientOpt (ours)** | **61.8** | **69.8** | **70.6** | 71.2 | **71.8** | 73.0 |

<sub>Best validation accuracy (%) on Cora at each learning rate (higher is better).</sub>

Across more than two orders of magnitude, QuotientOpt is about six points of validation accuracy above AdamW at every learning rate, and it is the best or tied-best method at four of the six. The gain is a property of the update, not of a tuned step size: from $10^{-4}$ upward, the final validation cross-entropy of AdamW is two to three times that of QuotientOpt.

<details>
<summary><b>Cora:</b> validation cross-entropy at every learning rate</summary>
<br>
<p align="center">
  <img src="assets/cora_learning_rates.png" width="100%" alt="Validation cross-entropy on Cora, one panel per learning rate">
</p>
<p align="center"><sub>Validation cross-entropy on Cora, one panel per learning rate.</sub></p>
</details>

### Balancing versus projection

Balance-only and QuotientOpt differ only in lines 7–8. Balancing with transported memory accounts for the invariance and for most of the gain over the factor baselines: balance-only is within 0.13% of QuotientOpt on Cora, CiteSeer, and the PINN, and its curves nearly coincide with those of QuotientOpt. The projection adds the rest where training reaches small losses. It lowers the SDF test MSE further and reaches the fine targets 3–9% earlier, as expected for an effect that acts at second order and accumulates over many small steps, at the cost of one $r\times r$ Sylvester solve per step.

## Installation

```bash
git clone https://github.com/Hik289/manifold-quotient-optimization.git
cd manifold-quotient-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # NumPy, SciPy, PyTorch, Matplotlib
pip install -r requirements-benchmarks.txt    # optional: graph, vision, and language benchmarks
```

Check the installation with a two-epoch CPU run on generated data, and with the numerical tests:

```bash
python experiments/full_proposal/run.py examples/matrix_sensing_smoke.json \
    --device cpu --smoke-epochs 2 --output outputs
python -m pytest experiments/tests -q
```

The smoke run writes its configuration, checkpoints, and per-epoch record to `outputs/<run-id>/`; it checks that the code runs and is not a paper result. The tests verify the geometric identities, including balancing, the Sylvester projection, horizontality, and gauge consistency.

## Using QuotientOpt

QuotientOpt trains the factors of `LowRankLinear` layers, which compute $W_0+BA$ with a frozen base $W_0$; pass `frozen_base=False` for a purely low-rank layer. Call `prepare()` before each forward pass and `step()` after each backward pass:

```python
import sys, torch
sys.path.insert(0, "experiments/full_proposal")    # run from the repository root
from geometry_torch import LowRankLinear, FactorOptimizer
from models_full import replace_linear

model = torch.nn.Sequential(
    LowRankLinear(784, 256, rank=8), torch.nn.ReLU(),
    LowRankLinear(256, 10, rank=8),
)
# To adapt a pretrained layer instead: model[0] = replace_linear(pretrained_linear, rank=8)

optimizer = FactorOptimizer(model, dict(
    method="quotientopt", lr=1e-3, beta=0.9, eps=1e-6, balance_interval=1,
))

for x, y in loader:
    optimizer.prepare()                      # lines 3-4: balance the factors, transport the moment
    loss = torch.nn.functional.cross_entropy(model(x), y)
    optimizer.zero_grad(model)
    loss.backward()
    optimizer.step()                         # lines 5-9: accumulate, project, take the factor step
```

- `method="balance_only"` runs the ablation, and `"adamw"` and `"sgdm"` run the factor baselines of the paper.
- Parameters outside the factors, such as biases and dense layers, are updated by AdamW with the same learning rate, as in all experiments of the paper.
- Balancing needs full-rank factors, so `LowRankLinear` initializes $B$ small but not at zero.

## Reproducing the paper

Every run is a JSON configuration executed by [`run.py`](experiments/full_proposal/run.py), which saves complete, resumable checkpoints. The campaigns behind the paper fix their configurations in a `plan.json` and carry a copy of the training code that produced them:

```bash
cd experiments/full_proposal

# CiteSeer, SDF, and matrix completion, 13 settings per method:
# held-out table (CiteSeer, matrix completion), fine-accuracy table, curves (b) and (d)
python new_task_campaign_v1/campaign.py
python factor_step_campaign_v1/campaign.py

# Cora and SDF, three initializations: held-out table, curves (a) and (c)
python initialization_confirmation_v1/campaign.py

# Poisson PINN, initializations 43 and 44: held-out table, PINN curves
python focused_poisson_v1/campaign.py

# Gauge control (twelve gauges) and Cora learning-rate sweep
python priority_evidence.py --group gauge_matrix
python priority_evidence.py --group graph_lr
```

- A campaign runs as a queue. `--task completion128_r8`, for example, restricts it to one task of its `plan.json`, and workers started with different `--slot` values share the queue. Interrupted runs resume from their last checkpoint.
- Each run writes its configuration, checkpoints, and per-epoch metrics, including the vertical energy and the balance error, to `runs/<run-id>/`.
- Cora and CiteSeer are downloaded through PyTorch Geometric into `$QUOTIENT_DATA` (by default a `data/` folder next to the code). The SDF, PINN, sensing, and completion data are generated with fixed seeds.
- Matrix completion and the gauge control run in a few minutes on a CPU. Results can differ slightly across hardware, because unstable baseline runs are sensitive to floating-point details.
- The initialization-42 PINN runs are the matching configurations of the full grid in [`grid.py`](experiments/full_proposal/grid.py), which lists many more settings than the paper reports.

## Repository structure

```text
.
├── experiments/
│   ├── full_proposal/              # PyTorch implementation used in the paper
│   │   ├── geometry_torch.py       # balancing, Sylvester projection, FactorOptimizer
│   │   ├── run.py                  # one resumable run from a JSON configuration
│   │   ├── models_full.py          # models with low-rank layers: GCN, SIREN, PINN, ...
│   │   ├── datasets_full.py        # data loading and fixed splits
│   │   ├── chain.py                # depth-L chains with a joint projection
│   │   ├── grid.py                 # full task and hyperparameter grid
│   │   ├── priority_evidence.py    # gauge control and Cora learning-rate sweep
│   │   └── *_v1/                   # campaigns behind the paper: plan.json and frozen code
│   ├── geometry.py                 # NumPy reference implementation (with optimizers.py)
│   └── tests/                      # numerical tests of the geometric identities
├── analysis/                       # float64 checks of the paper's identities and constants
├── examples/                       # configuration of the CPU smoke run
├── figure_code/                    # bundled plot data and loss-figure script
├── assets/                         # figures of this README
└── paper/                          # LaTeX source of an earlier draft of the paper
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{quotientopt2026,
  title  = {Gauge-Invariant Low-Rank Optimization:
            Balanced Quotient Geometry, Convergence, and Generalization},
  author = {{QuotientOpt contributors}},
  year   = {2026},
  url    = {https://github.com/Hik289/manifold-quotient-optimization}
}
```

## License

This project is released under the [MIT License](LICENSE).
