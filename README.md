<div align="center">

<h1>QuotientOpt: Gauge-Invariant Optimization of Low-Rank Models</h1>

<p><i>Anonymous authors &nbsp;·&nbsp; paper under double-blind review</i></p>

<p>
<a href="#abstract"><b>Abstract</b></a> &nbsp;|&nbsp;
<a href="#method"><b>Method</b></a> &nbsp;|&nbsp;
<a href="#theory"><b>Theory</b></a> &nbsp;|&nbsp;
<a href="#results"><b>Results</b></a> &nbsp;|&nbsp;
<a href="#getting-started"><b>Getting Started</b></a> &nbsp;|&nbsp;
<a href="#reproducing-the-paper"><b>Reproduction</b></a> &nbsp;|&nbsp;
<a href="#citation"><b>Citation</b></a>
</p>

<p>
<img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-2ea44f"></a>
</p>

</div>

<p align="center">
  <img src="assets/quotientopt_overview.png" width="100%" alt="One iteration of QuotientOpt: the product path (balance, gradient at the balanced factors, horizontal and vertical split, factor step, rebalance) and the state path (transport, accumulation, and an r-by-r Sylvester solve)">
</p>
<p align="center"><sub><b>One iteration of QuotientOpt.</b> Upper row, the product path: balance the factors, take the gradient at the balanced factors, split the moment into horizontal and vertical parts, take the factor step, and rebalance. Lower row, the state path: transport and accumulate the moment, then remove its vertical load with an <i>r</i>&nbsp;×&nbsp;<i>r</i> Sylvester solve in an eigenbasis of <i>H<sub>t</sub></i>.</sub></p>

**QuotientOpt** is a momentum optimizer for low-rank factors $X=BA$ whose trajectory depends only on the product $X$, not on how $X$ is factored. This repository is the official PyTorch implementation of the paper. It contains the optimizer, the configuration and frozen training code of every experiment, the plot data behind every figure, and double-precision checks of the paper's identities.

## News

- **[Dec 2026]** Synced with the revised paper: overview of the theory, gauge-control protocol, and unit tests for the PyTorch implementation.
- **[Nov 2026]** Code, experiment configurations, and plot data released.

## Abstract

Low-rank models parameterize a weight matrix as a product $X=BA$ of thin factors. The parameterization is redundant: for every invertible $Q$, the factors $(BQ,Q^{-1}A)$ represent the same matrix. Standard optimizers act on the factors, so their steps and momentum buffers depend on an arbitrary choice of representative. This gauge dependence has two sources, the factors at which the gradient is evaluated and the state carried between steps, and we remove both. Our method, QuotientOpt, balances the factors at every step, transports the momentum into the new coordinates, and projects out its component along the symmetry orbit with an $r\times r$ Sylvester solve. Its product trajectory does not depend on the initial factorization, and it is a momentum method on the manifold of rank-*r* matrices under an explicit quotient metric. We prove a curvature bound without inverse singular values, the exact stability region and optimal tuning of the local dynamics, stochastic stationarity rates, a generalization bound for the full optimizer state, and a local excess risk whose leading constant matches the Cramér–Rao bound. In experiments, QuotientOpt is invariant to the factorization, unlike AdamW, and improves held-out performance over AdamW on all five tasks, with a five-fold lower test error on a signed-distance field.

## Highlights

- **Invariant by construction.** Started from twelve factorizations of the same matrix, including dense gauges of condition number up to $10^4$, QuotientOpt ends within $10^{-4}$ of the same product, while AdamW deviates by as much as the target itself and SGD-M diverges under five gauges.
- **Better models.** With matched tuning budgets, QuotientOpt improves held-out performance over AdamW on all five tasks, by 12–82%, with a more than five-fold lower test MSE on a signed-distance field.
- **Sharp guarantees.** An explicit quotient metric, a Hessian bound without the factor $1/\sigma_r(X)$, the exact stability region and optimal tuning of the local momentum dynamics, stochastic stationarity rates, linear convergence for matrix sensing from any factorization, a generalization bound for the full optimizer state, and a local excess risk that attains the Cramér–Rao constant.
- **Cheap.** One $r\times r$ Sylvester solve per step on top of momentum SGD, for $\mathcal{O}((m+d)r^2+r^3)$ extra work; the product $X$ is never formed.

## Method

For every $Q\in\mathrm{GL}(r)$, the factors $(BQ,Q^{-1}A)$ represent the same matrix as $(B,A)$, so each rank-*r* matrix has an $r^2$-dimensional *gauge orbit* of factor pairs. A factor optimizer depends on the choice of representative through two sources, and QuotientOpt removes both.

1. **The factors at which the gradient is evaluated.** QuotientOpt differentiates at *balanced* factors, $B^\top B=AA^\top$, which are unique up to a rotation and the best-conditioned representatives on the orbit.
2. **The state carried between steps.** The per-example gradients of a product loss are always *horizontal*, that is, orthogonal to the orbit. Momentum is accumulated across steps and changes of representative, so it picks up *vertical* components along the orbit, which move the product at second order in every finite step. QuotientOpt transports the moment into the new coordinates and projects out its vertical part.

<p align="center">
  <img src="assets/algorithm.png" width="540" alt="Algorithm 1: QuotientOpt">
</p>

Here $\Phi_Q(B,A)=(BQ,Q^{-1}A)$ is the gauge action and $D\Phi_Q(\xi)=(\xi_BQ,Q^{-1}\xi_A)$ its differential, $\mathcal{P}$ is the set of full-rank factor pairs, and $\mathcal{S}\subset\mathcal{P}$ is the set of balanced pairs. For $p=(B,A)$, a direction $\xi=(\xi_B,\xi_A)$, and $\Omega\in\mathbb{R}^{r\times r}$, the vertical map and the vertical load are

$$
V_p(\Omega)=(B\Omega,-\Omega A),
\qquad
C_p(\xi)=B^\top\xi_B-\xi_AA^\top .
$$

Vertical directions $V_p(\Omega)$ leave $BA$ unchanged to first order, and a direction is horizontal exactly when its vertical load vanishes.

- **Balance (line 3).** The factors are replaced by a balanced representative of the same product, with $\bar B_t^\top\bar B_t=\bar A_t\bar A_t^\top=H_t$. The gauge $Q_t$ needs only $r\times r$ matrix functions of the two Gram matrices. Balancing changes neither $X_t$ nor the network function, and both balanced factors have condition number $\kappa(X_t)^{1/2}$.
- **Transport (line 4).** The moment is a tangent vector at the previous factors, so it moves with the differential of the gauge action, which preserves the product direction that the moment encodes. Reusing the old buffer, or transforming it like a gradient, would change this direction.
- **Horizontal memory (lines 5–8).** The new gradient is horizontal, but $D\Phi_Q$ preserves horizontality only for orthogonal $Q$, so the vertical load of $\widehat M_t$ comes only from the memory, $C_{\bar p_t}(\widehat M_t)=\beta C_{\bar p_t}(\widetilde M_t)$. Lines 7–8 remove it.
- **Factor step (line 9).** The step starts from the balanced factors and is a second-order retraction on the manifold of rank-*r* matrices.

Since $H_t\succ0$, the Sylvester equation in line 7 has a unique solution. The eigenvalues of $H_t$ are the singular values $\sigma_i$ of $X_t$, so in an orthonormal eigenbasis $E_t$ of $H_t$ the solve is entrywise:

$$
\bigl(E_t^\top\Omega_tE_t\bigr)_{ij}=\frac{\bigl(E_t^\top C_tE_t\bigr)_{ij}}{\sigma_i+\sigma_j+2\varepsilon},
\qquad
C_t=C_{\bar p_t}(\widehat M_t).
$$

For $\varepsilon=0$ this is the exact projection onto the horizontal space; for $\varepsilon\gt 0$ it leaves the residual load $2\varepsilon\Omega_t$. Every operation acts on $m\times r$, $r\times d$, or $r\times r$ matrices, so a step costs $\mathcal{O}((m+d)r^2+r^3)$ on top of the gradient. *Balance-only*, the ablation in the paper, skips lines 7–8.

**Why factor optimizers are not invariant.** Without balancing, a gradient step from the factors $\Phi_Q(B,A)$ moves the product by

$$
-\eta\bigl(BQQ^\top B^\top G+GA^\top(QQ^\top)^{-1}A\bigr)+\mathcal{O}(\eta^2),
\qquad G=\nabla f(X),
$$

which depends on $QQ^\top$, and the coordinatewise normalization of Adam is not covariant even under rotations. Once the factors are balanced, every line of Algorithm 1 is equivariant under orthogonal gauges, so in exact arithmetic the product trajectory of QuotientOpt depends only on $X_0$ (Proposition 3.1).

## Theory

Informal statements of the main results, with the numbering of the paper, which gives the precise assumptions and constants. Throughout, $X=U\Sigma V^\top$ has rank $r$ with $a\le\sigma_r(X)$ and $\sigma_1(X)\le b$, $G=\nabla f(X)$, and $0\lt\mu\lt\Lambda$ are the extreme eigenvalues of the quotient Hessian at a minimizer.

| Result | Informal statement | Paper |
|:--|:--|:--|
| **Gauge&nbsp;invariance** | The product trajectory $X_t$ is the same from every factorization of $X_0$. | Prop.&nbsp;3.1 |
| **Quotient&nbsp;geometry** | At balanced factors, the factor gradient is the horizontal lift of the Riemannian gradient $K_X(G)=U\Sigma U^\top G+GV\Sigma V^\top$ of an explicit quotient metric, and the spectrum of $K_X$ on the tangent space lies in $[a,2b]$. | Thm.&nbsp;4.1 |
| **Vertical&nbsp;memory** | A vertical moment leaves the product unchanged to first order but moves every finite step by $\mathcal{O}(\eta^2\lVert\Omega\rVert_F)$; the projection removes this term. | Prop.&nbsp;4.2 |
| **Curvature** | $\lVert\mathrm{Hess}_g f(X)\rVert\le 2b\lVert\nabla^2 f(X)\rVert+\lVert G\rVert_2$, with no factor $1/\sigma_r(X)$ and a last coefficient that cannot be improved. | Thm.&nbsp;4.3 |
| **Deep&nbsp;factorizations** | For a balanced chain $X=W_L\cdots W_1$, the joint projection has condition number $\kappa(X)^{2/L}\cot^2\frac{\pi}{2L}$ and is solved by a discrete sine transform. | Prop.&nbsp;4.4 |
| **Local&nbsp;dynamics** | The linearized iteration is stable if and only if $0\lt\eta(1-\beta)\Lambda\lt 2(1+\beta)$, and optimal tuning attains the heavy-ball rate $(\sqrt{\Lambda}-\sqrt{\mu})/(\sqrt{\Lambda}+\sqrt{\mu})$ for every factorization. | Thm.&nbsp;4.5 |
| **Global&nbsp;convergence** | Transported momentum reaches $\mathcal{O}(T^{-1/2})$ stationarity with stochastic gradients. Under restricted isometry, matrix sensing converges linearly, $f(X_T)\le(1-\eta\mu_{\mathrm{RIP}})^Tf(X_0)$, from every factorization of $X_0$. | Thms.&nbsp;4.6,&nbsp;4.7 |
| **Generalization** | Balancing does not enlarge the predictor class, and the generalization gap of the full optimizer state, momentum included, is $\mathcal{O}(1/n)$ for every fixed horizon. | Lem.&nbsp;4.8, Thm.&nbsp;4.9 |
| **Statistical&nbsp;efficiency** | For low-rank sensing with noise variance $\sigma_w^2$, $n\mathbb{E}\bigl[R(\widehat X_n)-R(X_\star)\bigr]\to\frac{1}{2}\sigma_w^2r(m+d-r)$, the Cramér–Rao bound for Gaussian noise. | Lem.&nbsp;4.10, Thm.&nbsp;4.11 |

## Results

**Tasks.** Node classification on Cora and CiteSeer with a rank-4 GCN adapter, a sphere signed-distance field (SDF) fitted by a rank-8 SIREN, a Poisson problem solved by a rank-16 PINN, rank-8 completion of a $128\times128$ matrix of condition number 100, and, as a gauge control, rank-16 sensing of a $128\times128$ target from 19,200 Gaussian measurements.

**Protocol.** We compare QuotientOpt with AdamW and SGD with momentum (SGD-M) on the same factors, and with *balance-only*, Algorithm 1 without lines 7–8. Both balanced methods use $\beta=0.9$ and $\varepsilon=10^{-6}$. All methods share one search space per task (13 settings on CiteSeer, the SDF, and matrix completion, and six learning rates on Cora) and are selected on validation loss only. Cora, the SDF, and the PINN use three initializations.

### Held-out performance

| Method | Cora | CiteSeer | SDF | Poisson PINN | Matrix completion |
|:--|:--:|:--:|:--:|:--:|:--:|
| AdamW | 1.14&nbsp;±&nbsp;0.08 | 1.38 (45.7%) | 6.21&nbsp;±&nbsp;0.17 | 6.16&nbsp;±&nbsp;0.30 | 138 |
| SGD-M | **0.87&nbsp;±&nbsp;0.06** | 1.25 (54.2%) | 26.2&nbsp;±&nbsp;6.2 | 7.22&nbsp;±&nbsp;0.70 | &gt;2000 |
| Balance-only (ablation) | 0.88&nbsp;±&nbsp;0.06 | **1.22** (**65.1%**) | 1.18&nbsp;±&nbsp;0.07 | 4.98&nbsp;±&nbsp;0.30 | 117 |
| **QuotientOpt (ours)** | 0.88&nbsp;±&nbsp;0.06 | **1.22** (**65.1%**) | **1.10&nbsp;±&nbsp;0.26** | **4.97&nbsp;±&nbsp;0.30** | **107** |
| *Change vs. AdamW* | *↓&nbsp;23%* | *↓&nbsp;12% (↑&nbsp;19.4 points)* | *↓&nbsp;82%* | *↓&nbsp;19%* | *↓&nbsp;22%* |

<sub>Table 2 of the paper. Test cross-entropy on Cora and CiteSeer (test accuracy in parentheses), test MSE (×10⁻⁵) on the SDF, relative test error (×10⁻²) on the PINN, and epochs to 10⁻⁴ of the initial validation MSE on matrix completion; lower is better. Mean ± standard deviation over three initializations, or best of 13 settings on CiteSeer and matrix completion.</sub>

QuotientOpt improves on AdamW on all five tasks and attains the best value on four of them. A factor optimizer takes a product step that depends on the current factorization, which drifts along the orbit during training. QuotientOpt always steps from balanced factors, where the factor gradient is the Riemannian gradient of the quotient metric, so its step depends only on the product. On the SDF, AdamW becomes unstable after about 1000 epochs while QuotientOpt keeps improving, and on both graphs the fast training fit of AdamW does not carry over to held-out nodes. Balancing leaves the predictor class unchanged, so the gains come from the optimization path.

<p align="center">
  <img src="assets/training_curves.png" width="100%" alt="Training curves on Cora, CiteSeer, the SDF, the Poisson PINN, and matrix completion">
</p>
<p align="center"><sub><b>Training curves of the runs in the table</b> (Figure 2 of the paper). Validation loss on (a) Cora, (b) CiteSeer, (c) the SDF, and (d) the PINN, and training MSE on (e) matrix completion. In (a), (c), and (d), thin lines are the three initializations and thick lines their mean; balance-only is dotted.</sub></p>

<details>
<summary><b>Every initialization:</b> on Cora, the SDF, and the PINN, QuotientOpt is ahead of AdamW for each of the three</summary>
<br>
<p align="center">
  <img src="assets/initializations.png" width="100%" alt="Test loss of every run across three initializations">
</p>
<p align="center"><sub>Test loss of every run on (a) Cora, (b) the SDF, and (c) the PINN. Markers are the three initializations and bars their mean.</sub></p>
</details>

### Invariance to the factorization

Every method starts from twelve factorizations $\Phi_Q(B_0,A_0)$ of the same product, with scalar gauges $Q=qI$ for $q$ from $10^{-3}$ to $10^3$ and dense gauges of condition number up to $10^4$. After 1000 updates on the rank-16 sensing problem, we measure the disagreement $\Delta_T=\lVert X_T^{(Q)}-X_T^{(I)}\rVert_F/\lVert X_\star\rVert_F$ with the identity-gauge run.

<p align="center">
  <img src="assets/gauge_invariance.png" width="100%" alt="Product disagreement under twelve gauges and vertical update energy">
</p>
<p align="center"><sub><b>Product disagreement under twelve gauges</b> (Figure 3 of the paper). Final disagreement Δ<sub>T</sub> with the identity-gauge run under (a) scalar gauges <i>Q</i>&nbsp;=&nbsp;<i>qI</i> and (b) dense gauges of condition number κ(<i>Q</i>), and (c) mean vertical energy of the update; crosses mark diverged SGD-M runs.</sub></p>

| Method | Finished runs | Largest disagreement Δ<sub>T</sub> | Mean vertical energy |
|:--|:--:|:--:|:--:|
| AdamW | 12 of 12 | 1.07 | 1.4&nbsp;×&nbsp;10⁻¹ |
| SGD-M | 7 of 12 | 0.89 | 5.7&nbsp;×&nbsp;10⁻⁵ |
| Balance-only | 12 of 12 | 5.4&nbsp;×&nbsp;10⁻⁵ | 1.9&nbsp;×&nbsp;10⁻⁶ |
| **QuotientOpt (ours)** | 12 of 12 | **5.2&nbsp;×&nbsp;10⁻⁵** | **1.2&nbsp;×&nbsp;10⁻¹⁴** |

Both balanced methods stay within $10^{-4}$ of the identity-gauge run under every gauge, the level of rounding error, as Proposition 3.1 predicts. AdamW ends as far from it as the target itself, because coordinatewise normalization does not commute with a change of gauge, not even with a rotation. SGD-M takes a product step that scales with $QQ^\top$ and diverges under five gauges. Balance-only is invariant too, but its moment keeps a small vertical part, which the projection lowers by eight orders of magnitude, to rounding level. QuotientOpt is the only method that is both invariant and exactly horizontal.

<details>
<summary><b>During training:</b> the worst-gauge loss of AdamW peaks at 1183, and the vertical energy of QuotientOpt stays at rounding level at every update</summary>
<br>
<p align="center">
  <img src="assets/gauge_training.png" width="100%" alt="Worst training loss over the twelve gauges and vertical energy of the update during training">
</p>
<p align="center"><sub>(a) Largest training loss over the twelve gauges and (b) vertical energy of the update direction, averaged over the finished runs. SGD-M is absent from (a) because it diverges under five gauges.</sub></p>
</details>

### Speed at fine accuracy

| Method | SDF, 10⁻⁴ | Matrix completion, 10⁻⁴ | Matrix completion, 10⁻⁶ |
|:--|:--:|:--:|:--:|
| AdamW | &gt;2000 | 138 | 215 |
| SGD-M | &gt;2000 | &gt;2000 | &gt;2000 |
| Balance-only | 1183 | 117 | 162 |
| **QuotientOpt (ours)** | **1142** | **107** | **150** |
| *Speed-up vs. AdamW* | *&gt;1.75×* | *1.29×* | *1.43×* |

<sub>Table 3 of the paper. Epochs until the best of 13 settings brings the validation MSE below the target, a fraction of its initial value, within 2000 epochs; lower is better.</sub>

QuotientOpt reaches every target first. Near a minimizer, its iteration is heavy-ball momentum on the quotient Hessian (Theorem 4.5), so its local speed depends only on the curvature of the product, whereas AdamW keeps a normalized step as the gradient vanishes and oscillates around the solution. On the SDF, only the balanced methods reach $10^{-4}$.

<details>
<summary><b>Validation envelopes:</b> the best progress of each optimizer over its 13 settings</summary>
<br>
<p align="center">
  <img src="assets/convergence_envelopes.png" width="100%" alt="Validation envelopes on the SDF and matrix completion">
</p>
<p align="center"><sub>Validation envelopes on (a) the SDF and (b) matrix completion, and (c) the first 250 epochs of the matrix-completion run of each method that reaches 10⁻⁴ first. Dotted lines mark the targets and dots the first hitting epochs.</sub></p>
</details>

### Robustness to the learning rate

| Method | 3·10⁻⁵ | 10⁻⁴ | 3·10⁻⁴ | 10⁻³ | 3·10⁻³ | 10⁻² |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| AdamW | 56.0 | 63.4 | 64.4 | 65.6 | 66.2 | 67.2 |
| SGD-M | 61.6 | 69.4 | 70.2 | **71.8** | 71.2 | **74.2** |
| Balance-only | **61.8** | **69.8** | **70.6** | 71.2 | **71.8** | 73.0 |
| **QuotientOpt (ours)** | **61.8** | **69.8** | **70.6** | 71.2 | **71.8** | 73.0 |
| *Gain vs. AdamW* | *+5.8* | *+6.4* | *+6.2* | *+5.6* | *+5.6* | *+5.8* |

<sub>Best validation accuracy (%) on Cora at each learning rate; higher is better.</sub>

At every learning rate, QuotientOpt is 5.6–6.4 points of validation accuracy above AdamW, and it is the best or tied-best method at four of the six. Balanced factors have singular values $\sigma_i(X)^{1/2}$ for any factorization that training reaches, so a learning rate gives the same product step throughout training, whereas the effective step of a factor optimizer changes with the factor scales.

<details>
<summary><b>Cora:</b> validation cross-entropy at every learning rate</summary>
<br>
<p align="center">
  <img src="assets/cora_learning_rates.png" width="100%" alt="Validation cross-entropy on Cora, one panel per learning rate">
</p>
<p align="center"><sub>Validation cross-entropy of every Cora run, one panel per learning rate. From 10⁻⁴ upward, the validation cross-entropy of AdamW rises after an early minimum and ends two to three times above that of QuotientOpt.</sub></p>
</details>

### Ablation: balancing versus projection

Balance-only and QuotientOpt differ only in lines 7–8. Balancing with transported memory provides the invariance and most of the gain: balance-only is within 0.13% of QuotientOpt on Cora, CiteSeer, and the PINN. The projection adds the rest at small losses, where it lowers the SDF test MSE further and reaches the fine targets 3–9% earlier. A vertical moment moves the product only at second order, which is negligible for one step but adds up over the many small steps near a minimizer. Balancing fixes the point at which gradients are taken, and the projection fixes the memory carried between steps.

## Getting Started

### Installation

```bash
git clone https://github.com/Hik289/manifold-quotient-optimization.git
cd manifold-quotient-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # NumPy, SciPy, PyTorch, Matplotlib
pip install -r requirements-benchmarks.txt    # optional: PyTorch Geometric and the other benchmark libraries
```

The code requires Python 3.9 or later and PyTorch 2.0 or later. Only the graph benchmarks need `requirements-benchmarks.txt`; every other task of the paper runs on generated data.

### Quick start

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
- Parameters outside the factors, such as biases and dense layers, are updated by AdamW with the same learning rate, as in every experiment of the paper.
- Balancing needs full-rank factors, so `LowRankLinear` initializes $B$ small but not at zero.

### Sanity checks

```bash
pip install pytest
python -m pytest tests -q
python experiments/full_proposal/run.py examples/matrix_sensing_smoke.json \
    --device cpu --smoke-epochs 2 --output outputs
```

The tests take a few seconds on a CPU. They check that balancing preserves the product, that factor gradients are horizontal, that the Sylvester projection removes the vertical load without changing the product direction, and that the product trajectories of QuotientOpt and balance-only from an ill-conditioned factorization match the identity-gauge run to within $10^{-4}$, while AdamW's do not. The smoke run writes its configuration, checkpoints, and per-epoch record to `outputs/<run-id>/`; it checks that the training code runs and is not a paper result.

## Reproducing the Paper

### Experiments

Every run is a JSON configuration executed by [`run.py`](experiments/full_proposal/run.py), which saves complete, resumable checkpoints. Each campaign behind the paper fixes its configurations in a `plan.json` and carries a frozen copy of the training code that produced them. Run the commands from `experiments/full_proposal/`:

| Paper result | Command | Runs |
|:--|:--|:--:|
| Table 2 (CiteSeer, matrix completion), Table 3, Figure 2b, 2e | `python new_task_campaign_v1/campaign.py`<br>`python factor_step_campaign_v1/campaign.py` | 52 per task |
| Table 2 (Cora, SDF), Figure 2a, 2c | `python initialization_confirmation_v1/campaign.py` | 24 |
| Table 2 (Poisson PINN), Figure 2d | `python focused_poisson_v1/campaign.py` | 8 |
| Figure 3, gauge control | `python priority_evidence.py --group gauge_matrix` | 48 |
| Learning-rate sweep on Cora | `python priority_evidence.py --group graph_lr` | 24 |

- A campaign runs as a queue. `--task completion128_r8`, for example, restricts it to one task of its `plan.json`, and workers started with different `--slot` values share the queue. Interrupted runs resume from their last checkpoint. The plans of the joint tuning study also list a Burgers DeepONet task that the paper does not report.
- Each run writes its configuration, checkpoints, and per-epoch metrics, including the vertical energy and the balance error, to `runs/<run-id>/`.
- Cora and CiteSeer are downloaded through PyTorch Geometric into `$QUOTIENT_DATA` (by default a `data/` folder next to the code). The SDF, PINN, sensing, and completion data are generated with fixed seeds.
- The PINN runs with initialization seed 42 are the matching configurations of the full grid in [`grid.py`](experiments/full_proposal/grid.py), which lists many more settings than the paper reports. [`recovery_v2/`](experiments/full_proposal/recovery_v2) replays gauge runs that stopped early and holds the Armijo backtracking control for the diverged SGD-M runs of the appendix.
- Matrix completion and the gauge control run in a few minutes on a CPU. Results can differ slightly across hardware, because unstable baseline runs are sensitive to floating-point details.

### Figures

Every figure of the paper is redrawn from bundled plot data, without rerunning any experiment:

```bash
python figure_code/plot_icml_figures.py       # Figures 2 and 3
python figure_code/plot_appendix_figures.py   # figures of the experimental appendix
```

The figures are written to `figures/`. After the campaigns have finished, `python combine_new_campaigns.py` and `python evidence_report.py` (in `experiments/full_proposal/`) collect their run records, and `python figure_code/plot_appendix_figures.py --rebuild` redraws the appendix figures from those records.

### Numerical checks of the identities

```bash
python experiments/full_proposal/check_geometry.py
for f in analysis/check_*.py; do python "$f"; done
```

These scripts evaluate the paper's identities in double precision on small random instances: the horizontal projection, the finite-step identity, the metric derivatives and the Hessian identity, the joint spectrum of deep chains, the exact local Jacobian, and the statistical constants. Each prints its measured errors and writes them to a JSON file next to itself. The algebraic identities hold to rounding error, and the derivative checks agree with central differences to about $10^{-10}$.

## Repository Structure

```text
.
├── experiments/full_proposal/      # PyTorch implementation used in the paper
│   ├── geometry_torch.py           # QuotientOpt: balancing, transport, Sylvester projection
│   ├── run.py                      # one resumable run from a JSON configuration
│   ├── models_full.py              # models with low-rank layers: GCN, SIREN, PINN, ...
│   ├── datasets_full.py            # data loading and fixed splits
│   ├── chain.py                    # depth-L chains with a joint projection
│   ├── grid.py                     # full task and hyperparameter grid
│   ├── priority_evidence.py        # gauge control and Cora learning-rate sweep
│   ├── check_geometry.py           # regression checks of the geometry
│   ├── *_v1/                       # frozen campaigns: plan.json and the code that ran them
│   └── recovery_v2/                # replays of stopped runs and the SGD-M backtracking control
├── analysis/                       # double-precision checks of the paper's identities
├── figure_code/                    # plotting scripts and bundled plot data for every figure
├── tests/                          # unit tests of the PyTorch implementation
├── examples/                       # configuration of the CPU smoke run
├── assets/                         # figures of this README
└── archive/                        # NumPy prototype and superseded scripts, not used in the paper
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{quotientopt2026,
  title  = {{QuotientOpt}: Gauge-Invariant Optimization of Low-Rank Models},
  author = {{Anonymous Authors}},
  year   = {2026},
  note   = {Paper under review},
  url    = {https://github.com/Hik289/manifold-quotient-optimization}
}
```

## License

This project is released under the [MIT License](LICENSE).
