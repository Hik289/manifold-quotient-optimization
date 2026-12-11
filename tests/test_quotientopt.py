"""Unit tests for the PyTorch implementation of QuotientOpt.

The tests check, on small problems that run in seconds on a CPU, the properties
that the paper relies on:

* balancing keeps the product and equalizes the two Gram matrices,
* factor gradients of a product loss are horizontal (Theorem 4.1(iv)),
* the Sylvester projection removes the vertical load without changing the
  product direction, and its damped version leaves the residual 2*eps*Omega,
* the product trajectory of QuotientOpt and balance-only does not depend on the
  initial factorization, whereas that of AdamW does (Proposition 3.1),
* the CPU smoke run of the README finishes.

Run from the repository root:

    python -m pytest tests -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments" / "full_proposal"
sys.path.insert(0, str(CODE))

from geometry_torch import FactorOptimizer, LowRankLinear, balance, project  # noqa: E402


def rel(a, b):
    """Relative Frobenius distance of a from b."""
    return float((a - b).norm() / b.norm())


def factor_pair(m=12, d=9, r=3, seed=0):
    """A full-rank factor pair that is far from balanced."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, r, generator=g), 5.0 * torch.randn(r, d, generator=g)


def ill_conditioned_gauge(r, condition, seed):
    """A dense gauge Q in GL(r) with condition number `condition`."""
    g = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(r, r, generator=g))
    v, _ = torch.linalg.qr(torch.randn(r, r, generator=g))
    return u @ torch.diag(torch.logspace(0, torch.log10(torch.tensor(float(condition))), r)) @ v.T


def test_balance_keeps_product_and_equalizes_gram_matrices():
    B, A = factor_pair()
    Bb, Ab, Q = balance(B, A)
    assert rel(Bb @ Ab, B @ A) < 1e-5
    H = Bb.T @ Bb
    assert rel(Ab @ Ab.T, H) < 1e-5
    # The eigenvalues of the common Gram matrix are the singular values of X = BA.
    sigma = torch.linalg.svdvals(B @ A)[: B.shape[1]]
    assert rel(torch.linalg.eigvalsh(H).flip(0), sigma) < 1e-5
    # Q is the gauge that maps the old factors to the balanced ones.
    assert rel(B @ Q, Bb) < 1e-4
    assert rel(torch.linalg.solve(Q, A), Ab) < 1e-4


def test_factor_gradient_is_horizontal():
    torch.manual_seed(0)
    layer = LowRankLinear(9, 12, rank=3, bias=False, frozen_base=False)
    x, y = torch.randn(64, 9), torch.randn(64, 12)
    torch.nn.functional.mse_loss(layer(x), y).backward()
    B, A = layer.B.detach(), layer.A.detach()
    term = B.T @ layer.B.grad
    load = term - layer.A.grad @ A.T  # vertical load C_p of the gradient
    assert float(load.norm()) < 1e-5 * float(term.norm())


def test_projection_is_horizontal_and_keeps_product_direction():
    B, A, _ = balance(*factor_pair())
    g = torch.Generator().manual_seed(1)
    uB, uA = torch.randn(B.shape, generator=g), torch.randn(A.shape, generator=g)
    hB, hA, omega, residual = project(B, A, uB, uA, eps=0.0)
    load = B.T @ uB - uA @ A.T
    assert float(residual.norm()) < 1e-5 * float(load.norm())
    assert float(omega.norm()) > 1e-3  # the input had a vertical part to remove

    def differential(xB, xA):  # L_p(xi) = xi_B A + B xi_A
        return xB @ A + B @ xA

    assert rel(differential(hB, hA), differential(uB, uA)) < 1e-5


def test_damped_projection_leaves_two_eps_omega():
    B, A, _ = balance(*factor_pair())
    g = torch.Generator().manual_seed(2)
    uB, uA = torch.randn(B.shape, generator=g), torch.randn(A.shape, generator=g)
    eps = 0.1
    _, _, omega, residual = project(B, A, uB, uA, eps=eps)
    load = B.T @ uB - uA @ A.T
    # Damping leaves a small vertical load, exactly 2*eps*Omega up to float32 rounding.
    assert float(residual.norm()) > 1e-4 * float(load.norm())
    assert float((residual - 2 * eps * omega).norm()) < 1e-5 * float(load.norm())


def product_after_training(method, gauge, steps=60, lr=0.02):
    """Train one low-rank layer from the factorization (B0 Q, Q^-1 A0) and return BA."""
    m, d, r = 12, 10, 3
    g = torch.Generator().manual_seed(0)
    B0, A0 = torch.randn(m, r, generator=g), torch.randn(r, d, generator=g)
    target = torch.randn(m, r, generator=g) @ torch.randn(r, d, generator=g)
    x = torch.randn(128, d, generator=g)
    y = x @ target.T
    layer = LowRankLinear(d, m, rank=r, bias=False, frozen_base=False)
    with torch.no_grad():  # the same product, factored with the gauge Q
        layer.B.copy_(B0 @ gauge)
        layer.A.copy_(torch.linalg.solve(gauge, A0))
    model = torch.nn.Sequential(layer)
    optimizer = FactorOptimizer(model, dict(method=method, lr=lr, beta=0.9, eps=1e-6, balance_interval=1))
    for _ in range(steps):
        optimizer.prepare()
        loss = torch.nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad(model)
        loss.backward()
        optimizer.step()
    return (layer.B @ layer.A).detach(), B0 @ A0


@pytest.mark.parametrize("method", ["quotientopt", "balance_only"])
@pytest.mark.parametrize("gauge", ["scalar", "dense"])
def test_balanced_methods_are_invariant_to_the_factorization(method, gauge):
    r = 3
    Q = 10.0 * torch.eye(r) if gauge == "scalar" else ill_conditioned_gauge(r, 100, seed=3)
    X_identity, X0 = product_after_training(method, torch.eye(r))
    X_gauge, _ = product_after_training(method, Q)
    assert rel(X_identity, X0) > 0.1  # training moved the product
    assert rel(X_gauge, X_identity) < 1e-4


def test_adamw_depends_on_the_factorization():
    r = 3
    X_identity, _ = product_after_training("adamw", torch.eye(r))
    X_gauge, _ = product_after_training("adamw", ill_conditioned_gauge(r, 100, seed=3))
    assert rel(X_gauge, X_identity) > 1e-2


def test_smoke_run(tmp_path):
    config = ROOT / "examples" / "matrix_sensing_smoke.json"
    command = [sys.executable, str(CODE / "run.py"), str(config),
               "--device", "cpu", "--smoke-epochs", "2", "--output", str(tmp_path)]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=600)
    results = list(tmp_path.glob("*/result.json"))
    assert len(results) == 1
    record = json.loads(results[0].read_text())
    assert record["status"] == "smoke_only"
    assert record["completed_epochs"] == 2
