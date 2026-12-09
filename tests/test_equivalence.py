"""Parallel (Fast) and coefficient-space (Memory) backends must agree."""

import pytest
import torch

from mimomamba import MIMOConfig, MIMOMamba


def _pair(dtype, **cfg):
    base = dict(d_model=16, n_layers=2, n_heads=4, d_state=8, poly_degree=4,
                expand_factor=1, dropout=0.0, low_rank=4)
    base.update(cfg)
    fast = MIMOMamba(MIMOConfig(**base, backend="parallel")).to(dtype)
    mem = MIMOMamba(MIMOConfig(**base, backend="coeff")).to(dtype)
    mem.load_state_dict(fast.state_dict())
    return fast, mem


@pytest.mark.parametrize("share_A", [False, True])
@pytest.mark.parametrize("poly_degree", [1, 2, 4])
def test_forward_matches(share_A, poly_degree):
    torch.manual_seed(0)
    fast, mem = _pair(torch.float64, share_A=share_A, poly_degree=poly_degree)
    x = torch.randn(3, 9, 16, dtype=torch.float64)
    y_fast, y_mem = fast(x), mem(x)
    rel = (y_fast - y_mem).norm() / y_fast.norm()
    assert rel < 1e-10, rel


def test_float32_matches():
    torch.manual_seed(0)
    fast, mem = _pair(torch.float32)
    x = torch.randn(8, 10, 16)
    y_fast, y_mem = fast(x), mem(x)
    rel = (y_fast - y_mem).norm() / y_fast.norm()
    assert rel < 1e-5, rel


def test_gradients_match():
    torch.manual_seed(0)
    fast, mem = _pair(torch.float64)
    x = torch.randn(4, 10, 16, dtype=torch.float64)
    fast(x).sum().backward()
    mem(x).sum().backward()
    g_fast = torch.cat([p.grad.flatten() for p in fast.parameters()])
    g_mem = torch.cat([p.grad.flatten() for p in mem.parameters()])
    rel = (g_fast - g_mem).norm() / g_fast.norm()
    assert rel < 1e-10, rel


def test_transition_norm_gram_matches_materialized():
    """||A_t||_F must be recoverable from the coefficient-space Gram matrix."""
    from mimomamba.scan import base_powers, power_gram, transition_norm

    torch.manual_seed(0)
    H, D, K = 3, 6, 5
    A = torch.randn(H, D, D, dtype=torch.float64)
    A = 0.5 * (A + A.transpose(-1, -2)) / D
    powers = base_powers(A, K)
    gram = power_gram(powers)
    alpha = torch.randn(2, H, K, dtype=torch.float64)
    At = torch.einsum("bhp,hpij->bhij", alpha, powers)
    expected = At.flatten(-2).norm(dim=-1)
    actual = transition_norm(alpha, gram)
    assert torch.allclose(actual, expected.clamp(min=1.0), rtol=1e-12)


def test_polynomial_transitions_commute():
    """A_t is a polynomial in A_base, so it must commute with A_base."""
    torch.manual_seed(0)
    from mimomamba.scan import base_powers

    H, D, K = 2, 5, 4
    A = torch.randn(H, D, D, dtype=torch.float64)
    powers = base_powers(A, K)
    alpha = torch.randn(H, K, dtype=torch.float64)
    At = torch.einsum("hp,hpij->hij", alpha, powers)
    comm = At @ A - A @ At
    assert comm.abs().max() < 1e-12
