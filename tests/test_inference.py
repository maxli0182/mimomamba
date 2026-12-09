"""Cached inference must reproduce the full-sequence last step."""

import torch

from mimomamba import MIMOConfig, MIMOMamba


def _model(backend):
    torch.manual_seed(0)
    return MIMOMamba(MIMOConfig(
        d_model=16, n_layers=2, n_heads=4, d_state=8, poly_degree=3,
        expand_factor=1, dropout=0.0, low_rank=4, backend=backend))


def test_cache_matches_full_forward_parallel():
    model = _model("parallel").eval()
    x = torch.randn(3, 12, 16)
    with torch.no_grad():
        y_full = model(x)[:, -1]
        cache = model.allocate_inference_cache(3)
        _ = model(x[:, :-1], cache=cache)
        y_last = model.step(x[:, -1:], cache=cache).squeeze(1)
    assert torch.allclose(y_full, y_last, atol=1e-5, rtol=1e-4)


def test_cache_matches_full_forward_coeff():
    model = _model("coeff").eval()
    x = torch.randn(3, 12, 16)
    with torch.no_grad():
        y_full = model(x)[:, -1]
        cache = model.allocate_inference_cache(3)
        _ = model(x[:, :-1], cache=cache)
        y_last = model.step(x[:, -1:], cache=cache).squeeze(1)
    assert torch.allclose(y_full, y_last, atol=1e-5, rtol=1e-4)


def test_step_with_state_matches_forward():
    """Feeding a non-zero state through forward equals one manual step."""
    model = _model("coeff").eval()
    x = torch.randn(2, 1, 16)
    state = torch.randn(2, 4, 8) * 0.5
    with torch.no_grad():
        y_forward, h1 = model.layers[0].ssm(
            model.layers[0].norm(x), ssm_state=state, return_final_state=True)
        y_step = model.layers[0].ssm.step(
            model.layers[0].norm(x).squeeze(1), state.clone())
    assert torch.allclose(y_forward.squeeze(1), y_step, atol=1e-5, rtol=1e-4)
