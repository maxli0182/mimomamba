"""Acceleration backends: same algebra, faster execution."""

import pytest
import torch

from mimomamba import MIMOConfig, MIMOMamba

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _models(scan_backend, dtype=torch.float64, device="cpu"):
    base = dict(d_model=16, n_layers=2, n_heads=4, d_state=8, poly_degree=4,
                expand_factor=1, dropout=0.0, low_rank=4)
    ref = MIMOMamba(MIMOConfig(**base, backend="coeff")).to(dtype=dtype, device=device)
    vec = MIMOMamba(MIMOConfig(**base, backend="coeff",
                               scan_backend=scan_backend)).to(dtype=dtype, device=device)
    vec.load_state_dict(ref.state_dict())
    return ref, vec


def test_vectorized_matches_reference_fp64():
    torch.manual_seed(0)
    ref, vec = _models("vectorized")
    x = torch.randn(3, 11, 16, dtype=torch.float64)
    y_ref, y_vec = ref(x), vec(x)
    rel = (y_ref - y_vec).norm() / y_ref.norm()
    assert rel < 1e-10, rel


def test_vectorized_matches_reference_fp32():
    torch.manual_seed(0)
    ref, vec = _models("vectorized", dtype=torch.float32)
    x = torch.randn(8, 20, 16)
    y_ref, y_vec = ref(x), vec(x)
    rel = (y_ref - y_vec).norm() / y_ref.norm()
    assert rel < 1e-5, rel


def test_vectorized_gradients_match():
    torch.manual_seed(0)
    ref, vec = _models("vectorized")
    x = torch.randn(2, 7, 16, dtype=torch.float64)
    ref(x).sum().backward()
    vec(x).sum().backward()
    g_ref = torch.cat([p.grad.flatten() for p in ref.parameters()])
    g_vec = torch.cat([p.grad.flatten() for p in vec.parameters()])
    assert (g_ref - g_vec).norm() / g_ref.norm() < 1e-10


@CUDA
def test_cuda_graph_matches_eager():
    torch.manual_seed(0)
    base = dict(d_model=16, n_layers=2, n_heads=4, d_state=8, poly_degree=4,
                expand_factor=1, dropout=0.0, low_rank=4)
    ref = MIMOMamba(MIMOConfig(**base, backend="coeff")).cuda()
    graph = MIMOMamba(MIMOConfig(**base, backend="coeff")).cuda()
    graph.load_state_dict(ref.state_dict())
    graph.enable_cuda_graphs(batch_size=4, seq_len=12)

    x = torch.randn(4, 12, 16, device="cuda")
    ref.train(); graph.train()
    y_ref = ref(x)
    y_graph = graph(x)
    assert torch.allclose(y_ref, y_graph, atol=1e-6, rtol=1e-5)

    y_ref.sum().backward()
    y_graph.sum().backward()
    for p_ref, p_graph in zip(ref.parameters(), graph.parameters()):
        if p_ref.grad is not None:
            assert torch.allclose(p_ref.grad, p_graph.grad, atol=1e-6, rtol=1e-4)


@CUDA
def test_cuda_graph_falls_back_on_other_shape():
    base = dict(d_model=16, n_layers=2, n_heads=4, d_state=8, poly_degree=3,
                expand_factor=1, dropout=0.0, low_rank=4)
    model = MIMOMamba(MIMOConfig(**base, backend="coeff")).cuda()
    model.enable_cuda_graphs(batch_size=2, seq_len=8)
    out = model(torch.randn(2, 5, 16, device="cuda"))
    assert out.shape == (2, 5, 16)
