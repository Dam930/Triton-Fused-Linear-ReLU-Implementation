import pytest
import torch


@pytest.mark.parametrize("input_shape", [(1, 256), (2, 256), (4, 512), (8, 512)])
def test_correctness_function(input_shape: tuple):
    from fused_linear_relu.kernels import fused_linear_relu_forward

    device = torch.device("cuda")
    x = torch.randn(input_shape, device=device)
    weight = torch.randn(input_shape[1], input_shape[1], device=device)
    bias = torch.randn(input_shape[1], device=device)

    result_torch = torch.nn.functional.relu(torch.matmul(x, weight) + bias)

    result_fused = fused_linear_relu_forward(x, weight, bias)

    assert torch.allclose(result_torch, result_fused, atol=0.1), (
        "Fused function output does not match PyTorch implementation"
    )


@pytest.mark.parametrize("input_shape", [(8, 512), (16, 256)])
def test_speed_module(input_shape: tuple):
    from fused_linear_relu.module import FusedLinearReLUModule

    device = torch.device("cuda")
    x = torch.randn(input_shape, device=device)

    fused_module = FusedLinearReLUModule(
        in_features=input_shape[1], out_features=input_shape[1]
    ).to(device)

    linear = torch.nn.Linear(input_shape[1], input_shape[1]).to(device)
    relu = torch.nn.ReLU().to(device)
    seq_module = torch.nn.Sequential(linear, relu).to(device)

    result_torch = seq_module(x)
    result_fused = fused_module(x)
    assert torch.allclose(result_torch, result_fused), (
        "Fused module output does not match PyTorch implementation"
    )
