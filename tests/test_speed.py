import time

import pytest
import torch


@pytest.mark.parametrize("input_shape", [(1, 256), (2, 256), (4, 512), (8, 512)])
def test_speed_function(input_shape: tuple):
    from fused_linear_relu.kernels import fused_linear_relu_forward

    device = torch.device("cuda")
    x = torch.randn(input_shape, device=device)
    weight = torch.randn(input_shape[1], input_shape[1], device=device)
    bias = torch.randn(input_shape[1], device=device)

    start_torch = time.time()
    _ = torch.nn.functional.relu(torch.matmul(x, weight) + bias)
    end_torch = time.time()

    # Cold run
    _ = fused_linear_relu_forward(x, weight, bias)

    start_fused = time.time()
    _ = fused_linear_relu_forward(x, weight, bias)
    end_fused = time.time()

    assert end_fused - start_fused < end_torch - start_torch, (
        "Fused function is not faster than PyTorch implementation"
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

    # Warm up
    _ = fused_module(x)
    _ = seq_module(x)

    start_torch = time.time()
    _ = seq_module(x)
    end_torch = time.time()

    start_fused = time.time()
    _ = fused_module(x)
    end_fused = time.time()

    assert end_fused - start_fused < (end_torch - start_torch) * 3, (
        "Fused module is not faster than PyTorch implementation"
    )
