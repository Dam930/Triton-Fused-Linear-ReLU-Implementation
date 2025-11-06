import torch

from fused_linear_relu.autograd.fused_linear_relu_function import (
    FusedLinearReLUFunction,
)


class FusedLinearReLUModule(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(FusedLinearReLUModule, self).__init__()
        self.weight = torch.nn.Parameter(
            torch.nn.init.xavier_uniform_(torch.randn(in_features, out_features))
        )
        if bias:
            self.bias = torch.nn.Parameter(
                torch.nn.init.zeros_(torch.randn(out_features))
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return FusedLinearReLUFunction.apply(x, self.weight, self.bias)
