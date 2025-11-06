import torch

from fused_linear_relu.kernels import fused_linear_relu_forward


class FusedLinearReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        ctx.save_for_backward(x, weight, bias)
        return fused_linear_relu_forward(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        grad_x = grad_weight = grad_bias = None

        grad_x = torch.matmul(grad_output, weight.t())
        grad_weight = torch.matmul(x.t(), grad_output)
        if bias is not None:
            grad_bias = grad_output.sum(0)

        return grad_x, grad_weight, grad_bias
