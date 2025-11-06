import torch
import triton
import triton.language as tl


@triton.jit
def fused_linear_relu(
    x_ptr,
    x_stride_b,
    x_stride_n,
    weight_ptr,
    weight_stride_n,
    weight_stride_k,
    bias_ptr,
    y_ptr,
    y_stride_b,
    y_stride_k,
    B: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Convert pointers to appropriate types
    x_ptr = x_ptr.to(tl.pointer_type(tl.float32))
    weight_ptr = weight_ptr.to(tl.pointer_type(tl.float32))
    y_ptr = y_ptr.to(tl.pointer_type(tl.float32))

    # Program ids
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    # Get block pointers
    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(B, N),
        strides=(x_stride_b, x_stride_n),
        offsets=(pid_b, 0),
        block_shape=(1, N),
        order=(0, 1),
    )
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(N, K),
        strides=(weight_stride_n, weight_stride_k),
        offsets=(0, pid_k * BLOCK_SIZE),
        block_shape=(N, BLOCK_SIZE),
        order=(0, 1),
    )
    y_block_ptr = tl.make_block_ptr(
        y_ptr,
        shape=(B, K),
        strides=(y_stride_b, y_stride_k),
        offsets=(pid_b, pid_k * BLOCK_SIZE),
        block_shape=(1, BLOCK_SIZE),
        order=(0, 1),
    )

    # Bias addition
    if bias_ptr is not None:
        bias_block_ptr = tl.make_block_ptr(
            bias_ptr,
            shape=(K,),
            strides=(1,),
            offsets=(pid_k * BLOCK_SIZE,),
            block_shape=(BLOCK_SIZE,),
            order=(0,),
        )

    # Load blocks
    x_block = tl.load(x_block_ptr, boundary_check=(1,), padding_option="zero")
    weight_block = tl.load(
        weight_block_ptr, boundary_check=(0, 1), padding_option="zero"
    )

    # Matrix multiplication
    acc = tl.dot(
        x_block,
        weight_block,
    )

    # Add bias if provided
    if bias_ptr is not None:
        bias_block = tl.load(bias_block_ptr, boundary_check=(0,), padding_option="zero")
        acc += bias_block

    # Apply ReLU activation
    acc = tl.maximum(acc, 0.0)

    # Write the result to the output tensor
    tl.store(y_block_ptr, acc)


def fused_linear_relu_forward(x, weight, bias=None):
    B, N = x.shape
    N_w, K = weight.shape
    assert N == N_w, "Incompatible matrix dimensions"

    y = torch.empty((B, K), device=x.device, dtype=x.dtype)

    # Define the strides
    (x_stride_b, x_stride_n) = x.stride()
    (weight_stride_n, weight_stride_k) = weight.stride()
    (y_stride_b, y_stride_k) = y.stride()

    BLOCK_SIZE = 64
    NUM_BLOCKS_K = triton.cdiv(K, BLOCK_SIZE)
    grid = (B, NUM_BLOCKS_K)

    fused_linear_relu[grid](
        x,
        x_stride_b,
        x_stride_n,
        weight,
        weight_stride_n,
        weight_stride_k,
        bias,
        y,
        y_stride_b,
        y_stride_k,
        B,
        N,
        K,
        BLOCK_SIZE,
    )

    return y
