# Fused Linear ReLU Implementation

A high-performance implementation of fused Linear + ReLU operations using PyTorch and Triton, designed to reduce computational overhead and improve inference speed compared to standard sequential operations.

## Overview

This project provides a custom PyTorch module that combines linear transformation and ReLU activation into a single optimized kernel using OpenAI's Triton. The fused operation eliminates intermediate tensor allocations and memory bandwidth bottlenecks, resulting in improved performance for neural network inference and training.

### Key Features

- **Performance Optimization**: Single kernel execution reduces memory bandwidth requirements
- **PyTorch Integration**: Full compatibility with PyTorch's autograd system
- **GPU Acceleration**: Leverages Triton for efficient GPU kernel implementation
- **Drop-in Replacement**: Compatible interface with standard PyTorch Linear + ReLU layers

## Project Structure

```text
fused_linear_relu/
├── kernels/                    # Triton kernel implementations
│   ├── __init__.py
│   └── kernel.py              # Core fused linear-relu kernel
├── autograd/                  # PyTorch autograd integration
│   ├── __init__.py
│   └── fused_linear_relu_function.py
└── module/                    # PyTorch module interface
    ├── __init__.py
    └── fused_linear_relu_module.py

tests/                         # Test suite
├── test_correct.py           # Correctness validation
├── test_speed.py            # Performance benchmarking
└── test_train.py           # Training functionality tests
```

## Requirements

- Python 3.8+
- PyTorch 2.9.0
- Triton 3.5.0
- CUDA-compatible GPU

## Installation

1. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
import torch
from fused_linear_relu.module import FusedLinearReLU

# Create the fused layer
layer = FusedLinearReLU(in_features=256, out_features=512)

# Use in your model
x = torch.randn(32, 256, device='cuda')
output = layer(x)  # Equivalent to: torch.relu(torch.linear(x, weight, bias))
```

### Function-level Interface

```python
from fused_linear_relu.kernels import fused_linear_relu_forward

x = torch.randn(32, 256, device='cuda')
weight = torch.randn(512, 256, device='cuda')
bias = torch.randn(512, device='cuda')

output = fused_linear_relu_forward(x, weight, bias)
```

## Testing

Run the test suite to validate correctness and performance:

```bash
# Run all tests
pytest tests/

# Test correctness only
pytest tests/test_correct.py

# Run performance benchmarks
pytest tests/test_speed.py

# Test training functionality
pytest tests/test_train.py
```

## Performance

The fused implementation typically shows improved performance compared to separate Linear + ReLU operations, particularly for:

- Medium to large batch sizes
- High-dimensional feature spaces
- Memory bandwidth-limited scenarios

Run `python tests/test_speed.py` for detailed performance comparisons on your hardware.

## License

This project is distributed under the terms specified in the LICENSE file.

