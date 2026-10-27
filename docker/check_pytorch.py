"""Check the custom PyTorch wheel on GPU, including CUDA extension compilation."""

import os
import sys

import torch
from torch.utils.cpp_extension import load_inline


CUDA_SOURCE = r"""
#include <torch/types.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

__global__ void add_one_kernel(const float* input, float* output, int64_t size) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) output[index] = input[index] + 1.0f;
}

torch::Tensor add_one_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Expected a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "Expected float32");
    TORCH_CHECK(input.is_contiguous(), "Expected contiguous input");
    const c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    const auto size = input.numel();
    if (size > 0) {
        const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
        add_one_kernel<<<(size + 255) / 256, 256, 0, stream.stream()>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
"""


def main() -> None:
    assert sys.version_info[:2] == (3, 8), sys.version
    assert torch.__version__ == "2.3.1+cu128sm120", torch.__version__
    assert torch.version.cuda == "12.8", torch.version.cuda
    assert torch.cuda.is_available(), "CUDA is unavailable to PyTorch"
    assert torch.cuda.get_device_capability(0) == (12, 0)
    assert "sm_120" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    assert not torch._C._GLIBCXX_USE_CXX11_ABI, "Expected the legacy C++ ABI"
    print("Python:", sys.version.split()[0], flush=True)
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    values = torch.arange(1024, device="cuda", dtype=torch.float32)
    torch.testing.assert_close((values * 2 + 1).cpu(), torch.arange(1024) * 2.0 + 1)
    matrix = torch.randn(128, 128, device="cuda", requires_grad=True)
    loss = (matrix @ matrix.t()).square().mean()
    loss.backward()
    assert torch.isfinite(matrix.grad).all().item()

    network = torch.nn.Sequential(
        torch.nn.Linear(32, 64), torch.nn.ELU(), torch.nn.Linear(64, 12)
    ).cuda()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    inputs = torch.randn(64, 32, device="cuda")
    for _ in range(2):
        optimizer.zero_grad()
        loss = network(inputs).square().mean()
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss).item()
    torch.cuda.synchronize()
    print("PASS: PyTorch CUDA ops, matrix multiplication, autograd and Adam", flush=True)

    os.environ.setdefault("MAX_JOBS", "2")
    extension = load_inline(
        name="wtw_sm120_check",
        cpp_sources="torch::Tensor add_one_cuda(torch::Tensor input);",
        cuda_sources=CUDA_SOURCE,
        functions=["add_one_cuda"],
        with_cuda=True,
        extra_cflags=["-O0"],
        extra_cuda_cflags=["-O0"],
        verbose=True,
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        inputs = torch.arange(2048, device="cuda", dtype=torch.float32)
        outputs = extension.add_one_cuda(inputs)
        expected = inputs + 1
    stream.synchronize()
    torch.testing.assert_close(outputs, expected)
    print("PASS: SM120 CUDA extension compiled and ran", flush=True)


if __name__ == "__main__":
    main()
