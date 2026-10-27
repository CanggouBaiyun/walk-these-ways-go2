#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void compute(int* result) {
    *result = 6 * 7;
}

int main() {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        std::fprintf(stderr, "No CUDA device is visible.\n");
        return EXIT_FAILURE;
    }
    check(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    std::printf("GPU: %s, compute capability %d.%d\n", properties.name,
                properties.major, properties.minor);

    int* device_result = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&device_result), sizeof(int)), "cudaMalloc");
    compute<<<1, 1>>>(device_result);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    int result = 0;
    check(cudaMemcpy(&result, device_result, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy");
    check(cudaFree(device_result), "cudaFree");
    if (result != 42) {
        std::fprintf(stderr, "Unexpected result: %d\n", result);
        return EXIT_FAILURE;
    }
    std::printf("PASS: native CUDA kernel returned %d\n", result);
    return EXIT_SUCCESS;
}
