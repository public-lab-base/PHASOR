#include <cuda_runtime.h>
#include <cstdint>
__global__ void admit_copy_k(uint2 *d, const uint2 *s, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        d[i] = s[i];
}

bool admit_copy(void *dst, const void *src, size_t len, cudaStream_t st) {
    if (((uintptr_t)dst | (uintptr_t)src | len) & 7) return false;
    admit_copy_k<<<128, 256, 0, st>>>((uint2 *)dst, (const uint2 *)src, len / 8);
    return cudaGetLastError() == cudaSuccess;
}
