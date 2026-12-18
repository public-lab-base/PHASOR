#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

__global__ void dequant_gptq_k(__nv_bfloat162 *__restrict__ w, const uint32_t *__restrict__ q,
                               const __half *__restrict__ s, int in, int out, int tiles) {
    const int r = (int)(blockIdx.x % tiles) * 32 + (int)(threadIdx.x & 31);
    const int i = (int)(blockIdx.x / tiles) * 8 + (int)(threadIdx.x >> 5);
    if (r >= in / 8 || i >= out) return;
    const uint32_t v = q[r * out + i];
    const float sc = __half2float(s[(r >> 4) * out + i]);
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = (float)((int)((v >> (4 * j)) & 15) - 8) * sc;
    union { __nv_bfloat162 h[4]; uint4 u; } o;
#pragma unroll
    for (int j = 0; j < 4; ++j) o.h[j] = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
    ((uint4 *)w)[(size_t)i * (in / 8) + r] = o.u;
}
bool dequant_gptq_run(void *w, const void *q, const void *s, int in, int out, cudaStream_t st) {
    const int tiles = (in / 8 + 31) / 32;
    dequant_gptq_k<<<tiles * ((out + 7) / 8), 256, 0, st>>>((__nv_bfloat162 *)w, (const uint32_t *)q, (const __half *)s, in, out, tiles);
    return cudaGetLastError() == cudaSuccess;
}
