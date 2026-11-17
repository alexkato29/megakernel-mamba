#include <cstdio>
#include <cuda_runtime.h>

int main() {
    cudaDeviceProp p;
    cudaError_t err = cudaGetDeviceProperties(&p, 0);
    if (err != cudaSuccess) {
        printf("%s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("name: %s\n", p.name);
    printf("compute capability: %d.%d\n", p.major, p.minor);
    printf("SMs: %d\n", p.multiProcessorCount);
    printf("shared memory per SM: %zu bytes\n", p.sharedMemPerMultiprocessor);
    printf("shared memory per block, default: %zu bytes\n", p.sharedMemPerBlock);
    printf("shared memory per block, opt-in: %zu bytes\n", p.sharedMemPerBlockOptin);
    printf("registers per SM: %d\n", p.regsPerMultiprocessor);
    printf("max threads per SM: %d\n", p.maxThreadsPerMultiProcessor);
    printf("max blocks per SM: %d\n", p.maxBlocksPerMultiProcessor);
    printf("L2 cache: %d bytes\n", p.l2CacheSize);
    printf("global memory: %zu bytes\n", p.totalGlobalMem);
    printf("memory bus width: %d bits\n", p.memoryBusWidth);
    printf("core clock: %d kHz\n", p.clockRate);
    printf("memory clock: %d kHz\n", p.memoryClockRate);
    return 0;
}
