#include <cuda_runtime.h>
#include <cstdio>

#define CUDA_STEP(call) do { \
    std::printf("BEGIN %s\n", #call); \
    cudaError_t rc = (call); \
    std::printf("END %s %d %s\n", #call, (int)rc, cudaGetErrorString(rc)); \
    if (rc != cudaSuccess) return 2; \
} while (0)

int main() {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    int count=0, driver=0, runtime=0, integrated=-1;
    CUDA_STEP(cudaDriverGetVersion(&driver));
    CUDA_STEP(cudaRuntimeGetVersion(&runtime));
    std::printf("driver=%d runtime=%d\n",driver,runtime);
    CUDA_STEP(cudaGetDeviceCount(&count));
    if(count!=1) { std::printf("expected one GPU but saw %d\n",count); return 3; }
    CUDA_STEP(cudaDeviceGetAttribute(&integrated,cudaDevAttrIntegrated,0));
    CUDA_STEP(cudaSetDevice(0));
    size_t free_b=0,total_b=0;
    CUDA_STEP(cudaMemGetInfo(&free_b,&total_b));
    std::printf("free_bytes=%zu total_bytes=%zu integrated=%d\n", free_b,total_b,integrated);
    void *host=nullptr,*dev=nullptr;
    CUDA_STEP(cudaHostAlloc(&host,64,cudaHostAllocMapped));
    *static_cast<volatile unsigned long long*>(host)=0;
    CUDA_STEP(cudaHostGetDevicePointer(&dev,host,0));
    CUDA_STEP(cudaFreeHost(host));
    CUDA_STEP(cudaDeviceReset());
    std::printf("CUDA_PROBE_PASS\n");
    return 0;
}
