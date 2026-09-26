// Step 0: prove the toolchain works and record the numbers that drive tile sizing.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(x)                                                        \
    do {                                                                    \
        hipError_t e_ = (x);                                                \
        if (e_ != hipSuccess) {                                             \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,              \
                    hipGetErrorString(e_));                                 \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

__global__ void warp_probe(int *out) { out[threadIdx.x] = warpSize; }

int main() {
    int n = 0;
    HIP_CHECK(hipGetDeviceCount(&n));
    for (int i = 0; i < n; ++i) {
        hipDeviceProp_t p;
        HIP_CHECK(hipGetDeviceProperties(&p, i));
        int smem_optin = 0;
        HIP_CHECK(hipDeviceGetAttribute(
            &smem_optin, hipDeviceAttributeSharedMemPerBlockOptin, i));
        printf("[%d] %s (cc %d.%d)\n", i, p.name, p.major, p.minor);
        printf("    warpSize            %d\n", p.warpSize);
        printf("    SMs / CUs           %d\n", p.multiProcessorCount);
        printf("    smem per block      %zu KB (opt-in %d KB)\n",
               p.sharedMemPerBlock / 1024, smem_optin / 1024);
        printf("    regs per block      %d\n", p.regsPerBlock);
    }

    // End-to-end launch on device 0: device-side warpSize must match host.
    const int T = 64;
    int *d_out, h_out[T];
    HIP_CHECK(hipMalloc(&d_out, T * sizeof(int)));
    warp_probe<<<1, T>>>(d_out);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_out));
    printf("device-side warpSize  %d\n", h_out[0]);
    return 0;
}
