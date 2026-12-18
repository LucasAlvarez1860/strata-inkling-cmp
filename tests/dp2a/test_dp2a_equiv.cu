// Numerical-equivalence test for the STRATA_CMP_DP2A emulation of __dp4a.
//
// The emulation below MUST stay byte-identical to `itq_dp4a` in
// engine/src/inkling2/cuda/itq_kernels.cu (tests/dp2a/run.sh checks this by
// diffing the inline-asm lines, so the test cannot silently drift).
//
// Three implementations are compared on every input:
//   cpu : plain C++ reference (4 signed int8 products + c, int32 wrap-around)
//   hw  : __dp4a (hardware instruction; throttled on CMP cards but exact)
//   emu : prmt.b32 + dp2a.lo/hi emulation used by the fork
// Inputs: all combinations of boundary byte values (exhaustive) + pseudo-random
// words, with accumulators that include values near INT32 overflow.
//
// Exit code 0 only if there are zero mismatches.
// `--bench` additionally measures raw throughput of hw vs emu (CUDA cores).
//
// Build: nvcc -O3 -arch=sm_75 test_dp2a_equiv.cu -o test_dp2a_equiv

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) {                                                 \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),  \
                    __FILE__, __LINE__);                                         \
            return 2;                                                            \
        }                                                                        \
    } while (0)

__device__ __forceinline__ int emu_dp4a(int a, int b, int c) {
    int alo, ahi;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(alo) : "r"(a));
    asm("prmt.b32 %0, %1, 0, 0xb3a2;" : "=r"(ahi) : "r"(a));
    asm("dp2a.lo.s32.s32 %0, %1, %2, %0;" : "+r"(c) : "r"(alo), "r"(b));
    asm("dp2a.hi.s32.s32 %0, %1, %2, %0;" : "+r"(c) : "r"(ahi), "r"(b));
    return c;
}

static int cpu_dp4a(int a, int b, int c) {
    uint32_t acc = (uint32_t)c;
    for (int i = 0; i < 4; ++i) {
        int8_t x = (int8_t)((a >> (8 * i)) & 0xff);
        int8_t y = (int8_t)((b >> (8 * i)) & 0xff);
        acc += (uint32_t)((int32_t)x * (int32_t)y);
    }
    return (int)acc;
}

// Named kernels so cuobjdump -fun can inspect each instruction stream.
extern "C" __global__ void k_hw(const int *a, const int *b, const int *c, int *o, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) o[i] = __dp4a(a[i], b[i], c[i]);
}
extern "C" __global__ void k_emu(const int *a, const int *b, const int *c, int *o, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) o[i] = emu_dp4a(a[i], b[i], c[i]);
}

extern "C" __global__ void k_tp_hw(int *out, int iters) {
    int a = 0x01020304 + threadIdx.x, b = 0x04030201, c = 1, d = 2;
    for (int i = 0; i < iters; ++i) {
        c = __dp4a(a, b, c); d = __dp4a(b, c, d);
        a = __dp4a(c, d, a); b = __dp4a(d, a, b);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = a + b + c + d;
}
extern "C" __global__ void k_tp_emu(int *out, int iters) {
    int a = 0x01020304 + threadIdx.x, b = 0x04030201, c = 1, d = 2;
    for (int i = 0; i < iters; ++i) {
        c = emu_dp4a(a, b, c); d = emu_dp4a(b, c, d);
        a = emu_dp4a(c, d, a); b = emu_dp4a(d, a, b);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = a + b + c + d;
}

static uint32_t rng_state = 0x1234abcdu;
static uint32_t rnd() {  // xorshift32, deterministic
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

int main(int argc, char **argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--bench")) bench = true;

    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("device: %s (sm_%d%d)\n", p.name, p.major, p.minor);

    // ---- build inputs ----
    const uint8_t edge[] = {0x00, 0x01, 0x7f, 0x80, 0x81, 0xff};
    const int NE = sizeof(edge);
    const int accs[] = {0, -1, 0x7fffff00, (int)0x80000100};
    std::vector<int> A, B, C;
    // exhaustive: every byte lane takes every edge value for both operands
    // (6^4 words each => 1296 x 1296 pairs), times 4 accumulators
    std::vector<int> words;
    for (int i = 0; i < NE * NE * NE * NE; ++i) {
        int v = 0, t = i;
        for (int l = 0; l < 4; ++l) { v |= (int)edge[t % NE] << (8 * l); t /= NE; }
        words.push_back(v);
    }
    for (int wa : words)
        for (int wb : words)
            for (int c : accs) { A.push_back(wa); B.push_back(wb); C.push_back(c); }
    const size_t n_exh = A.size();
    const size_t n_rand = 2u * 1000 * 1000;
    for (size_t i = 0; i < n_rand; ++i) {
        A.push_back((int)rnd());
        B.push_back((int)rnd());
        C.push_back((i & 7) == 0 ? (int)(0x7fffff00u + (rnd() & 0x1ff)) : (int)rnd());
    }
    const size_t n = A.size();
    printf("inputs: %zu exhaustive-edge + %zu random = %zu\n", n_exh, n_rand, n);

    int *dA, *dB, *dC, *dH, *dE;
    CK(cudaMalloc(&dA, n * 4)); CK(cudaMalloc(&dB, n * 4)); CK(cudaMalloc(&dC, n * 4));
    CK(cudaMalloc(&dH, n * 4)); CK(cudaMalloc(&dE, n * 4));
    CK(cudaMemcpy(dA, A.data(), n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, B.data(), n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dC, C.data(), n * 4, cudaMemcpyHostToDevice));
    const int T = 256;
    const unsigned G = (unsigned)((n + T - 1) / T);
    k_hw<<<G, T>>>(dA, dB, dC, dH, n);
    k_emu<<<G, T>>>(dA, dB, dC, dE, n);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<int> H(n), E(n);
    CK(cudaMemcpy(H.data(), dH, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(E.data(), dE, n * 4, cudaMemcpyDeviceToHost));

    size_t bad_hw = 0, bad_emu = 0, bad_he = 0;
    for (size_t i = 0; i < n; ++i) {
        int ref = cpu_dp4a(A[i], B[i], C[i]);
        if (H[i] != ref) ++bad_hw;
        if (E[i] != ref) {
            if (bad_emu < 5)
                fprintf(stderr, "emu mismatch a=%08x b=%08x c=%08x ref=%08x emu=%08x\n",
                        (unsigned)A[i], (unsigned)B[i], (unsigned)C[i], (unsigned)ref, (unsigned)E[i]);
            ++bad_emu;
        }
        if (H[i] != E[i]) ++bad_he;
    }
    printf("mismatches: hw-vs-cpu=%zu  emu-vs-cpu=%zu  emu-vs-hw=%zu\n", bad_hw, bad_emu, bad_he);

    if (bench) {
        int *dO; CK(cudaMalloc(&dO, 64));
        cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
        const int blocks = p.multiProcessorCount * 16, threads = 256, iters = 100000;
        const double ops = (double)blocks * threads * iters * 4 /*dp4a per iter*/ * 8 /*ops per dp4a*/;
        float ms = 0;
        k_tp_hw<<<blocks, threads>>>(dO, 1000); CK(cudaDeviceSynchronize());  // warm-up
        cudaEventRecord(s); k_tp_hw<<<blocks, threads>>>(dO, iters); cudaEventRecord(e);
        CK(cudaEventSynchronize(e)); cudaEventElapsedTime(&ms, s, e);
        printf("throughput hw  __dp4a      : %.2f TOPS\n", ops / (ms * 1e9));
        k_tp_emu<<<blocks, threads>>>(dO, 1000); CK(cudaDeviceSynchronize());
        cudaEventRecord(s); k_tp_emu<<<blocks, threads>>>(dO, iters); cudaEventRecord(e);
        CK(cudaEventSynchronize(e)); cudaEventElapsedTime(&ms, s, e);
        printf("throughput emu prmt+dp2a   : %.2f TOPS\n", ops / (ms * 1e9));
    }

    if (bad_hw || bad_emu || bad_he) {
        printf("RESULT: FAIL\n");
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
