/*
 * High-performance CUDA/cuBLAS dense real DMRG core (1-site DMRG3S + 2-site DMRG)
 * for arbitrary real MPOs (bare or Clifford-conjugated Hamiltonians).
 *
 * Conventions (all row-major):
 *   A[s, l, r]           : (2, Dl, Dr), s=0 spin up (Z=+1), s=1 spin down (Z=-1)
 *   Theta[s1, s2, l, r]  : (2, 2, Dl, Dr)
 *   L[a, l', l]          : (wL, Dl, Dl)
 *   R[b, r', r]          : (wR, Dr, Dr)
 *   W_L2R[(b, s'), (a, s)] : (2*wR, 2*wL) where W[a, s', s, b]
 *   W_R2L[(a, s'), (b, s)] : (2*wL, 2*wR) where W[a, s', s, b]
 *
 * Lanczos Krylov basis runs completely on GPU in FP32 (IEEE-754 full precision,
 * CUBLAS_DEFAULT_MATH) with full two-pass Gram-Schmidt reorthogonalization and
 * FP64 host tridiagonal eigensolve (exact small k x k symmetric tridiagonal).
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#define CUSOLVER_CHECK(call) do {                                            \
    cusolverStatus_t st = (call);                                            \
    if (st != CUSOLVER_STATUS_SUCCESS) {                                     \
        fprintf(stderr, "cuSOLVER error %d at %s:%d\n",                      \
                (int)st, __FILE__, __LINE__);                                \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA error %s at %s:%d\n",                          \
                cudaGetErrorString(err), __FILE__, __LINE__);                \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t st = (call);                                              \
    if (st != CUBLAS_STATUS_SUCCESS) {                                       \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n",                        \
                (int)st, __FILE__, __LINE__);                                \
        exit(1);                                                             \
    }                                                                        \
} while (0)

// Sum V[b, idx] over b = 0..w-1 into out[idx]
__global__ void reduce_sum_channels_kernel(
    const float* __restrict__ V,
    float* __restrict__ out,
    int w,
    int n_elem
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elem) return;
    float acc = 0.0f;
    for (int b = 0; b < w; ++b) {
        acc += V[(size_t)b * n_elem + idx];
    }
    out[idx] = acc;
}

// Scatter U1_half[m, s1', idx] (layout wM x 2 x n_elem) into U1[s1', m, s2, idx] (layout 2 x wM x 2 x n_elem)
__global__ void scatter_u1_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int wM,
    int s2,
    int n_elem
) {
    size_t total = (size_t)wM * 2 * n_elem;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int idx = (int)(tid % n_elem);
    size_t rem = tid / n_elem;
    int s1p = (int)(rem & 1);
    int m = (int)(rem >> 1);
    // dst[s1p, m, s2, idx]
    size_t dst_idx = (((size_t)s1p * wM + m) * 2 + s2) * n_elem + idx;
    dst[dst_idx] = src[tid];
}

// Transpose (s1, s2, l, r) -> (s1, l, s2, r) for left-split Theta_mat of shape (2*Dl, 2*Dr)
__global__ void transpose_s1_s2_l_r_to_s1_l_s2_r(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int Dl,
    int Dr
) {
    size_t total = (size_t)4 * Dl * Dr;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int r = (int)(tid % Dr);
    size_t rem = tid / Dr;
    int l = (int)(rem % Dl);
    rem /= Dl;
    int s2 = (int)(rem & 1);
    int s1 = (int)(rem >> 1);
    // dst[(s1*Dl + l), (s2*Dr + r)]
    size_t dst_idx = ((size_t)(s1 * Dl + l)) * (2 * Dr) + (s2 * Dr + r);
    dst[dst_idx] = src[tid];
}

// Transpose (s, l, r) -> (l, s, r) for right-split A_matR of shape (Dl, 2*Dr)
__global__ void transpose_s_l_r_to_l_s_r(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int Dl,
    int Dr
) {
    size_t total = (size_t)2 * Dl * Dr;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int r = (int)(tid % Dr);
    size_t rem = tid / Dr;
    int l = (int)(rem % Dl);
    int s = (int)(rem / Dl);
    size_t dst_idx = ((size_t)l) * (2 * Dr) + (s * Dr + r);
    dst[dst_idx] = src[tid];
}

// Transpose U1[s1', m, s2, l', r] (for fixed m) -> P_L[(s1', l'), (s2, r)] of shape (2*Dl, 2*Dr)
__global__ void extract_u1_m_to_leftmat(
    const float* __restrict__ U1,
    float* __restrict__ P,
    int wM,
    int m,
    int Dl,
    int Dr
) {
    size_t total = (size_t)4 * Dl * Dr;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int r = (int)(tid % Dr);
    size_t rem = tid / Dr;
    int s2 = (int)(rem & 1);
    rem >>= 1;
    int l = (int)(rem % Dl);
    int s1p = (int)(rem / Dl);
    // src U1[s1p, m, s2, l, r]
    size_t src_idx = (((size_t)s1p * wM + m) * 2 + s2) * ((size_t)Dl * Dr) + (size_t)l * Dr + r;
    P[tid] = U1[src_idx];
}

// Cast float array to double array on GPU (for exact FP64 Gram matrix without FP32 squaring loss)
__global__ void float_to_double_kernel(
    const float* __restrict__ src,
    double* __restrict__ dst,
    size_t n_elem
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_elem) {
        dst[tid] = (double)src[tid];
    }
}

// Simple Jacobi eigensolver for small symmetric tridiagonal matrix (k <= 64) in FP64
static void solve_tridiag_f64(
    int k,
    const double* alpha,
    const double* beta,
    double& min_eval,
    std::vector<double>& min_evec
) {
    // Build dense k x k symmetric matrix and run cyclic Jacobi (k <= 64 -> < 0.05 ms!)
    std::vector<double> M(k * k, 0.0);
    std::vector<double> V(k * k, 0.0);
    for (int i = 0; i < k; ++i) {
        M[i * k + i] = alpha[i];
        V[i * k + i] = 1.0;
        if (i + 1 < k) {
            M[i * k + (i + 1)] = beta[i];
            M[(i + 1) * k + i] = beta[i];
        }
    }
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < k; ++p)
            for (int q = p + 1; q < k; ++q)
                off += M[p * k + q] * M[p * k + q];
        if (off < 1e-28) break;
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                double mpq = M[p * k + q];
                if (std::abs(mpq) < 1e-16) continue;
                double mpp = M[p * k + p];
                double mqq = M[q * k + q];
                double tau = (mqq - mpp) / (2.0 * mpq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                M[p * k + p] = mpp - t * mpq;
                M[q * k + q] = mqq + t * mpq;
                M[p * k + q] = M[q * k + p] = 0.0;
                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    double mrp = M[r * k + p];
                    double mrq = M[r * k + q];
                    M[r * k + p] = M[p * k + r] = c * mrp - s * mrq;
                    M[r * k + q] = M[q * k + r] = s * mrp + c * mrq;
                }
                for (int r = 0; r < k; ++r) {
                    double vrp = V[r * k + p];
                    double vrq = V[r * k + q];
                    V[r * k + p] = c * vrp - s * vrq;
                    V[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    int best = 0;
    min_eval = M[0];
    for (int i = 1; i < k; ++i) {
        if (M[i * k + i] < min_eval) {
            min_eval = M[i * k + i];
            best = i;
        }
    }
    min_evec.resize(k);
    for (int r = 0; r < k; ++r) min_evec[r] = V[r * k + best];
}

struct GpuDmrgCtx {
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    int max_D = 0;
    int max_W = 0;
    int max_krylov = 32;
    int allow_twosite = 1;

    float* d_L = nullptr;      // max_W * max_D * max_D
    float* d_R = nullptr;      // max_W * max_D * max_D
    float* d_W1_L2R = nullptr; // (2*max_W) * (2*max_W)
    float* d_W1_R2L = nullptr; // (2*max_W) * (2*max_W)
    float* d_W2_L2R = nullptr; // (2*max_W) * (2*max_W)
    float* d_W2_R2L = nullptr; // (2*max_W) * (2*max_W)

    float* d_bufT = nullptr;   // 2 * max_W * max_D * max_D
    float* d_bufU = nullptr;   // 2 * max_W * max_D * max_D
    float* d_bufV = nullptr;   // max_W * max_D * max_D
    float* d_U1 = nullptr;     // 4 * max_W * max_D * max_D (allocated if allow_twosite)

    float* d_Q = nullptr;      // 4 * max_D * max_D (general scratch for A, Theta, Q, P)
    float* d_G = nullptr;      // (2*max_D) * (2*max_D) (Gram matrix)
    float* d_K = nullptr;      // max_krylov * (4 or 2) * max_D * max_D
    float* d_w = nullptr;      // (4 or 2) * max_D * max_D (matvec output)

    float* d_evals = nullptr;  // 2 * max_D
    float* d_sywork = nullptr; // cusolverDnSsyevd workspace
    int* d_devinfo = nullptr;
    int sy_lwork = 0;

    // FP64 Gram + exact cusolverDnDsyevd + FP64 GEMM buffers (eliminates FP32 squaring/projection loss)
    double* d_Gd = nullptr;      // (2*max_D) * (2*max_D)
    double* d_wd = nullptr;      // (2*max_D) * (2*max_D)
    double* d_evalsd = nullptr;  // 2 * max_D
    double* d_syworkd = nullptr; // cusolverDnDsyevd workspace
    int sy_lworkd = 0;
};

static GpuDmrgCtx G_CTX;

// Apply 1-site H_eff: d_in (2, Dl, Dr) -> d_out (2, Dl, Dr)
static void apply_heff_1site_gpu(int wL, int wR, int Dl, int Dr, const float* d_in, float* d_out) {
    float one = 1.0f, zero = 0.0f;
    size_t n_lr = (size_t)Dl * Dr;
    // Step 1: T[a, s, l', r] = L[a] @ in[s]
    for (int s = 0; s < 2; ++s) {
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            Dr, Dl, Dl, &one,
            d_in + s * n_lr, Dr, 0,
            G_CTX.d_L, Dl, (long long)Dl * Dl,
            &zero,
            G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
            wL
        ));
    }
    // Step 2: U[(b, s'), (l', r)] = W1_L2R[(b, s'), (a, s)] @ T[(a, s), (l', r)]
    CUBLAS_CHECK(cublasSgemm(
        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        (int)n_lr, 2 * wR, 2 * wL, &one,
        G_CTX.d_bufT, (int)n_lr,
        G_CTX.d_W1_L2R, 2 * wL,
        &zero,
        G_CTX.d_bufU, (int)n_lr
    ));
    // Step 3: For each s', V[b] = U[b, s'] @ R[b]^T, then reduce over b -> out[s']
    int blocks = ((int)n_lr + 255) / 256;
    for (int sp = 0; sp < 2; ++sp) {
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            Dr, Dl, Dr, &one,
            G_CTX.d_R, Dr, (long long)Dr * Dr,
            G_CTX.d_bufU + sp * n_lr, Dr, (long long)(2 * n_lr),
            &zero,
            G_CTX.d_bufV, Dr, (long long)n_lr,
            wR
        ));
        reduce_sum_channels_kernel<<<blocks, 256>>>(G_CTX.d_bufV, d_out + sp * n_lr, wR, (int)n_lr);
    }
}

// Apply 2-site H_eff: d_in (2, 2, Dl, Dr) -> d_out (2, 2, Dl, Dr)
static void apply_heff_2site_gpu(int wL, int wM, int wR, int Dl, int Dr, const float* d_in, float* d_out) {
    float one = 1.0f, zero = 0.0f;
    size_t n_lr = (size_t)Dl * Dr;
    // Step 1 + 2a: for s2 = 0, 1: T[a, s1] = L[a] @ in[s1, s2]; U1_half[m, s1'] = W1_L2R @ T; scatter -> d_U1[s1', m, s2]
    for (int s2 = 0; s2 < 2; ++s2) {
        for (int s1 = 0; s1 < 2; ++s1) {
            const float* src = d_in + (size_t)(s1 * 2 + s2) * n_lr;
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                Dr, Dl, Dl, &one,
                src, Dr, 0,
                G_CTX.d_L, Dl, (long long)Dl * Dl,
                &zero,
                G_CTX.d_bufT + s1 * n_lr, Dr, (long long)(2 * n_lr),
                wL
            ));
        }
        CUBLAS_CHECK(cublasSgemm(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            (int)n_lr, 2 * wM, 2 * wL, &one,
            G_CTX.d_bufT, (int)n_lr,
            G_CTX.d_W1_L2R, 2 * wL,
            &zero,
            G_CTX.d_bufU, (int)n_lr
        ));
        size_t total = (size_t)wM * 2 * n_lr;
        int blocks = (int)((total + 255) / 256);
        scatter_u1_kernel<<<blocks, 256>>>(G_CTX.d_bufU, G_CTX.d_U1, wM, s2, (int)n_lr);
    }
    // Step 2b + 3: for s1' = 0, 1: U2[(b, s2')] = W2_L2R @ d_U1[s1', (m, s2)]; V[b] = U2[b, s2'] @ R[b]^T -> out[s1', s2']
    int red_blocks = ((int)n_lr + 255) / 256;
    for (int s1p = 0; s1p < 2; ++s1p) {
        const float* u1_slice = G_CTX.d_U1 + (size_t)s1p * (2 * wM * n_lr);
        CUBLAS_CHECK(cublasSgemm(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            (int)n_lr, 2 * wR, 2 * wM, &one,
            u1_slice, (int)n_lr,
            G_CTX.d_W2_L2R, 2 * wM,
            &zero,
            G_CTX.d_bufU, (int)n_lr
        ));
        for (int s2p = 0; s2p < 2; ++s2p) {
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Dr, Dl, Dr, &one,
                G_CTX.d_R, Dr, (long long)Dr * Dr,
                G_CTX.d_bufU + s2p * n_lr, Dr, (long long)(2 * n_lr),
                &zero,
                G_CTX.d_bufV, Dr, (long long)n_lr,
                wR
            ));
            reduce_sum_channels_kernel<<<red_blocks, 256>>>(
                G_CTX.d_bufV, d_out + (size_t)(s1p * 2 + s2p) * n_lr, wR, (int)n_lr
            );
        }
    }
}

static void run_lanczos_common(
    int n_elem,
    int max_iter,
    double tol,
    int is_twosite,
    int wL, int wM, int wR, int Dl, int Dr,
    float* host_vec_inout,
    double* out_E,
    int* out_iters
) {
    if (max_iter > G_CTX.max_krylov) max_iter = G_CTX.max_krylov;
    if (max_iter < 2) max_iter = 2;

    float* v0 = G_CTX.d_K;
    CUDA_CHECK(cudaMemcpy(v0, host_vec_inout, (size_t)n_elem * sizeof(float), cudaMemcpyHostToDevice));

    float nrm = 0.0f;
    CUBLAS_CHECK(cublasSnrm2(G_CTX.cublas, n_elem, v0, 1, &nrm));
    if (!(nrm > 1e-30f)) {
        // Fallback random unit vector
        std::vector<float> tmp(n_elem);
        for (int i = 0; i < n_elem; ++i) tmp[i] = ((i * 1103515245u + 12345u) & 0x7fffffff) / float(0x7fffffff) - 0.5f;
        CUDA_CHECK(cudaMemcpy(v0, tmp.data(), (size_t)n_elem * sizeof(float), cudaMemcpyHostToDevice));
        CUBLAS_CHECK(cublasSnrm2(G_CTX.cublas, n_elem, v0, 1, &nrm));
    }
    float inv = 1.0f / nrm;
    CUBLAS_CHECK(cublasSscal(G_CTX.cublas, n_elem, &inv, v0, 1));

    std::vector<double> alpha(max_iter, 0.0);
    std::vector<double> beta(max_iter, 0.0);
    std::vector<double> evec;
    double prev_eval = 1e30;
    double cur_eval = 0.0;
    int k_done = 0;

    for (int j = 0; j < max_iter; ++j) {
        float* vj = G_CTX.d_K + (size_t)j * n_elem;
        if (is_twosite) {
            apply_heff_2site_gpu(wL, wM, wR, Dl, Dr, vj, G_CTX.d_w);
        } else {
            apply_heff_1site_gpu(wL, wR, Dl, Dr, vj, G_CTX.d_w);
        }

        // a_j = <v_j | w>
        float aj_f = 0.0f;
        CUBLAS_CHECK(cublasSdot(G_CTX.cublas, n_elem, vj, 1, G_CTX.d_w, 1, &aj_f));
        alpha[j] = (double)aj_f;
        k_done = j + 1;

        // Full two-pass Classical Gram-Schmidt via device-side GEMV (zero host syncs!)
        // d_K has column-major shape (n_elem, j+1); use d_G (size >= 4*D^2 >= max_krylov) for d_c
        {
            float one_f = 1.0f, zero_f = 0.0f, neg_one_f = -1.0f;
            float* d_c = G_CTX.d_G;
            int ncols = j + 1;
            for (int pass = 0; pass < 2; ++pass) {
                // d_c(ncols) = V^T(ncols, n_elem) @ d_w(n_elem)
                CUBLAS_CHECK(cublasSgemv(
                    G_CTX.cublas, CUBLAS_OP_T,
                    n_elem, ncols, &one_f,
                    G_CTX.d_K, n_elem,
                    G_CTX.d_w, 1,
                    &zero_f,
                    d_c, 1
                ));
                // d_w(n_elem) -= V(n_elem, ncols) @ d_c(ncols)
                CUBLAS_CHECK(cublasSgemv(
                    G_CTX.cublas, CUBLAS_OP_N,
                    n_elem, ncols, &neg_one_f,
                    G_CTX.d_K, n_elem,
                    d_c, 1,
                    &one_f,
                    G_CTX.d_w, 1
                ));
            }
        }

        float bj_f = 0.0f;
        CUBLAS_CHECK(cublasSnrm2(G_CTX.cublas, n_elem, G_CTX.d_w, 1, &bj_f));
        beta[j] = (double)bj_f;

        // Check Ritz convergence
        solve_tridiag_f64(k_done, alpha.data(), beta.data(), cur_eval, evec);
        double res_est = std::abs(beta[j] * evec[k_done - 1]);
        if (j >= 1 && (res_est < tol || std::abs(cur_eval - prev_eval) < tol * 0.1)) {
            break;
        }
        prev_eval = cur_eval;
        if (bj_f < 1e-12f || j + 1 >= max_iter) {
            break;
        }
        float* vnext = G_CTX.d_K + (size_t)(j + 1) * n_elem;
        float inv_b = 1.0f / bj_f;
        CUDA_CHECK(cudaMemcpy(vnext, G_CTX.d_w, (size_t)n_elem * sizeof(float), cudaMemcpyDeviceToDevice));
        CUBLAS_CHECK(cublasSscal(G_CTX.cublas, n_elem, &inv_b, vnext, 1));
    }

    // Reconstruct ground state vector in d_w = sum_{i=0}^{k_done-1} evec[i] * v_i
    // Use single GEMV: d_w(n_elem) = d_K^T(n_elem, k_done) @ c(k_done)
    // Remember d_K is row-major (k_done, n_elem) -> column-major (n_elem, k_done)!
    std::vector<float> c_f32(k_done);
    for (int i = 0; i < k_done; ++i) c_f32[i] = (float)evec[i];
    // Store small c_f32 at start of d_G (always large enough)
    CUDA_CHECK(cudaMemcpy(G_CTX.d_G, c_f32.data(), (size_t)k_done * sizeof(float), cudaMemcpyHostToDevice));
    float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasSgemv(
        G_CTX.cublas, CUBLAS_OP_N,
        n_elem, k_done, &one,
        G_CTX.d_K, n_elem,
        G_CTX.d_G, 1,
        &zero,
        G_CTX.d_w, 1
    ));
    // Re-normalize
    CUBLAS_CHECK(cublasSnrm2(G_CTX.cublas, n_elem, G_CTX.d_w, 1, &nrm));
    if (nrm > 1e-30f) {
        inv = 1.0f / nrm;
        CUBLAS_CHECK(cublasSscal(G_CTX.cublas, n_elem, &inv, G_CTX.d_w, 1));
    }
    CUDA_CHECK(cudaMemcpy(host_vec_inout, G_CTX.d_w, (size_t)n_elem * sizeof(float), cudaMemcpyDeviceToHost));
    *out_E = cur_eval;
    *out_iters = k_done;
}

extern "C" {

void dmrg_free() {
    auto freep = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freed = [](double*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(G_CTX.d_L);
    freep(G_CTX.d_R);
    freep(G_CTX.d_W1_L2R);
    freep(G_CTX.d_W1_R2L);
    freep(G_CTX.d_W2_L2R);
    freep(G_CTX.d_W2_R2L);
    freep(G_CTX.d_bufT);
    freep(G_CTX.d_bufU);
    freep(G_CTX.d_bufV);
    freep(G_CTX.d_U1);
    freep(G_CTX.d_Q);
    freep(G_CTX.d_G);
    freep(G_CTX.d_K);
    freep(G_CTX.d_w);
    freep(G_CTX.d_evals);
    freep(G_CTX.d_sywork);
    freed(G_CTX.d_Gd);
    freed(G_CTX.d_wd);
    freed(G_CTX.d_evalsd);
    freed(G_CTX.d_syworkd);
    if (G_CTX.d_devinfo) { cudaFree(G_CTX.d_devinfo); G_CTX.d_devinfo = nullptr; }
    if (G_CTX.cusolver) {
        cusolverDnDestroy(G_CTX.cusolver);
        G_CTX.cusolver = nullptr;
    }
    if (G_CTX.cublas) {
        cublasDestroy(G_CTX.cublas);
        G_CTX.cublas = nullptr;
    }
    G_CTX.max_D = 0;
    G_CTX.max_W = 0;
    G_CTX.sy_lwork = 0;
    G_CTX.sy_lworkd = 0;
}

void dmrg_init(int max_D, int max_W, int max_krylov, int allow_twosite, int use_tf32) {
    dmrg_free();
    G_CTX.max_D = max_D;
    G_CTX.max_W = max_W;
    G_CTX.max_krylov = max_krylov;
    G_CTX.allow_twosite = allow_twosite;

    CUBLAS_CHECK(cublasCreate(&G_CTX.cublas));
    CUBLAS_CHECK(cublasSetMathMode(
        G_CTX.cublas,
        use_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH
    ));
    CUSOLVER_CHECK(cusolverDnCreate(&G_CTX.cusolver));

    size_t D2 = (size_t)max_D * max_D;
    size_t W2 = (size_t)(2 * max_W) * (2 * max_W);
    size_t vec_mult = allow_twosite ? 4 : 2;

    CUDA_CHECK(cudaMalloc(&G_CTX.d_L, (size_t)max_W * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_R, (size_t)max_W * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_W1_L2R, W2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_W1_R2L, W2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_W2_L2R, W2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_W2_R2L, W2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_bufT, 2 * (size_t)max_W * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_bufU, 2 * (size_t)max_W * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_bufV, (size_t)max_W * D2 * sizeof(float)));
    if (allow_twosite) {
        CUDA_CHECK(cudaMalloc(&G_CTX.d_U1, 4 * (size_t)max_W * D2 * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&G_CTX.d_Q, 4 * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_G, 4 * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_K, (size_t)max_krylov * vec_mult * D2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_w, vec_mult * D2 * sizeof(float)));

    int max_n = 2 * max_D;
    CUDA_CHECK(cudaMalloc(&G_CTX.d_evals, (size_t)max_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_devinfo, sizeof(int)));
    CUSOLVER_CHECK(cusolverDnSsyevd_bufferSize(
        G_CTX.cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        max_n, G_CTX.d_G, max_n, G_CTX.d_evals, &G_CTX.sy_lwork
    ));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_sywork, (size_t)G_CTX.sy_lwork * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&G_CTX.d_Gd, 4 * D2 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_wd, 4 * D2 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_evalsd, (size_t)max_n * sizeof(double)));
    CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
        G_CTX.cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        max_n, G_CTX.d_Gd, max_n, G_CTX.d_evalsd, &G_CTX.sy_lworkd
    ));
    CUDA_CHECK(cudaMalloc(&G_CTX.d_syworkd, (size_t)G_CTX.sy_lworkd * sizeof(double)));
}

void dmrg_load_L(int wL, int Dl, const float* host_L) {
    CUDA_CHECK(cudaMemcpy(G_CTX.d_L, host_L, (size_t)wL * Dl * Dl * sizeof(float), cudaMemcpyHostToDevice));
}

void dmrg_load_R(int wR, int Dr, const float* host_R) {
    CUDA_CHECK(cudaMemcpy(G_CTX.d_R, host_R, (size_t)wR * Dr * Dr * sizeof(float), cudaMemcpyHostToDevice));
}

void dmrg_load_W1(int wL, int wR, const float* host_W_L2R, const float* host_W_R2L) {
    size_t sz = (size_t)(2 * wL) * (2 * wR) * sizeof(float);
    CUDA_CHECK(cudaMemcpy(G_CTX.d_W1_L2R, host_W_L2R, sz, cudaMemcpyHostToDevice));
    if (host_W_R2L) {
        CUDA_CHECK(cudaMemcpy(G_CTX.d_W1_R2L, host_W_R2L, sz, cudaMemcpyHostToDevice));
    }
}

void dmrg_load_W2(int wM, int wR, const float* host_W2_L2R, const float* host_W2_R2L) {
    size_t sz = (size_t)(2 * wM) * (2 * wR) * sizeof(float);
    CUDA_CHECK(cudaMemcpy(G_CTX.d_W2_L2R, host_W2_L2R, sz, cudaMemcpyHostToDevice));
    if (host_W2_R2L) {
        CUDA_CHECK(cudaMemcpy(G_CTX.d_W2_R2L, host_W2_R2L, sz, cudaMemcpyHostToDevice));
    }
}

void dmrg_lanczos_1site(
    int wL, int wR, int Dl, int Dr,
    int max_iter, double tol,
    float* host_A_inout, double* out_E, int* out_iters
) {
    run_lanczos_common(2 * Dl * Dr, max_iter, tol, 0, wL, 0, wR, Dl, Dr, host_A_inout, out_E, out_iters);
}

void dmrg_lanczos_2site(
    int wL, int wM, int wR, int Dl, int Dr,
    int max_iter, double tol,
    float* host_Theta_inout, double* out_E, int* out_iters
) {
    run_lanczos_common(4 * Dl * Dr, max_iter, tol, 1, wL, wM, wR, Dl, Dr, host_Theta_inout, out_E, out_iters);
}

// Compute L_new[b, r', r] (wR x Dr x Dr) from loaded d_L, d_W1_L2R and host Q[s, l, r] (2, Dl, Dr)
void dmrg_update_L(int wL, int wR, int Dl, int Dr, const float* host_Q, float* host_Lnew) {
    float one = 1.0f, zero = 0.0f;
    size_t n_lr = (size_t)Dl * Dr;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_Q, 2 * n_lr * sizeof(float), cudaMemcpyHostToDevice));
    for (int s = 0; s < 2; ++s) {
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            Dr, Dl, Dl, &one,
            G_CTX.d_Q + s * n_lr, Dr, 0,
            G_CTX.d_L, Dl, (long long)Dl * Dl,
            &zero,
            G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
            wL
        ));
    }
    CUBLAS_CHECK(cublasSgemm(
        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        (int)n_lr, 2 * wR, 2 * wL, &one,
        G_CTX.d_bufT, (int)n_lr,
        G_CTX.d_W1_L2R, 2 * wL,
        &zero,
        G_CTX.d_bufU, (int)n_lr
    ));
    // L_new[b](Dr, Dr) = Q^T(Dr, 2*Dl) @ U[b](2*Dl, Dr)
    // Row-major A^T @ B: cublas(OP_N, OP_T, N=Dr, M=Dr, K=2*Dl, B=U[b], ldb=Dr, A=Q, lda=Dr, C=Lnew[b], ldc=Dr)
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        Dr, Dr, 2 * Dl, &one,
        G_CTX.d_bufU, Dr, (long long)(2 * n_lr),
        G_CTX.d_Q, Dr, 0,
        &zero,
        G_CTX.d_bufV, Dr, (long long)Dr * Dr,
        wR
    ));
    CUDA_CHECK(cudaMemcpy(host_Lnew, G_CTX.d_bufV, (size_t)wR * Dr * Dr * sizeof(float), cudaMemcpyDeviceToHost));
}

// Compute R_new[a, l', l] (wL x Dl x Dl) from loaded d_R, d_W1_R2L and host Q[s, l, r] (2, Dl, Dr)
void dmrg_update_R(int wL, int wR, int Dl, int Dr, const float* host_Q, float* host_Rnew) {
    float one = 1.0f, zero = 0.0f;
    size_t n_lr = (size_t)Dl * Dr;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_Q, 2 * n_lr * sizeof(float), cudaMemcpyHostToDevice));
    // T[b, s](Dl, Dr) = Q[s](Dl, Dr) @ R[b]^T(Dr, Dr)
    for (int s = 0; s < 2; ++s) {
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            Dr, Dl, Dr, &one,
            G_CTX.d_R, Dr, (long long)Dr * Dr,
            G_CTX.d_Q + s * n_lr, Dr, 0,
            &zero,
            G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
            wR
        ));
    }
    // U[(a, s'), (l, r')] = W1_R2L[(a, s'), (b, s)] @ T[(b, s), (l, r')]
    CUBLAS_CHECK(cublasSgemm(
        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        (int)n_lr, 2 * wL, 2 * wR, &one,
        G_CTX.d_bufT, (int)n_lr,
        G_CTX.d_W1_R2L, 2 * wR,
        &zero,
        G_CTX.d_bufU, (int)n_lr
    ));
    // R_new[a](Dl, Dl) = sum_{s'=0,1} Q[s'](Dl, Dr) @ U[a, s']^T(Dr, Dl)
    for (int sp = 0; sp < 2; ++sp) {
        float beta = (sp == 0) ? 0.0f : 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            Dl, Dl, Dr, &one,
            G_CTX.d_bufU + sp * n_lr, Dr, (long long)(2 * n_lr),
            G_CTX.d_Q + sp * n_lr, Dr, 0,
            &beta,
            G_CTX.d_bufV, Dl, (long long)Dl * Dl,
            wL
        ));
    }
    CUDA_CHECK(cudaMemcpy(host_Rnew, G_CTX.d_bufV, (size_t)wL * Dl * Dl * sizeof(float), cudaMemcpyDeviceToHost));
}

/*
 * 1-site White / DMRG3S density-matrix Gram matrix:
 *   side == 0 (moving right, splitting left index (s, l) of size 2*Dl):
 *     G(2*Dl, 2*Dl) = A_mat @ A_mat^T + alpha * sum_{b=0}^{wR-1} U_L[b] @ U_L[b]^T
 *   side == 1 (moving left, splitting right index (s, r) of size 2*Dr):
 *     G(2*Dr, 2*Dr) = A_matR^T @ A_matR + alpha * sum_{a=0}^{wL-1} U_R_mat[a]^T @ U_R_mat[a]
 * Uses currently loaded d_L, d_W1_L2R (for side==0) or d_R, d_W1_R2L (for side==1).
 */
void dmrg_gram_1site(
    int wL, int wR, int Dl, int Dr,
    int side, float alpha_noise,
    const float* host_A, float* host_G_out
) {
    float one = 1.0f, zero = 0.0f;
    size_t n_lr = (size_t)Dl * Dr;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_A, 2 * n_lr * sizeof(float), cudaMemcpyHostToDevice));

    if (side == 0) {
        int dim = 2 * Dl;
        // G = Q(2*Dl, Dr) @ Q^T(Dr, 2*Dl)
        CUBLAS_CHECK(cublasSgemm(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            dim, dim, Dr, &one,
            G_CTX.d_Q, Dr, G_CTX.d_Q, Dr,
            &zero, G_CTX.d_G, dim
        ));
        if (alpha_noise > 0.0f) {
            for (int s = 0; s < 2; ++s) {
                CUBLAS_CHECK(cublasSgemmStridedBatched(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    Dr, Dl, Dl, &one,
                    G_CTX.d_Q + s * n_lr, Dr, 0,
                    G_CTX.d_L, Dl, (long long)Dl * Dl,
                    &zero,
                    G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
                    wL
                ));
            }
            CUBLAS_CHECK(cublasSgemm(
                G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int)n_lr, 2 * wR, 2 * wL, &one,
                G_CTX.d_bufT, (int)n_lr,
                G_CTX.d_W1_L2R, 2 * wL,
                &zero,
                G_CTX.d_bufU, (int)n_lr
            ));
            // Accumulate alpha * sum_{b=2}^{wR-1} U[b](2*Dl, Dr) @ U[b]^T(Dr, 2*Dl)
            // Exclude channel 0 (identity) and channel 1 (accumulated H_L, norm ~ O(N))!
            int b_start = (wR > 2) ? 2 : 0;
            for (int b = b_start; b < wR; ++b) {
                const float* ub = G_CTX.d_bufU + (size_t)b * (2 * n_lr);
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    dim, dim, Dr, &alpha_noise,
                    ub, Dr, ub, Dr,
                    &one, G_CTX.d_G, dim
                ));
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_G, (size_t)dim * dim * sizeof(float), cudaMemcpyDeviceToHost));
        }
    } else {
        int dim = 2 * Dr;
        // Transpose A[s, l, r] -> A_R[l, s, r] of shape (Dl, 2*Dr) into d_w
        int blocks = (int)((2 * n_lr + 255) / 256);
        transpose_s_l_r_to_l_s_r<<<blocks, 256>>>(G_CTX.d_Q, G_CTX.d_w, Dl, Dr);
        // G = A_R^T(2*Dr, Dl) @ A_R(Dl, 2*Dr)
        CUBLAS_CHECK(cublasSgemm(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            dim, dim, Dl, &one,
            G_CTX.d_w, dim, G_CTX.d_w, dim,
            &zero, G_CTX.d_G, dim
        ));
        if (alpha_noise > 0.0f) {
            for (int s = 0; s < 2; ++s) {
                CUBLAS_CHECK(cublasSgemmStridedBatched(
                    G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    Dr, Dl, Dr, &one,
                    G_CTX.d_R, Dr, (long long)Dr * Dr,
                    G_CTX.d_Q + s * n_lr, Dr, 0,
                    &zero,
                    G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
                    wR
                ));
            }
            CUBLAS_CHECK(cublasSgemm(
                G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int)n_lr, 2 * wL, 2 * wR, &one,
                G_CTX.d_bufT, (int)n_lr,
                G_CTX.d_W1_R2L, 2 * wR,
                &zero,
                G_CTX.d_bufU, (int)n_lr
            ));
            int a_start = (wL > 2) ? 2 : 0;
            for (int a = a_start; a < wL; ++a) {
                const float* ua = G_CTX.d_bufU + (size_t)a * (2 * n_lr);
                transpose_s_l_r_to_l_s_r<<<blocks, 256>>>(ua, G_CTX.d_w, Dl, Dr);
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    dim, dim, Dl, &alpha_noise,
                    G_CTX.d_w, dim, G_CTX.d_w, dim,
                    &one, G_CTX.d_G, dim
                ));
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_G, (size_t)dim * dim * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
}

/*
 * 2-site density-matrix Gram matrix with optional White perturbative noise:
 *   side == 0 (moving right): G_L(2*Dl, 2*Dl) = Theta_L @ Theta_L^T + alpha * sum_m P_m @ P_m^T
 *   side == 1 (moving left):  G_R(2*Dr, 2*Dr) = Theta_L^T @ Theta_L + alpha * sum_m Q_m^T @ Q_m
 */
void dmrg_gram_2site(
    int wL, int wM, int wR, int Dl, int Dr,
    int side, float alpha_noise,
    const float* host_Theta, float* host_G_out
) {
    float one = 1.0f, zero = 0.0f;
    size_t n_lr = (size_t)Dl * Dr;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_Theta, 4 * n_lr * sizeof(float), cudaMemcpyHostToDevice));
    int blocks4 = (int)((4 * n_lr + 255) / 256);
    // d_w holds Theta_mat[(s1, l), (s2, r)] of shape (2*Dl, 2*Dr)
    transpose_s1_s2_l_r_to_s1_l_s2_r<<<blocks4, 256>>>(G_CTX.d_Q, G_CTX.d_w, Dl, Dr);

    if (side == 0) {
        int dim = 2 * Dl;
        int K = 2 * Dr;
        CUBLAS_CHECK(cublasSgemm(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            dim, dim, K, &one,
            G_CTX.d_w, K, G_CTX.d_w, K,
            &zero, G_CTX.d_G, dim
        ));
        if (alpha_noise > 0.0f) {
            // Compute d_U1[s1', m, s2, l', r] using d_L and d_W1_L2R
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int s1 = 0; s1 < 2; ++s1) {
                    const float* src = G_CTX.d_Q + (size_t)(s1 * 2 + s2) * n_lr;
                    CUBLAS_CHECK(cublasSgemmStridedBatched(
                        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        Dr, Dl, Dl, &one,
                        src, Dr, 0,
                        G_CTX.d_L, Dl, (long long)Dl * Dl,
                        &zero,
                        G_CTX.d_bufT + s1 * n_lr, Dr, (long long)(2 * n_lr),
                        wL
                    ));
                }
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)n_lr, 2 * wM, 2 * wL, &one,
                    G_CTX.d_bufT, (int)n_lr,
                    G_CTX.d_W1_L2R, 2 * wL,
                    &zero,
                    G_CTX.d_bufU, (int)n_lr
                ));
                size_t total = (size_t)wM * 2 * n_lr;
                int blocks = (int)((total + 255) / 256);
                scatter_u1_kernel<<<blocks, 256>>>(G_CTX.d_bufU, G_CTX.d_U1, wM, s2, (int)n_lr);
            }
            int m_start = (wM > 2) ? 2 : 0;
            for (int m = m_start; m < wM; ++m) {
                extract_u1_m_to_leftmat<<<blocks4, 256>>>(G_CTX.d_U1, G_CTX.d_w, wM, m, Dl, Dr);
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    dim, dim, K, &alpha_noise,
                    G_CTX.d_w, K, G_CTX.d_w, K,
                    &one, G_CTX.d_G, dim
                ));
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_G, (size_t)dim * dim * sizeof(float), cudaMemcpyDeviceToHost));
        }
    } else {
        int dim = 2 * Dr;
        int K = 2 * Dl;
        CUBLAS_CHECK(cublasSgemm(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            dim, dim, K, &one,
            G_CTX.d_w, dim, G_CTX.d_w, dim,
            &zero, G_CTX.d_G, dim
        ));
        if (alpha_noise > 0.0f) {
            // Compute right-perturbed tensor using d_R and d_W2_R2L for each s1 = 0, 1
            for (int s1 = 0; s1 < 2; ++s1) {
                for (int s2 = 0; s2 < 2; ++s2) {
                    const float* src = G_CTX.d_Q + (size_t)(s1 * 2 + s2) * n_lr;
                    CUBLAS_CHECK(cublasSgemmStridedBatched(
                        G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        Dr, Dl, Dr, &one,
                        G_CTX.d_R, Dr, (long long)Dr * Dr,
                        src, Dr, 0,
                        &zero,
                        G_CTX.d_bufT + s2 * n_lr, Dr, (long long)(2 * n_lr),
                        wR
                    ));
                }
                // U_R[(m, s2'), (l, r')] = W2_R2L[(m, s2'), (b, s2)] @ T[(b, s2), (l, r')]
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)n_lr, 2 * wM, 2 * wR, &one,
                    G_CTX.d_bufT, (int)n_lr,
                    G_CTX.d_W2_R2L, 2 * wR,
                    &zero,
                    G_CTX.d_bufU, (int)n_lr
                ));
                // Notice d_bufU[m, s2', l, r'] has layout (wM, 2, Dl, Dr); scatter into d_U1[s1, m, s2', l, r']?
                // Even simpler: for each m, transpose (s2', l, r') -> (l, s2', r') of shape (Dl, 2*Dr) and accumulate!
                int blocks2 = (int)((2 * n_lr + 255) / 256);
                int m_start = (wM > 2) ? 2 : 0;
                for (int m = m_start; m < wM; ++m) {
                    const float* um = G_CTX.d_bufU + (size_t)m * (2 * n_lr);
                    transpose_s_l_r_to_l_s_r<<<blocks2, 256>>>(um, G_CTX.d_w, Dl, Dr);
                    CUBLAS_CHECK(cublasSgemm(
                        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        dim, dim, Dl, &alpha_noise,
                        G_CTX.d_w, dim, G_CTX.d_w, dim,
                        &one, G_CTX.d_G, dim
                    ));
                }
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_G, (size_t)dim * dim * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
}

/*
 * Diagonalize symmetric n x n matrix already stored in G_CTX.d_G on GPU using cusolverDnSsyevd.
 * Outputs:
 *   host_evals_asc : n eigenvalues in ascending order
 *   host_Ut_top    : (k_top, n) row-major matrix whose rows are the top k_top eigenvectors (columns n-k_top..n-1)
 * Returns 0 on success, nonzero devinfo on failure.
 */
int dmrg_eigh_device_G(int n, int k_top, float* host_evals_asc, float* host_Ut_top) {
    CUSOLVER_CHECK(cusolverDnSsyevd(
        G_CTX.cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        n, G_CTX.d_G, n, G_CTX.d_evals, G_CTX.d_sywork, G_CTX.sy_lwork, G_CTX.d_devinfo
    ));
    int info = 0;
    CUDA_CHECK(cudaMemcpy(&info, G_CTX.d_devinfo, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return info;
    CUDA_CHECK(cudaMemcpy(host_evals_asc, G_CTX.d_evals, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    if (k_top > 0 && host_Ut_top) {
        size_t offset = (size_t)(n - k_top) * n;
        CUDA_CHECK(cudaMemcpy(host_Ut_top, G_CTX.d_G + offset, (size_t)k_top * n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return 0;
}

/*
 * Fast GPU row-major GEMM: C(M, N) = opA(A) @ opB(B), reusing d_Q, d_w, d_G scratch buffers
 * (each has capacity >= 4 * max_D * max_D floats).
 * transA == 0: A is (M, K); transA == 1: A is (K, M).
 * transB == 0: B is (K, N); transB == 1: B is (N, K).
 */
void dmrg_gemm_f32(
    int M, int N, int K,
    int transA, int transB,
    const float* host_A, const float* host_B, float* host_C
) {
    size_t szA = (size_t)M * K;
    size_t szB = (size_t)K * N;
    size_t szC = (size_t)M * N;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_A, szA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G_CTX.d_w, host_B, szB * sizeof(float), cudaMemcpyHostToDevice));
    float one = 1.0f, zero = 0.0f;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = transA ? M : K;
    int ldb = transB ? K : N;
    // Row-major C(M,N) = opA(A) @ opB(B)  <=>  Col-major C^T(N,M) = opB(B)^T @ opA(A)^T
    CUBLAS_CHECK(cublasSgemm(
        G_CTX.cublas, opB, opA,
        N, M, K, &one,
        G_CTX.d_w, ldb,
        G_CTX.d_Q, lda,
        &zero,
        G_CTX.d_G, N
    ));
    CUDA_CHECK(cudaMemcpy(host_C, G_CTX.d_G, szC * sizeof(float), cudaMemcpyDeviceToHost));
}

/*
 * Exact FP64 GPU row-major GEMM: C(M, N) = opA(A) @ opB(B), reusing d_Gd, d_wd, and (double*)d_bufT
 * (zero extra VRAM; caller guarantees max(M*K, K*N, M*N) <= 4*max_D^2 and max_W >= 4).
 */
void dmrg_gemm_f64(
    int M, int N, int K,
    int transA, int transB,
    const double* host_A, const double* host_B, double* host_C
) {
    size_t szA = (size_t)M * K;
    size_t szB = (size_t)K * N;
    size_t szC = (size_t)M * N;
    double* d_C = reinterpret_cast<double*>(G_CTX.d_bufT);
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Gd, host_A, szA * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G_CTX.d_wd, host_B, szB * sizeof(double), cudaMemcpyHostToDevice));
    double one = 1.0, zero = 0.0;
    cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = transA ? M : K;
    int ldb = transB ? K : N;
    CUBLAS_CHECK(cublasDgemm(
        G_CTX.cublas, opB, opA,
        N, M, K, &one,
        G_CTX.d_wd, ldb,
        G_CTX.d_Gd, lda,
        &zero,
        d_C, N
    ));
    CUDA_CHECK(cudaMemcpy(host_C, d_C, szC * sizeof(double), cudaMemcpyDeviceToHost));
}

/*
 * Exact FP64 2-site Gram matrix into G_CTX.d_Gd (avoids FP32 squaring floor at p_i ~ 1e-8!).
 * Uses host_Theta (float32, promoted to float64 before squaring) + optional White noise.
 */
void dmrg_gram_2site_f64(
    int wL, int wM, int wR, int Dl, int Dr,
    int side, double alpha_noise,
    const float* host_Theta, double* host_G_out
) {
    float one_f = 1.0f, zero_f = 0.0f;
    double one_d = 1.0, zero_d = 0.0;
    size_t n_lr = (size_t)Dl * Dr;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_Theta, 4 * n_lr * sizeof(float), cudaMemcpyHostToDevice));
    int blocks4 = (int)((4 * n_lr + 255) / 256);
    transpose_s1_s2_l_r_to_s1_l_s2_r<<<blocks4, 256>>>(G_CTX.d_Q, G_CTX.d_w, Dl, Dr);
    float_to_double_kernel<<<blocks4, 256>>>(G_CTX.d_w, G_CTX.d_wd, 4 * n_lr);

    if (side == 0) {
        int dim = 2 * Dl;
        int K = 2 * Dr;
        CUBLAS_CHECK(cublasDgemm(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            dim, dim, K, &one_d,
            G_CTX.d_wd, K, G_CTX.d_wd, K,
            &zero_d, G_CTX.d_Gd, dim
        ));
        if (alpha_noise > 0.0) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int s1 = 0; s1 < 2; ++s1) {
                    const float* src = G_CTX.d_Q + (size_t)(s1 * 2 + s2) * n_lr;
                    CUBLAS_CHECK(cublasSgemmStridedBatched(
                        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        Dr, Dl, Dl, &one_f,
                        src, Dr, 0,
                        G_CTX.d_L, Dl, (long long)Dl * Dl,
                        &zero_f,
                        G_CTX.d_bufT + s1 * n_lr, Dr, (long long)(2 * n_lr),
                        wL
                    ));
                }
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)n_lr, 2 * wM, 2 * wL, &one_f,
                    G_CTX.d_bufT, (int)n_lr,
                    G_CTX.d_W1_L2R, 2 * wL,
                    &zero_f,
                    G_CTX.d_bufU, (int)n_lr
                ));
                size_t total = (size_t)wM * 2 * n_lr;
                int blocks = (int)((total + 255) / 256);
                scatter_u1_kernel<<<blocks, 256>>>(G_CTX.d_bufU, G_CTX.d_U1, wM, s2, (int)n_lr);
            }
            int m_start = (wM > 2) ? 2 : 0;
            for (int m = m_start; m < wM; ++m) {
                extract_u1_m_to_leftmat<<<blocks4, 256>>>(G_CTX.d_U1, G_CTX.d_w, wM, m, Dl, Dr);
                float_to_double_kernel<<<blocks4, 256>>>(G_CTX.d_w, G_CTX.d_wd, 4 * n_lr);
                CUBLAS_CHECK(cublasDgemm(
                    G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    dim, dim, K, &alpha_noise,
                    G_CTX.d_wd, K, G_CTX.d_wd, K,
                    &one_d, G_CTX.d_Gd, dim
                ));
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_Gd, (size_t)dim * dim * sizeof(double), cudaMemcpyDeviceToHost));
        }
    } else {
        int dim = 2 * Dr;
        int K = 2 * Dl;
        CUBLAS_CHECK(cublasDgemm(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            dim, dim, K, &one_d,
            G_CTX.d_wd, dim, G_CTX.d_wd, dim,
            &zero_d, G_CTX.d_Gd, dim
        ));
        if (alpha_noise > 0.0) {
            for (int s1 = 0; s1 < 2; ++s1) {
                for (int s2 = 0; s2 < 2; ++s2) {
                    const float* src = G_CTX.d_Q + (size_t)(s1 * 2 + s2) * n_lr;
                    CUBLAS_CHECK(cublasSgemmStridedBatched(
                        G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        Dr, Dl, Dr, &one_f,
                        G_CTX.d_R, Dr, (long long)Dr * Dr,
                        src, Dr, 0,
                        &zero_f,
                        G_CTX.d_bufT + s2 * n_lr, Dr, (long long)(2 * n_lr),
                        wR
                    ));
                }
                CUBLAS_CHECK(cublasSgemm(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)n_lr, 2 * wM, 2 * wR, &one_f,
                    G_CTX.d_bufT, (int)n_lr,
                    G_CTX.d_W2_R2L, 2 * wR,
                    &zero_f,
                    G_CTX.d_bufU, (int)n_lr
                ));
                int blocks2 = (int)((2 * n_lr + 255) / 256);
                int m_start = (wM > 2) ? 2 : 0;
                for (int m = m_start; m < wM; ++m) {
                    const float* um = G_CTX.d_bufU + (size_t)m * (2 * n_lr);
                    transpose_s_l_r_to_l_s_r<<<blocks2, 256>>>(um, G_CTX.d_w, Dl, Dr);
                    float_to_double_kernel<<<blocks2, 256>>>(G_CTX.d_w, G_CTX.d_wd, 2 * n_lr);
                    CUBLAS_CHECK(cublasDgemm(
                        G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        dim, dim, Dl, &alpha_noise,
                        G_CTX.d_wd, dim, G_CTX.d_wd, dim,
                        &one_d, G_CTX.d_Gd, dim
                    ));
                }
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_Gd, (size_t)dim * dim * sizeof(double), cudaMemcpyDeviceToHost));
        }
    }
}

/* Exact FP64 1-site Gram matrix into G_CTX.d_Gd. */
void dmrg_gram_1site_f64(
    int wL, int wR, int Dl, int Dr,
    int side, double alpha_noise,
    const float* host_A, double* host_G_out
) {
    float one_f = 1.0f, zero_f = 0.0f;
    double one_d = 1.0, zero_d = 0.0;
    size_t n_lr = (size_t)Dl * Dr;
    CUDA_CHECK(cudaMemcpy(G_CTX.d_Q, host_A, 2 * n_lr * sizeof(float), cudaMemcpyHostToDevice));
    int blocks2 = (int)((2 * n_lr + 255) / 256);

    if (side == 0) {
        int dim = 2 * Dl;
        float_to_double_kernel<<<blocks2, 256>>>(G_CTX.d_Q, G_CTX.d_wd, 2 * n_lr);
        CUBLAS_CHECK(cublasDgemm(
            G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            dim, dim, Dr, &one_d,
            G_CTX.d_wd, Dr, G_CTX.d_wd, Dr,
            &zero_d, G_CTX.d_Gd, dim
        ));
        if (alpha_noise > 0.0) {
            for (int s = 0; s < 2; ++s) {
                CUBLAS_CHECK(cublasSgemmStridedBatched(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    Dr, Dl, Dl, &one_f,
                    G_CTX.d_Q + s * n_lr, Dr, 0,
                    G_CTX.d_L, Dl, (long long)Dl * Dl,
                    &zero_f,
                    G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
                    wL
                ));
            }
            CUBLAS_CHECK(cublasSgemm(
                G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int)n_lr, 2 * wR, 2 * wL, &one_f,
                G_CTX.d_bufT, (int)n_lr,
                G_CTX.d_W1_L2R, 2 * wL,
                &zero_f,
                G_CTX.d_bufU, (int)n_lr
            ));
            int b_start = (wR > 2) ? 2 : 0;
            for (int b = b_start; b < wR; ++b) {
                const float* ub = G_CTX.d_bufU + (size_t)b * (2 * n_lr);
                float_to_double_kernel<<<blocks2, 256>>>(ub, G_CTX.d_wd, 2 * n_lr);
                CUBLAS_CHECK(cublasDgemm(
                    G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    dim, dim, Dr, &alpha_noise,
                    G_CTX.d_wd, Dr, G_CTX.d_wd, Dr,
                    &one_d, G_CTX.d_Gd, dim
                ));
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_Gd, (size_t)dim * dim * sizeof(double), cudaMemcpyDeviceToHost));
        }
    } else {
        int dim = 2 * Dr;
        transpose_s_l_r_to_l_s_r<<<blocks2, 256>>>(G_CTX.d_Q, G_CTX.d_w, Dl, Dr);
        float_to_double_kernel<<<blocks2, 256>>>(G_CTX.d_w, G_CTX.d_wd, 2 * n_lr);
        CUBLAS_CHECK(cublasDgemm(
            G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            dim, dim, Dl, &one_d,
            G_CTX.d_wd, dim, G_CTX.d_wd, dim,
            &zero_d, G_CTX.d_Gd, dim
        ));
        if (alpha_noise > 0.0) {
            for (int s = 0; s < 2; ++s) {
                CUBLAS_CHECK(cublasSgemmStridedBatched(
                    G_CTX.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    Dr, Dl, Dr, &one_f,
                    G_CTX.d_R, Dr, (long long)Dr * Dr,
                    G_CTX.d_Q + s * n_lr, Dr, 0,
                    &zero_f,
                    G_CTX.d_bufT + s * n_lr, Dr, (long long)(2 * n_lr),
                    wR
                ));
            }
            CUBLAS_CHECK(cublasSgemm(
                G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int)n_lr, 2 * wL, 2 * wR, &one_f,
                G_CTX.d_bufT, (int)n_lr,
                G_CTX.d_W1_R2L, 2 * wR,
                &zero_f,
                G_CTX.d_bufU, (int)n_lr
            ));
            int a_start = (wL > 2) ? 2 : 0;
            for (int a = a_start; a < wL; ++a) {
                const float* ua = G_CTX.d_bufU + (size_t)a * (2 * n_lr);
                transpose_s_l_r_to_l_s_r<<<blocks2, 256>>>(ua, G_CTX.d_w, Dl, Dr);
                float_to_double_kernel<<<blocks2, 256>>>(G_CTX.d_w, G_CTX.d_wd, 2 * n_lr);
                CUBLAS_CHECK(cublasDgemm(
                    G_CTX.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    dim, dim, Dl, &alpha_noise,
                    G_CTX.d_wd, dim, G_CTX.d_wd, dim,
                    &one_d, G_CTX.d_Gd, dim
                ));
            }
        }
        if (host_G_out) {
            CUDA_CHECK(cudaMemcpy(host_G_out, G_CTX.d_Gd, (size_t)dim * dim * sizeof(double), cudaMemcpyDeviceToHost));
        }
    }
}

/* Exact FP64 eigensolver on G_CTX.d_Gd via cusolverDnDsyevd (NOVECTOR when k_top == 0). */
int dmrg_eigh_device_Gd(int n, int k_top, double* host_evals_asc, double* host_Ut_top) {
    cusolverEigMode_t jobz = (k_top > 0 && host_Ut_top) ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    CUSOLVER_CHECK(cusolverDnDsyevd(
        G_CTX.cusolver, jobz, CUBLAS_FILL_MODE_UPPER,
        n, G_CTX.d_Gd, n, G_CTX.d_evalsd, G_CTX.d_syworkd, G_CTX.sy_lworkd, G_CTX.d_devinfo
    ));
    int info = 0;
    CUDA_CHECK(cudaMemcpy(&info, G_CTX.d_devinfo, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return info;
    CUDA_CHECK(cudaMemcpy(host_evals_asc, G_CTX.d_evalsd, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    if (k_top > 0 && host_Ut_top) {
        size_t offset = (size_t)(n - k_top) * n;
        CUDA_CHECK(cudaMemcpy(host_Ut_top, G_CTX.d_Gd + offset, (size_t)k_top * n * sizeof(double), cudaMemcpyDeviceToHost));
    }
    return 0;
}

}  // extern "C"
