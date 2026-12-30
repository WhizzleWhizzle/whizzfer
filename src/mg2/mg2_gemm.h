// Separate compilation header for heavy EXL3 GEMM launchers (compiled ONCE into mg2_gemm.obj -> 5x faster rebuilds!)
#pragma once
#include "mg2_exl3.cuh"

namespace mg2 {

void run_exl3_cta_f16_1 (cudaStream_t st, const Exl3CtaBatch& batch);
void run_exl3_cta_f16_8 (cudaStream_t st, const Exl3CtaBatch& batch);
void run_exl3_cta_f16_16(cudaStream_t st, const Exl3CtaBatch& batch);
void run_exl3_cta_f16_24(cudaStream_t st, const Exl3CtaBatch& batch);
void run_exl3_cta_f16_32(cudaStream_t st, const Exl3CtaBatch& batch);
void run_exl3_wide_batch(cudaStream_t st, const WideBatch& wb);

// Separately compiled 1-bit draft head builder & exact 6-bpw rescore (keeps mg2_engine.cu rebuilds ~10s!)
void run_build_1b_lm_head(cudaStream_t st, int w16,
                          const uint32_t* trellis, const half* svh,
                          uint32_t* w1b, half* sc1b, float* wbias, int K, int N_pad);
void run_df_rescore_exact(cudaStream_t st, int w16,
                          const uint32_t* trellis, const half* svh,
                          const half* lm_xrot, const int32_t* top_blks,
                          float* cand_val, int32_t* cand_id, int K, int N_pad, int R);
void run_df_rescore_union(cudaStream_t st, int w16,
                          const uint32_t* trellis, const half* svh,
                          const half* lm_xrot, const int32_t* union_blks,
                          float* cand_val, int32_t* cand_id, int K, int N_pad, int U);

template <int M>
inline void dispatch_exl3_cta_f16(cudaStream_t st, const Exl3CtaBatch& batch) {
    if constexpr (M == 1)       run_exl3_cta_f16_1(st, batch);
    else if constexpr (M == 8)  run_exl3_cta_f16_8(st, batch);
    else if constexpr (M == 16) run_exl3_cta_f16_16(st, batch);
    else if constexpr (M == 24) run_exl3_cta_f16_24(st, batch);
    else                        run_exl3_cta_f16_32(st, batch);
}

}  // namespace mg2
