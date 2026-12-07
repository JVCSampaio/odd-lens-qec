#include "lens_qec.hpp"
#include <cstdint>
#include <vector>

#if defined(_WIN32)
  #define LQEC_EXPORT extern "C" __declspec(dllexport)
#else
  #define LQEC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

LQEC_EXPORT void* lqec_decoder_create(int m, int n, const uint8_t* H_rowmajor, int max_iter, float alpha) {
    return new lens_qec::BpOsdDecoder(m, n, H_rowmajor, max_iter, alpha);
}

LQEC_EXPORT void lqec_decoder_destroy(void* handle) {
    delete static_cast<lens_qec::BpOsdDecoder*>(handle);
}

LQEC_EXPORT int lqec_decode_one(void* handle, const uint8_t* syn, float llr_scalar,
                                const float* llr_vec, uint8_t* e_hat) {
    auto* dec = static_cast<lens_qec::BpOsdDecoder*>(handle);
    return dec->decode_one(syn, llr_scalar, llr_vec, e_hat) ? 1 : 0;
}

LQEC_EXPORT int lqec_decode_batch(void* handle, int batch_size, const uint8_t* syns,
                                  float llr_scalar, const float* llr_vec, uint8_t* e_hats) {
    auto* dec = static_cast<lens_qec::BpOsdDecoder*>(handle);
    int bp_converged = 0;
    for (int i = 0; i < batch_size; ++i) {
        if (dec->decode_one(syns + size_t(i) * dec->m, llr_scalar, llr_vec, e_hats + size_t(i) * dec->n)) {
            ++bp_converged;
        }
    }
    return bp_converged;
}

LQEC_EXPORT void lqec_bench_code_capacity(
    void* handle, int k, const uint8_t* L_rowmajor,
    double p_phys, int shots, uint32_t seed,
    int* out_logical_errors, int* out_bp_converged, double* out_mean_us
) {
    auto* dec = static_cast<lens_qec::BpOsdDecoder*>(handle);
    auto res = lens_qec::bench_code_capacity(*dec, k, L_rowmajor, p_phys, shots, seed);
    if (out_logical_errors) *out_logical_errors = res.logical_errors;
    if (out_bp_converged)   *out_bp_converged   = res.bp_converged;
    if (out_mean_us)        *out_mean_us        = res.mean_us_per_shot;
}

LQEC_EXPORT int lqec_certify_distance_bf_le4(
    int m, int n, int k, const uint8_t* H, const uint8_t* L,
    int* out_witness, int max_witness_len
) {
    std::vector<int> wit;
    int w = lens_qec::exact_distance_bf_le4(m, n, k, H, L, wit);
    if (out_witness && w > 0) {
        int lim = std::min(int(wit.size()), max_witness_len);
        for (int i = 0; i < lim; ++i) out_witness[i] = wit[i];
    }
    return w;
}

LQEC_EXPORT int lqec_certify_distance_mitm(
    int m, int n, int k, const uint8_t* H, const uint8_t* L,
    int max_w, const int* reps, int n_reps,
    int* out_witness, int max_witness_len
) {
    std::vector<int> wit;
    int w = lens_qec::exact_distance_mitm(m, n, k, H, L, max_w, reps, n_reps, wit);
    if (out_witness && w > 0) {
        int lim = std::min(int(wit.size()), max_witness_len);
        for (int i = 0; i < lim; ++i) out_witness[i] = wit[i];
    }
    return w;
}
