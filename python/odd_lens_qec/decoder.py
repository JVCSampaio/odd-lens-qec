"""Pythonic ctypes bindings for the C++20 Min-Sum BP + OSD-0 decoder and exact distance certifier."""
from __future__ import annotations
import ctypes
import math
import time
import numpy as np
from ._native import get_lib

class MinSumBpOsdDecoder:
    """
    Fast C++20 Normalized Min-Sum BP + OSD-0 decoder with zero-syndrome fast path.
    Accepts either a scalar physical error rate `p` OR a per-column `error_channel` array
    (enabling direct decoding of Stim Detector Error Models with heterogeneous fault probabilities).
    """
    def __init__(
        self,
        H: np.ndarray,
        error_rate: float = 0.01,
        error_channel: np.ndarray | list[float] | None = None,
        max_iter: int = 30,
        alpha: float = 0.625,
    ):
        H_u8 = np.ascontiguousarray(H, dtype=np.uint8) & 1
        assert H_u8.ndim == 2
        self.m, self.n = int(H_u8.shape[0]), int(H_u8.shape[1])
        self._lib = get_lib()
        self._H_ref = H_u8
        self._handle = self._lib.lqec_decoder_create(
            self.m, self.n, H_u8.ctypes.data, int(max_iter), float(alpha)
        )
        if not (0.0 < error_rate < 1.0):
            raise ValueError(f"error_rate must lie strictly in (0, 1), got {error_rate}")
        self.llr_scalar = float(math.log((1.0 - error_rate) / max(error_rate, 1e-12)))
        if error_channel is not None:
            p_arr = np.clip(np.asarray(error_channel, dtype=np.float64), 1e-12, 1.0 - 1e-12)
            assert len(p_arr) == self.n
            self._llr_vec = np.ascontiguousarray(np.log((1.0 - p_arr) / p_arr), dtype=np.float32)
        else:
            self._llr_vec = None

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.lqec_decoder_destroy(self._handle)
            self._handle = None

    def decode(self, syndrome: np.ndarray, return_converged: bool = False):
        """Decodes a single binary syndrome vector of shape (m,)."""
        syn = np.ascontiguousarray(syndrome, dtype=np.uint8) & 1
        assert syn.shape == (self.m,)
        e_hat = np.empty(self.n, dtype=np.uint8)
        llr_ptr = self._llr_vec.ctypes.data if self._llr_vec is not None else 0
        conv = bool(self._lib.lqec_decode_one(self._handle, syn.ctypes.data, self.llr_scalar, llr_ptr, e_hat.ctypes.data))
        return (e_hat, conv) if return_converged else e_hat

    def decode_batch(self, syndromes: np.ndarray) -> tuple[np.ndarray, int]:
        """Decodes a batch of syndromes of shape (B, m). Returns (e_hats [B, n], num_bp_converged)."""
        syns = np.ascontiguousarray(syndromes, dtype=np.uint8) & 1
        assert syns.ndim == 2 and syns.shape[1] == self.m
        B = int(syns.shape[0])
        e_hats = np.empty((B, self.n), dtype=np.uint8)
        llr_ptr = self._llr_vec.ctypes.data if self._llr_vec is not None else 0
        bp_ok = int(self._lib.lqec_decode_batch(self._handle, B, syns.ctypes.data, self.llr_scalar, llr_ptr, e_hats.ctypes.data))
        return e_hats, bp_ok

    def benchmark_code_capacity(self, L_dual: np.ndarray, p_phys: float, shots: int = 5000, seed: int = 2026) -> dict:
        """Runs in-process C++20 code-capacity Monte Carlo (thousands of shots in milliseconds!)."""
        L_u8 = np.ascontiguousarray(L_dual, dtype=np.uint8) & 1
        k = int(L_u8.shape[0])
        assert L_u8.shape[1] == self.n
        c_errs = ctypes.c_int(0)
        c_bp = ctypes.c_int(0)
        c_us = ctypes.c_double(0.0)
        self._lib.lqec_bench_code_capacity(
            self._handle, k, L_u8.ctypes.data, float(p_phys), int(shots), int(seed),
            ctypes.byref(c_errs), ctypes.byref(c_bp), ctypes.byref(c_us),
        )
        p_L = c_errs.value / max(shots, 1)
        p_L_per_q = 1.0 - (1.0 - p_L) ** (1.0 / max(k, 1))
        return {
            "p_phys": p_phys,
            "shots": shots,
            "logical_errors": c_errs.value,
            "p_L_block": p_L,
            "p_L_per_qubit": p_L_per_q,
            "bp_conv_pct": 100.0 * c_bp.value / max(shots, 1),
            "mean_us_per_shot": c_us.value,
        }

def certify_exact_distance_cpp(
    H_check: np.ndarray,
    L_dual: np.ndarray,
    max_w: int,
    orbit_reps: list[int] | None = None,
    use_pure_bf_le4: bool = False,
) -> dict:
    """
    Calls the C++20 bitmask exact distance certifier.
      - If return `found_w == 0`: PROVED mathematically that `d >= max_w + 1` (zero ISD heuristics!).
      - If return `found_w > 0`:  PROVED mathematically that `d == found_w` with an explicit verified witness!
    """
    lib = get_lib()
    H_u8 = np.ascontiguousarray(H_check, dtype=np.uint8) & 1
    L_u8 = np.ascontiguousarray(L_dual, dtype=np.uint8) & 1
    m, n = H_u8.shape
    k = L_u8.shape[0]
    if L_u8.ndim != 2 or L_u8.shape[1] != n:
        raise ValueError(f"L_dual shape {L_u8.shape} incompatible with H_check shape {H_u8.shape}.")
    if m <= 0 or m > 64 or k <= 0 or k > 32:
        raise ValueError(f"Bitmask certifier requires 1 <= m <= 64 and 1 <= k <= 32 (got m={m}, k={k}).")
    use_reps = orbit_reps is not None and len(orbit_reps) > 0
    if not (use_pure_bf_le4 and max_w == 4):
        if n > 256:
            raise ValueError(f"MITM 8-bit index packing requires n <= 256 (got n={n}).")
        max_supported = 7 if use_reps else 6
        if max_w < 1 or max_w > max_supported:
            raise ValueError(
                f"MITM certifier supports 1 <= max_w <= {max_supported} "
                f"({'with' if use_reps else 'without'} orbit_reps), got max_w={max_w}."
            )
        if use_reps and any(r < 0 or r >= n for r in orbit_reps):
            raise ValueError(f"All orbit_reps must lie in [0, {n - 1}], got {orbit_reps}.")

    wit_buf = np.zeros(max(max_w + 2, 16), dtype=np.int32)
    t0 = time.perf_counter()
    if use_pure_bf_le4 and max_w == 4:
        w = int(lib.lqec_certify_distance_bf_le4(m, n, k, H_u8.ctypes.data, L_u8.ctypes.data, wit_buf.ctypes.data, len(wit_buf)))
    else:
        if use_reps:
            reps_arr = np.ascontiguousarray(orbit_reps, dtype=np.int32)
            reps_ptr, n_reps = reps_arr.ctypes.data, len(reps_arr)
        else:
            reps_arr, reps_ptr, n_reps = None, 0, 0
        w = int(lib.lqec_certify_distance_mitm(
            m, n, k, H_u8.ctypes.data, L_u8.ctypes.data, int(max_w), reps_ptr, n_reps, wit_buf.ctypes.data, len(wit_buf)
        ))
        _ = reps_arr
    if w < 0:
        raise ValueError("C++20 distance certifier rejected invalid parameters.")
    ms = (time.perf_counter() - t0) * 1e3

    witness = sorted(int(x) for x in wit_buf[:w]) if w > 0 else []
    if w > 0:
        v = np.zeros(n, dtype=np.uint8)
        v[witness] = 1
        assert not np.any((H_u8 @ v) & 1), "Witness violated parity check H_check!"
        assert np.any((L_u8 @ v) & 1), "Witness is a trivial stabilizer!"
    return {
        "found_w": w,
        "certified_lower_bound": (max_w + 1) if w == 0 else w,
        "witness": witness,
        "ms": round(ms, 3),
    }

def verify_logical_witness(H_check: np.ndarray, L_dual: np.ndarray, support: list[int]) -> int:
    """Independently checks that `support` is a valid non-trivial logical operator and returns its weight."""
    n = H_check.shape[1]
    v = np.zeros(n, dtype=np.uint8)
    v[support] = 1
    assert not np.any((H_check @ v) & 1), "Witness is not in ker(H_check)!"
    assert np.any((L_dual @ v) & 1), "Witness commutes with all dual logicals (trivial stabilizer)!"
    return int(v.sum())
