"""Zero-dependency ctypes loader for liblens_qec (.so / .dll / .dylib)."""
from __future__ import annotations
import ctypes
import sys
from pathlib import Path

_LIB = None

def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    here = Path(__file__).resolve().parent
    if sys.platform == "win32":
        cands = ("lens_qec.dll", "liblens_qec.so", "liblens_qec.dylib")
    elif sys.platform == "darwin":
        cands = ("liblens_qec.dylib", "liblens_qec.so", "lens_qec.dll")
    else:
        cands = ("liblens_qec.so", "liblens_qec.dylib", "lens_qec.dll")
    for fname in cands:
        p = here / fname
        if p.exists():
            try:
                lib = ctypes.CDLL(str(p))
                _bind(lib)
                _LIB = lib
                return _LIB
            except OSError:
                continue
    raise RuntimeError(
        "Native C++20 library `liblens_qec` not found. Build it with `make` (Linux/macOS) "
        "or `.\\build_windows.ps1` (Windows), or run `python scripts/verify_all_2min.py`."
    )

def _bind(lib) -> None:
    c_i, c_u32, c_f, c_d, c_vp = ctypes.c_int, ctypes.c_uint32, ctypes.c_float, ctypes.c_double, ctypes.c_void_p

    lib.lqec_decoder_create.argtypes = [c_i, c_i, c_vp, c_i, c_f]
    lib.lqec_decoder_create.restype = c_vp

    lib.lqec_decoder_destroy.argtypes = [c_vp]
    lib.lqec_decoder_destroy.restype = None

    lib.lqec_decode_one.argtypes = [c_vp, c_vp, c_f, c_vp, c_vp]
    lib.lqec_decode_one.restype = c_i

    lib.lqec_decode_batch.argtypes = [c_vp, c_i, c_vp, c_f, c_vp, c_vp]
    lib.lqec_decode_batch.restype = c_i

    lib.lqec_bench_code_capacity.argtypes = [c_vp, c_i, c_vp, c_d, c_i, c_u32, c_vp, c_vp, c_vp]
    lib.lqec_bench_code_capacity.restype = None

    lib.lqec_certify_distance_bf_le4.argtypes = [c_i, c_i, c_i, c_vp, c_vp, c_vp, c_i]
    lib.lqec_certify_distance_bf_le4.restype = c_i

    lib.lqec_certify_distance_mitm.argtypes = [c_i, c_i, c_i, c_vp, c_vp, c_i, c_vp, c_i, c_vp, c_i]
    lib.lqec_certify_distance_mitm.restype = c_i
