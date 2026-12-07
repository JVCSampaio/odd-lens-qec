"""Reproducible unit tests for odd-lens-qec (C++20 Min-Sum BP+OSD-0, exact distances, Stim)."""
from __future__ import annotations
import numpy as np
from odd_lens_qec import (
    rank_mod2,
    extract_logical_basis,
    build_3d_lens_code,
    build_d6z4_96_with_schedules,
    verify_d6z4_automorphism_orbits,
    MinSumBpOsdDecoder,
    certify_exact_distance_cpp,
    verify_logical_witness,
    audit_ccz_and_ft,
    certify_hook_circuit_distance_N27,
    certify_z_plaquette_hook_distance_N27,
    generate_stim_circuit_text,
    verify_stim_syntax_and_determinism,
    decode_stim_circuit_with_cpp_bposd,
)


def test_exact_distances_no_isd():
    Hx81, Hz81 = build_3d_lens_code(27, 1, 4, 10)
    Lx81 = extract_logical_basis(Hx81, Hz81)
    assert certify_exact_distance_cpp(Hx81, Lx81, max_w=4, use_pure_bf_le4=True)["found_w"] == 0
    r81 = certify_exact_distance_cpp(Hx81, Lx81, max_w=5)
    assert r81["found_w"] == 5 and len(r81["witness"]) == 5

    Hx153, Hz153 = build_3d_lens_code(51, 1, 6, 16)
    Lx153 = extract_logical_basis(Hx153, Hz153)
    assert certify_exact_distance_cpp(Hx153, Lx153, max_w=5)["found_w"] == 0
    assert certify_exact_distance_cpp(Hx153, Lx153, max_w=6, orbit_reps=[0, 51, 102])["found_w"] == 6

    Hx96, Hz96, _, _ = build_d6z4_96_with_schedules()
    assert 96 - rank_mod2(Hx96) - rank_mod2(Hz96) == 8
    Lx96 = extract_logical_basis(Hx96, Hz96)
    Lz96 = extract_logical_basis(Hz96, Hx96)
    n_auto, reps = verify_d6z4_automorphism_orbits(Hx96, Hz96)
    assert n_auto == 384 and reps == [0, 48]
    assert certify_exact_distance_cpp(Hx96, Lx96, max_w=7, orbit_reps=reps)["found_w"] == 0
    assert certify_exact_distance_cpp(Hz96, Lz96, max_w=7, orbit_reps=reps)["found_w"] == 0
    assert verify_logical_witness(Hx96, Lx96, [0, 18, 21, 25, 27, 50, 71, 76]) == 8
    assert verify_logical_witness(Hz96, Lz96, [2, 10, 25, 28, 33, 63, 75, 76]) == 8


def test_certifier_and_decoder_input_validation():
    Hx81, Hz81 = build_3d_lens_code(27, 1, 4, 10)
    Lx81 = extract_logical_basis(Hx81, Hz81)

    for bad_w in (0, 7):
        try:
            certify_exact_distance_cpp(Hx81, Lx81, max_w=bad_w)
            raise AssertionError(f"Expected ValueError for max_w={bad_w} without orbit_reps")
        except ValueError:
            pass

    try:
        certify_exact_distance_cpp(Hx81, Lx81, max_w=8, orbit_reps=[0, 27, 54])
        raise AssertionError("Expected ValueError for max_w=8 with orbit_reps")
    except ValueError:
        pass

    try:
        MinSumBpOsdDecoder(Hx81, error_rate=0.0)
        raise AssertionError("Expected ValueError for error_rate=0.0")
    except ValueError:
        pass


def test_bposd_corrects_all_guaranteed_weight_errors():
    # [[81,3,5]] has d_Z = 5 -> corrects 100% of all 81 weight-1 AND all 3,240 weight-2 Z errors!
    Hx81, Hz81 = build_3d_lens_code(27, 1, 4, 10)
    Lx81 = extract_logical_basis(Hx81, Hz81)
    dec = MinSumBpOsdDecoder(Hx81, error_rate=0.01, max_iter=30, alpha=0.625)

    # Zero syndrome fast path
    e0, conv0 = dec.decode(np.zeros(27, dtype=np.uint8), return_converged=True)
    assert conv0 and int(e0.sum()) == 0

    # All 81 single-qubit errors
    for q in range(81):
        e = np.zeros(81, dtype=np.uint8)
        e[q] = 1
        syn = (Hx81 @ e) & 1
        ehat = dec.decode(syn)
        assert np.array_equal((Hx81 @ ehat) & 1, syn)
        assert not np.any((Lx81 @ (e ^ ehat)) & 1), f"Logical error on weight-1 error q={q}"

    # All C(81, 2) = 3,240 weight-2 Z errors
    for i in range(81):
        for j in range(i + 1, 81):
            e = np.zeros(81, dtype=np.uint8)
            e[i] = 1
            e[j] = 1
            syn = (Hx81 @ e) & 1
            ehat = dec.decode(syn)
            assert np.array_equal((Hx81 @ ehat) & 1, syn)
            assert not np.any((Lx81 @ (e ^ ehat)) & 1), f"Logical error on weight-2 error ({i}, {j})"

    # Batch decode + non-uniform per-column error_channel (Stim DEM mode)
    rng = np.random.default_rng(7)
    p_chan = rng.uniform(0.001, 0.02, size=81)
    dec_hetero = MinSumBpOsdDecoder(Hx81, error_channel=p_chan, max_iter=30)
    errs = (rng.random((64, 81)) < 0.015).astype(np.uint8)
    syns = (errs @ Hx81.T) & 1
    ehats, _ = dec_hetero.decode_batch(syns)
    assert np.array_equal((ehats @ Hx81.T) & 1, syns), "OSD-0 must ALWAYS satisfy exact syndrome!"


def test_ccz_hooks_and_stim_determinism():
    res = audit_ccz_and_ft(27, 1, 4, 10, dZ_exact=5)
    assert res["one_block_trivial_identity"] and res["depth_3copy"] == 2 and res["d_ft_exact"] == 3
    assert certify_hook_circuit_distance_N27("grouped") == 3
    assert certify_hook_circuit_distance_N27("palindromic") == 4
    assert certify_z_plaquette_hook_distance_N27("interleaved") == 3
    assert certify_z_plaquette_hook_distance_N27("paired") == 5

    Hx96, Hz96, xs96, zs96 = build_d6z4_96_with_schedules()
    txt = generate_stim_circuit_text("d6z4_96_test", Hx96, Hz96, xs96, zs96, rounds=4, p=0.002, basis="X")
    st = verify_stim_syntax_and_determinism(txt)
    assert st["noiseless_deterministic"] and st["observables"] == 8

    # Optional end-to-end Stim DEM decoding check when `stim` is installed
    try:
        import stim  # noqa: F401
    except ImportError:
        return
    sr = decode_stim_circuit_with_cpp_bposd(txt, shots=128)
    assert sr["shots"] == 128 and sr["observables"] == 8 and 0.0 <= sr["p_L"] <= 1.0


if __name__ == "__main__":
    test_exact_distances_no_isd()
    test_certifier_and_decoder_input_validation()
    test_bposd_corrects_all_guaranteed_weight_errors()
    test_ccz_hooks_and_stim_determinism()
    print("[ALL TESTS PASSED] odd-lens-qec unit test suite passed 100%!")
