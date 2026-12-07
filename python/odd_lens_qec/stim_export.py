"""
Stim-compatible gate-level circuit generator, exact reverse-time Pauli determinism verifier,
and direct Stim Detector Error Model (DEM) decoder bridge using our C++20 Min-Sum BP + OSD-0.
"""
from __future__ import annotations
import time
import numpy as np
from .codes import extract_logical_basis
from .decoder import MinSumBpOsdDecoder

def generate_stim_circuit_text(
    name: str,
    Hx: np.ndarray,
    Hz: np.ndarray,
    x_scheds: list[list[int]],
    z_scheds: list[list[int]],
    rounds: int,
    p: float,
    basis: str = "X",
) -> str:
    """
    Generates a valid, conflict-free Stim circuit with full gate-level depolarizing noise.
      - basis='X': X-memory (protects X-logicals against Z-errors / d_Z)
      - basis='Z': Z-memory (protects Z-logicals against X-errors / d_X)
    """
    assert basis in ("X", "Z")
    n = Hx.shape[1]
    mX, mZ = Hx.shape[0], Hz.shape[0]
    wX, wZ = len(x_scheds[0]), len(z_scheds[0])
    data_q = list(range(n))
    x_anc = list(range(n, n + mX))
    z_anc = list(range(n + mX, n + mX + mZ))
    all_data_str = " ".join(map(str, data_q))
    all_xanc_str = " ".join(map(str, x_anc))
    all_zanc_str = " ".join(map(str, z_anc))

    L_obs = extract_logical_basis(Hx, Hz) if basis == "X" else extract_logical_basis(Hz, Hx)
    lines = [f"# {name} | basis={basis}-memory | n={n}, mX={mX}(w={wX}), mZ={mZ}(w={wZ}), k={len(L_obs)}, R={rounds}, p={p}"]

    if basis == "X":
        lines.append(f"RX {all_data_str}")
        if p > 0: lines.append(f"Z_ERROR({p}) {all_data_str}")
    else:
        lines.append(f"R {all_data_str}")
        if p > 0: lines.append(f"X_ERROR({p}) {all_data_str}")
    lines.append("TICK")

    total_recs = 0
    x_rec_pos: list[list[int]] = []
    z_rec_pos: list[list[int]] = []

    for r in range(rounds):
        lines.append(f"RX {all_xanc_str}")
        if p > 0:
            lines.append(f"Z_ERROR({p}) {all_xanc_str}")
            lines.append(f"DEPOLARIZE1({p}) {all_data_str}")
        lines.append("TICK")

        for t in range(wX):
            cx_pairs, touched = [], set()
            for c in range(mX):
                d = x_scheds[c][t]
                cx_pairs.extend([x_anc[c], d]); touched.add(d)
            idle = [q for q in data_q if q not in touched]
            cx_str = " ".join(map(str, cx_pairs))
            lines.append(f"CX {cx_str}")
            if p > 0:
                lines.append(f"DEPOLARIZE2({p}) {cx_str}")
                if idle: lines.append(f"DEPOLARIZE1({p}) " + " ".join(map(str, idle)))
            lines.append("TICK")

        if p > 0:
            lines.append(f"Z_ERROR({p}) {all_xanc_str}")
            lines.append(f"DEPOLARIZE1({p}) {all_data_str}")
        lines.append(f"MX {all_xanc_str}")
        x_rec_pos.append(list(range(total_recs, total_recs + mX)))
        total_recs += mX

        if r == 0:
            if basis == "X":
                for c in range(mX):
                    lines.append(f"DETECTOR({c},0,0) rec[{x_rec_pos[0][c] - total_recs}]")
        else:
            for c in range(mX):
                lines.append(f"DETECTOR({c},{r},0) rec[{x_rec_pos[r][c] - total_recs}] rec[{x_rec_pos[r-1][c] - total_recs}]")
        lines.append("TICK")

        lines.append(f"R {all_zanc_str}")
        if p > 0:
            lines.append(f"X_ERROR({p}) {all_zanc_str}")
            lines.append(f"DEPOLARIZE1({p}) {all_data_str}")
        lines.append("TICK")

        for t in range(wZ):
            cx_pairs, touched = [], set()
            for c in range(mZ):
                d = z_scheds[c][t]
                cx_pairs.extend([d, z_anc[c]]); touched.add(d)
            idle = [q for q in data_q if q not in touched]
            cx_str = " ".join(map(str, cx_pairs))
            lines.append(f"CX {cx_str}")
            if p > 0:
                lines.append(f"DEPOLARIZE2({p}) {cx_str}")
                if idle: lines.append(f"DEPOLARIZE1({p}) " + " ".join(map(str, idle)))
            lines.append("TICK")

        if p > 0:
            lines.append(f"X_ERROR({p}) {all_zanc_str}")
            lines.append(f"DEPOLARIZE1({p}) {all_data_str}")
        lines.append(f"M {all_zanc_str}")
        z_rec_pos.append(list(range(total_recs, total_recs + mZ)))
        total_recs += mZ

        if r == 0:
            if basis == "Z":
                for c in range(mZ):
                    lines.append(f"DETECTOR({c},0,1) rec[{z_rec_pos[0][c] - total_recs}]")
        else:
            for c in range(mZ):
                lines.append(f"DETECTOR({c},{r},1) rec[{z_rec_pos[r][c] - total_recs}] rec[{z_rec_pos[r-1][c] - total_recs}]")
        lines.append("TICK")

    lines.append(f"MX {all_data_str}" if basis == "X" else f"M {all_data_str}")
    data_rec_start = total_recs
    total_recs += n

    if basis == "X":
        for c in range(mX):
            recs = [f"rec[{x_rec_pos[-1][c] - total_recs}]"] + [f"rec[{data_rec_start + q - total_recs}]" for q in x_scheds[c]]
            lines.append(f"DETECTOR({c},{rounds},0) " + " ".join(recs))
    else:
        for c in range(mZ):
            recs = [f"rec[{z_rec_pos[-1][c] - total_recs}]"] + [f"rec[{data_rec_start + q - total_recs}]" for q in z_scheds[c]]
            lines.append(f"DETECTOR({c},{rounds},1) " + " ".join(recs))

    for l_idx, l_vec in enumerate(L_obs):
        recs = [f"rec[{data_rec_start + int(q) - total_recs}]" for q in np.where(l_vec == 1)[0]]
        lines.append(f"OBSERVABLE_INCLUDE({l_idx}) " + " ".join(recs))
    return "\n".join(lines) + "\n"

def verify_stim_syntax_and_determinism(stim_text: str) -> dict:
    """
    Pure-Python exact verifier for `.stim` circuits (works without `stim` installed):
      - Checks 0 qubit conflicts across all CX ticks.
      - Runs exact reverse-time Pauli back-propagation on EVERY DETECTOR and OBSERVABLE_INCLUDE
        to prove 100% noiseless determinism.
    """
    ops, max_q, total_meas, n_cx, n_ticks = [], -1, 0, 0, 0
    det_specs, obs_specs = [], []

    for line in stim_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"): continue
        toks = s.split(); op = toks[0]
        if op == "TICK":
            n_ticks += 1
        elif op in ("R", "RX"):
            qs = [int(x) for x in toks[1:]]; max_q = max(max_q, max(qs)); ops.append((op, qs))
        elif op == "CX":
            qs = [int(x) for x in toks[1:]]
            assert len(qs) % 2 == 0 and len(qs) == len(set(qs)), f"CX qubit conflict: {s[:80]}"
            max_q = max(max_q, max(qs)); n_cx += len(qs) // 2; ops.append(("CX", qs))
        elif op in ("M", "MX"):
            qs = [int(x) for x in toks[1:]]; max_q = max(max_q, max(qs))
            ops.append((op, (total_meas, qs))); total_meas += len(qs)
        elif op.startswith("DETECTOR") or op.startswith("OBSERVABLE_INCLUDE"):
            recs = []
            for t in toks[1:]:
                assert t.startswith("rec[-") and t.endswith("]")
                k = int(t[4:-1]); assert -total_meas <= k < 0
                recs.append(total_meas + k)
            (det_specs if op.startswith("DETECTOR") else obs_specs).append(recs)

    n_q = max_q + 1
    all_checks = det_specs + obs_specs
    n_chk = len(all_checks)
    meas_to_chks: list[list[int]] = [[] for _ in range(total_meas)]
    for ci, recs in enumerate(all_checks):
        for r_idx in recs: meas_to_chks[r_idx].append(ci)

    px = np.zeros((n_chk, n_q), dtype=np.uint8)
    pz = np.zeros((n_chk, n_q), dtype=np.uint8)
    for op, arg in reversed(ops):
        if op == "CX":
            ctrls, targs = arg[0::2], arg[1::2]
            px[:, targs] ^= px[:, ctrls]
            pz[:, ctrls] ^= pz[:, targs]
        elif op == "M":
            m0, qs = arg
            assert not np.any(px[:, qs]), "Non-deterministic detector hit M_Z with X!"
            for off, q in enumerate(qs):
                if meas_to_chks[m0 + off]: pz[meas_to_chks[m0 + off], q] ^= 1
        elif op == "MX":
            m0, qs = arg
            assert not np.any(pz[:, qs]), "Non-deterministic detector hit M_X with Z!"
            for off, q in enumerate(qs):
                if meas_to_chks[m0 + off]: px[meas_to_chks[m0 + off], q] ^= 1
        elif op == "R":
            assert not np.any(px[:, arg]), "Non-deterministic detector hit R(|0>) with X!"
            pz[:, arg] = 0
        elif op == "RX":
            assert not np.any(pz[:, arg]), "Non-deterministic detector hit RX(|+>) with Z!"
            px[:, arg] = 0

    assert not np.any(px) and not np.any(pz), "Residual Pauli operator at circuit start!"
    return {
        "cx_gates": n_cx, "detectors": len(det_specs), "observables": len(obs_specs),
        "ticks": n_ticks, "measurements": total_meas, "noiseless_deterministic": True,
    }

def decode_stim_circuit_with_cpp_bposd(
    stim_text: str,
    shots: int = 1000,
    max_iter: int = 35,
    alpha: float = 0.625,
    css_sector: str | None = "auto",
) -> dict:
    """
    Runs Stim circuit-level sampling + decodes the Stim Detector Error Model (DEM)
    directly using our native C++20 `MinSumBpOsdDecoder` (requires `pip install stim`).

    When `css_sector='auto'` (default), detects whether the circuit is an X-memory
    (`coord[2] == 0`) or Z-memory (`coord[2] == 1`) experiment and projects onto the
    observable-relevant CSS detector sector while merging parallel fault probabilities
    via `p_1 (1 - p_2) + p_2 (1 - p_1)`. Pass `css_sector=None` for full joint-DEM decoding.
    """
    import stim
    circ = stim.Circuit(stim_text)
    dem = circ.detector_error_model(decompose_errors=False)
    n_obs = dem.num_observables

    keep_dets: list[int] | None = None
    if css_sector in ("auto", "X", "Z"):
        coords = dem.get_detector_coordinates()
        target_axis: int | None = None
        if css_sector == "X":
            target_axis = 0
        elif css_sector == "Z":
            target_axis = 1
        else:
            # Infer memory basis from final data measurement (MX -> X-memory, M -> Z-memory)
            for line in reversed(stim_text.splitlines()):
                s = line.strip()
                if s.startswith("MX "):
                    target_axis = 0
                    break
                if s.startswith("M "):
                    target_axis = 1
                    break
        if target_axis is not None:
            cand = sorted(d for d, c in coords.items() if len(c) >= 3 and int(c[2]) == target_axis)
            if cand:
                keep_dets = cand

    if keep_dets is not None:
        d_map = {d: i for i, d in enumerate(keep_dets)}
        n_det = len(keep_dets)
    else:
        d_map = {d: d for d in range(dem.num_detectors)}
        n_det = dem.num_detectors

    # Merge identical (detector_support, observable_support) fault columns in the projected DEM
    col_map: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for inst in dem.flattened():
        if inst.type == "error":
            p_e = float(inst.args_copy()[0])
            dets = tuple(sorted(
                d_map[t.val] for t in inst.targets_copy()
                if t.is_relative_detector_id() and t.val in d_map
            ))
            obss = tuple(sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id()))
            if not dets:
                continue
            key = (dets, obss)
            if key in col_map:
                p0 = col_map[key]
                col_map[key] = p0 * (1.0 - p_e) + p_e * (1.0 - p0)
            else:
                col_map[key] = p_e

    n_faults = len(col_map)
    H_dem = np.zeros((n_det, n_faults), dtype=np.uint8)
    L_dem = np.zeros((n_obs, n_faults), dtype=np.uint8)
    probs: list[float] = []
    for eid, ((ds, os_), p_e) in enumerate(col_map.items()):
        probs.append(p_e)
        for d in ds:
            H_dem[d, eid] ^= 1
        for o in os_:
            L_dem[o, eid] ^= 1

    dec = MinSumBpOsdDecoder(H_dem, error_channel=probs, max_iter=max_iter, alpha=alpha)
    sampler = circ.compile_detector_sampler()
    det_data, obs_data = sampler.sample(shots=shots, separate_observables=True)
    det_in = det_data[:, keep_dets].astype(np.uint8) if keep_dets is not None else det_data.astype(np.uint8)

    t0 = time.perf_counter()
    e_hats, bp_ok = dec.decode_batch(det_in)
    dt = time.perf_counter() - t0
    pred_obs = (e_hats @ L_dem.T) & 1
    fails = int(np.any(pred_obs != obs_data.astype(np.uint8), axis=1).sum())
    return {
        "shots": shots, "detectors": n_det, "faults": n_faults, "observables": n_obs,
        "logical_errors": fails, "p_L": fails / max(shots, 1),
        "bp_conv_pct": 100.0 * bp_ok / max(shots, 1),
        "mean_us_per_shot": (dt * 1e6) / max(shots, 1),
    }
