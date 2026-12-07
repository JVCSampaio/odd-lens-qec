#!/usr/bin/env python3
"""
plot_stim_benchmarks.py — Reproducible Stim Circuit-Level Benchmark & Plot Generator

Samples full gate-level depolarizing noise circuits in Stim, extracts each circuit's
Detector Error Model (DEM), decodes all shots using our native C++20 Min-Sum BP+OSD-0
decoder, saves the raw measurements to `docs/stim_benchmark_results.json`, and renders
a publication-grade log-log comparison figure at `docs/circuit_threshold_benchmark.png`:
  - Odd 3D Lens [[81, 3, 5]] (Naive corner Z-hook schedule, d_Z^circ = 3)
  - Odd 3D Lens [[81, 3, 5]] (Anti-hook palindromic + paired-axis schedule, d_Z^circ = 5)
  - Non-Abelian D6xZ4 2BGA [[96, 8, 8]] (d_X = d_Z = 8 exact)
  - IBM Bivariate Bicycle [[72, 12, 6]] (standard baseline)
"""
from __future__ import annotations
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))


def ensure_native_built() -> None:
    pkg_dir = REPO_ROOT / "python" / "odd_lens_qec"
    lib_name = (
        "lens_qec.dll"
        if sys.platform == "win32"
        else ("liblens_qec.dylib" if sys.platform == "darwin" else "liblens_qec.so")
    )
    out_lib = pkg_dir / lib_name
    if out_lib.exists():
        return
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++20 compiler (`g++` or `clang++`) found on PATH.")
    shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    cmd = [cxx, "-O3", "-march=native", "-std=c++20", shared_flag]
    if sys.platform == "win32" and Path(cxx).stem.lower().startswith("g++"):
        cmd.append("-static")
    elif sys.platform != "win32":
        cmd.append("-fPIC")
    cmd += [f"-I{REPO_ROOT / 'include'}", str(REPO_ROOT / "src/lens_qec_c_api.cpp"), "-o", str(out_lib)]
    subprocess.run(cmd, check=True)


def wilson_interval(k: int, n: int, z: float = 1.0) -> tuple[float, float]:
    """Wilson score interval (~68% CI for z=1.0, ~95% CI for z=1.96) safe for small k."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(1e-7, center - half), min(1.0, center + half)


def per_qubit_per_round(p_block: float, k: int, rounds: int) -> float:
    if p_block <= 0.0:
        return 0.0
    if p_block >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p_block) ** (1.0 / (k * rounds))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stim circuit-level benchmark & generate README plot")
    ap.add_argument("--shots", type=int, default=3000, help="Shots per (code, p) point")
    ap.add_argument(
        "--ps",
        type=float,
        nargs="+",
        default=[0.0003, 0.0005, 0.0008, 0.001, 0.0015, 0.002],
        help="Circuit depolarizing noise rates",
    )
    ap.add_argument("--out-img", default="docs/circuit_threshold_benchmark.png")
    ap.add_argument("--out-json", default="docs/stim_benchmark_results.json")
    args = ap.parse_args()

    ensure_native_built()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import stim

    from odd_lens_qec import (
        build_3d_lens_code,
        build_lens_schedules,
        build_d6z4_96_with_schedules,
        build_ibm_bb72_with_schedules,
        generate_stim_circuit_text,
        decode_stim_circuit_with_cpp_bposd,
    )

    Hx81, Hz81 = build_3d_lens_code(27, 1, 4, 10)
    x81_grp, z81_antihook = build_lens_schedules(27, 1, 4, 10, mode="grouped")
    x81_pal, _ = build_lens_schedules(27, 1, 4, 10, mode="palindromic")
    # Naive corner-interleaved Z-plaquette schedule (a, b, a, b) where weight-2 Z-hooks collapse d_Z^circ = 3
    z81_naive_hook = [[sc[i] for i in (0, 2, 1, 3)] for sc in z81_antihook]
    Hx96, Hz96, xs96, zs96 = build_d6z4_96_with_schedules()
    Hx72, Hz72, xs72, zs72 = build_ibm_bb72_with_schedules()

    configs = [
        {
            "id": "lens81_naive_hook",
            "label": r"Odd 3D Lens [[81, 3, 5]] — Naive Hook ($d_Z^{\mathrm{circ}}=3$, $R=5$)",
            "Hx": Hx81, "Hz": Hz81, "xs": x81_grp, "zs": z81_naive_hook,
            "k": 3, "rounds": 5, "color": "#D95F02", "ls": "--", "marker": "s",
        },
        {
            "id": "lens81_antihook",
            "label": r"Odd 3D Lens [[81, 3, 5]] — Anti-Hook ($d_Z^{\mathrm{circ}}=5$, $R=5$)",
            "Hx": Hx81, "Hz": Hz81, "xs": x81_pal, "zs": z81_antihook,
            "k": 3, "rounds": 5, "color": "#1F77B4", "ls": "-", "marker": "o",
        },
        {
            "id": "ibm_bb72",
            "label": r"IBM BB [[72, 12, 6]] — Baseline ($R=6$)",
            "Hx": Hx72, "Hz": Hz72, "xs": xs72, "zs": zs72,
            "k": 12, "rounds": 6, "color": "#7570B3", "ls": "-.", "marker": "^",
        },
        {
            "id": "d6z4_96",
            "label": r"Non-Abelian $D_6 \times \mathbb{Z}_4$ [[96, 8, 8]] ($R=8$)",
            "Hx": Hx96, "Hz": Hz96, "xs": xs96, "zs": zs96,
            "k": 8, "rounds": 8, "color": "#1B9E77", "ls": "-", "marker": "D",
        },
    ]

    t_start = time.perf_counter()
    results = {
        "stim_version": stim.__version__,
        "shots_per_point": args.shots,
        "ps": args.ps,
        "decoder": "odd-lens-qec C++20 Min-Sum BP (max_iter=35, alpha=0.625) + OSD-0",
        "series": {},
    }

    print(f"Running Stim {stim.__version__} gate-level DEM benchmark ({args.shots} shots/point)...")
    for cfg in configs:
        pts = []
        print(f"\n[{cfg['id']}] {cfg['label']}")
        for p in args.ps:
            txt = generate_stim_circuit_text(
                cfg["id"], cfg["Hx"], cfg["Hz"], cfg["xs"], cfg["zs"],
                rounds=cfg["rounds"], p=p, basis="X",
            )
            sr = decode_stim_circuit_with_cpp_bposd(txt, shots=args.shots, max_iter=35, alpha=0.625)
            lo, hi = wilson_interval(sr["logical_errors"], sr["shots"], z=1.0)
            eps = per_qubit_per_round(sr["p_L"], cfg["k"], cfg["rounds"])
            eps_lo = per_qubit_per_round(lo, cfg["k"], cfg["rounds"])
            eps_hi = per_qubit_per_round(hi, cfg["k"], cfg["rounds"])
            entry = {
                "p": p,
                "shots": sr["shots"],
                "logical_errors": sr["logical_errors"],
                "p_L_block": sr["p_L"],
                "p_L_lo": lo,
                "p_L_hi": hi,
                "eps_per_qubit_round": eps,
                "eps_lo": eps_lo,
                "eps_hi": eps_hi,
                "bp_conv_pct": sr["bp_conv_pct"],
                "mean_us_per_shot": sr["mean_us_per_shot"],
                "detectors": sr["detectors"],
                "faults": sr["faults"],
            }
            pts.append(entry)
            print(
                f"  p={p:.4f} | p_L={sr['p_L']:.5f} ({sr['logical_errors']:>4}/{sr['shots']}) "
                f"| eps/(q*R)={eps:.6f} | BP={sr['bp_conv_pct']:5.1f}% | {sr['mean_us_per_shot']:6.1f} us/shot"
            )
        results["series"][cfg["id"]] = {
            "label": cfg["label"],
            "k": cfg["k"],
            "rounds": cfg["rounds"],
            "points": pts,
        }

    out_json = REPO_ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Render clean two-panel publication-grade plot
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=220)
    fig.patch.set_facecolor("white")

    for cfg in configs:
        pts = results["series"][cfg["id"]]["points"]
        # Plot points with non-zero logical errors on log scale; mark zero-error upper bounds clearly
        xs_nz, ys_nz, yerr_lo, yerr_hi = [], [], [], []
        xs_eps, ys_eps, e_lo, e_hi = [], [], [], []
        for pt in pts:
            if pt["logical_errors"] > 0:
                xs_nz.append(pt["p"])
                ys_nz.append(pt["p_L_block"])
                yerr_lo.append(max(0.0, pt["p_L_block"] - pt["p_L_lo"]))
                yerr_hi.append(max(0.0, pt["p_L_hi"] - pt["p_L_block"]))

                xs_eps.append(pt["p"])
                ys_eps.append(pt["eps_per_qubit_round"])
                e_lo.append(max(0.0, pt["eps_per_qubit_round"] - pt["eps_lo"]))
                e_hi.append(max(0.0, pt["eps_hi"] - pt["eps_per_qubit_round"]))

        ax1.errorbar(
            xs_nz, ys_nz, yerr=[yerr_lo, yerr_hi],
            label=cfg["label"], color=cfg["color"], linestyle=cfg["ls"],
            marker=cfg["marker"], markersize=5.8, linewidth=2.0, capsize=3.0, alpha=0.95,
        )
        ax2.errorbar(
            xs_eps, ys_eps, yerr=[e_lo, e_hi],
            label=cfg["label"], color=cfg["color"], linestyle=cfg["ls"],
            marker=cfg["marker"], markersize=5.8, linewidth=2.0, capsize=3.0, alpha=0.95,
        )

    # Physical error rate reference line (y = p) on panel B
    p_ref = np.array([min(args.ps) * 0.9, max(args.ps) * 1.1])
    ax2.plot(p_ref, p_ref, color="#999999", linestyle=":", linewidth=1.3, label="Break-even (ε_L = p)")

    for ax, title, ylabel in [
        (ax1, "A. Block Logical Error Rate (Full R-Round Memory)", r"Block Logical Error Rate $p_L$"),
        (ax2, "B. Normalized Error Rate per Logical Qubit per Round", r"Per-Qubit-Per-Round $\varepsilon_L = 1 - (1 - p_L)^{1/(kR)}$"),
    ]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Circuit-Level Depolarizing Noise Rate $p$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(True, which="major", linestyle="-", alpha=0.28, color="#888888")
        ax.grid(True, which="minor", linestyle=":", alpha=0.15, color="#AAAAAA")

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=2, frameon=True, facecolor="#F9FAFB", edgecolor="#D1D5DB",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"Stim Circuit-Level X-Memory Benchmarks — Decoded by odd-lens-qec C++20 Min-Sum BP+OSD-0 ({args.shots:,} shots/pt)",
        fontsize=12.2, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.13, 1.0, 0.95])

    out_img = REPO_ROOT / args.out_img
    out_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_img, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Saved plot -> {out_img} and raw data -> {out_json} in {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
