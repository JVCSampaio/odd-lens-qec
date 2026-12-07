# `odd-lens-qec`: C++20 Min-Sum BP+OSD-0 Decoder, Exact Distance Certifier & Stim Generators for Compact qLDPC Codes

[![CI](https://github.com/JVCSampaio/odd-lens-qec/actions/workflows/ci.yml/badge.svg)](https://github.com/JVCSampaio/odd-lens-qec/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24917152.svg)](https://doi.org/10.5281/zenodo.24917152)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](include/lens_qec.hpp)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![Stim Compatible](https://img.shields.io/badge/Stim-DEM_Verified-1B9E77.svg)](stim_circuits/)

`odd-lens-qec` is an open-source **C++20 / Python** suite for **exact algebraic distance certification**, **anti-hook conflict-free scheduling**, **deterministic Stim circuit generation**, and **real-time bit-packed C++20 Min-Sum BP + OSD-0 decoding** of compact quantum LDPC (qLDPC) codes:

1. **Header-only C++20 Normalized Min-Sum BP + Bit-Packed 64-bit OSD-0 decoder** (`include/lens_qec.hpp`) with zero-dependency Python `ctypes` bindings (`MinSumBpOsdDecoder`), zero heap allocations in the decoding loop, a trivial-syndrome fast path, and native support for heterogeneous per-fault LLR priors from **Stim Detector Error Models (DEMs)**.
2. **Mathematically exact C++20 bitmask minimum-distance certifier** (exhaustive brute-force & meet-in-the-middle with programmatically verified automorphism orbits — **zero ISD heuristics, zero `<=` upper-bound caveats**).
3. **Stim-compatible, conflict-free syndrome-extraction circuit generators** and a pure-Python **exact reverse-time Pauli determinism prover** for:
   - **Odd-Order 3D Abelian Twisted Toric / Lens-Space Codes:** `[[81, 3, 5]]` ($d_Z=5$ exact, $d_X=14$, `4.63x` fewer qubits than 3D Cubic Toric) and `[[153, 3, 6]]` ($d_Z=6$ exact, `4.24x` fewer qubits than 3D Cubic Toric), with depth-2 transversal CCZ audits and anti-hook CNOT schedules.
   - **Non-Abelian Two-Block Group Algebra (2BGA) Code over $D_6 \times \mathbb{Z}_4$:** `[[96, 8, 8]]` ($d_X = d_Z = 8$ exact, check weight 6) with verified 384-element transitive automorphism group and conflict-free 6-tick schedules.
   - **Standard Reference Baselines:** IBM Bivariate Bicycle `[[72, 12, 6]]` and 3D Cubic Toric `[[375, 3, 5]]`.

---

## Live Stim Circuit-Level Benchmarks (C++20 BP+OSD-0 on Stim DEMs)

Full gate-level depolarizing noise circuits sampled in **Stim 1.16** and decoded directly on projected CSS Detector Error Models using our native C++20 bit-packed Min-Sum BP + OSD-0 decoder (`3,000` shots/point; reproducible via `python scripts/plot_stim_benchmarks.py`, raw data in [`docs/stim_benchmark_results.json`](docs/stim_benchmark_results.json)):

![Stim Circuit-Level X-Memory Benchmarks](docs/circuit_threshold_benchmark.png)

Key empirical takeaways from the circuit-level sweep:
- **Anti-hook suppression on Odd 3D Lens `[[81, 3, 5]]`:** Our conflict-free anti-hook schedule (paired-axis Z-plaquettes preserving full $d_Z^{\text{circ}} = 5$ in X-memory + palindromic weight-6 X-stars) cuts block logical error rate by **`2.13x`** at $p = 5\times 10^{-4}$ (`0.00767` vs. `0.01633` for a naive corner-interleaved Z-schedule with $d_Z^{\text{circ}} = 3$) and pushes per-qubit-per-round error $\varepsilon_L$ below physical break-even at $p \le 5\times 10^{-4}$.
- **Sub-threshold performance of Non-Abelian $D_6 \times \mathbb{Z}_4$ `[[96, 8, 8]]`:** Even over `R = 8` full syndrome-extraction rounds (vs. `R = 6` on IBM BB `[[72, 12, 6]]`), at $p = 5\times 10^{-4}$ `[[96, 8, 8]]` reaches $p_L = 6.7\times 10^{-4}$ and $\varepsilon_L = 1.0\times 10^{-5}$ per logical qubit per round (**`50x`** below physical noise and **`2.8x`** below IBM BB `[[72, 12, 6]]` at $p = 5\times 10^{-4}$).
- **Single-shot Z-memory (`lens81_d5_Zmem_singleshot_R1.stim`):** At $p = 0.002$, `R = 1` achieves **`0 / 2,000` logical errors** with `99.0%` pure BP convergence in **`39 µs/shot`**.

---

## 5-Second Reproducible Verification (`scripts/verify_all_2min.py`)

Any reviewer can compile the C++20 library, re-certify every exact distance, verify all 7 `.stim` circuits, and run 40,000 C++20 BP+OSD-0 decoding shots in **< 5 seconds** (only `g++`/`clang++` + `numpy` required):

```bash
# Linux / macOS
make test
make verify

# Windows (PowerShell — auto-compiles lens_qec.dll via clang++ or g++)
$env:PYTHONPATH = "python"
python scripts/verify_all_2min.py
python tests/test_qec_suite.py

# Or run the all-in-one Windows PowerShell script:
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

Full **Stim** circuit-level DEM verification and plot regeneration:

```bash
pip install stim matplotlib
PYTHONPATH=python python scripts/verify_all_2min.py --stim-shots 2000 --p-circ 0.001
PYTHONPATH=python python scripts/plot_stim_benchmarks.py --shots 3000
```

---

## Certified Results (Reproduced by `scripts/verify_all_2min.py`)

### 1. Exact Minimum-Distance Proofs (Zero ISD Heuristics / Zero `<=` Bounds)

| Code Family | Algebraic Construction | Exact Proof Method (C++20) | Certified Distance | Typical Runtime | Explicit Logical Witness |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Odd 3D Lens `[[81, 3, 5]]`** | $\mathbb{Z}_{27}$, shifts `(1, 4, 10)` | Exhaustive brute-force over all $\sum_{w=1}^4 \binom{81}{w} = 1{,}752{,}381$ vectors (zero symmetry) + Cayley DFS | **$d_Z = 5$ EXACT**<br>*(X-witness $w=14$, MILP-checked)* | `1–3 ms` | `[0, 1, 2, 3, 27]` |
| **Odd 3D Lens `[[153, 3, 6]]`** | $\mathbb{Z}_{51}$, shifts `(1, 6, 16)` | Exhaustive Meet-in-the-Middle over all $w \le 5$ (zero symmetry) + Cayley DFS | **$d_Z = 6$ EXACT** | `45–75 ms` | `[0, 1, 2, 105, 121, 137]` |
| **Non-Abelian 2BGA `[[96, 8, 8]]`** | $D_6 \times \mathbb{Z}_4$ ($\vert G\vert=48$), $A=1+rz+sz$, $B=1+rz^3+r^5z^3$ | Verified 384-element transitive automorphism group (`reps=[0,48]`) + exact MITM over all $w \le 7$ | **$d_Z = 8$ EXACT**<br>**$d_X = 8$ EXACT** | `18–47 ms` ($Z$)<br>`18–30 ms` ($X$) | `Z`: `[0, 18, 21, 25, 27, 50, 71, 76]`<br>`X`: `[2, 10, 25, 28, 33, 63, 75, 76]` |
| **IBM BB `[[72, 12, 6]]`** *(baseline)* | $\mathbb{Z}_6 \times \mathbb{Z}_6$ | Exhaustive MITM over all $w \le 5$ (zero symmetry) | **$d_Z \ge 6$ EXACT** | `~5 ms` | *(baseline cross-check)* |

### 2. Depth-2 Transversal CCZ & Anti-Hook Schedule Audits
- **Single-block cancellation proof & 3-copy transversal CCZ:** On a single `[[81, 3, 5]]` block, the 6-permutation Alexander-Whitney cup-product circuit cancels modulo 2 ($U_L = I$). Across **3 copies (`3 × 81 = 243` physical qubits vs. `1,125` in 3D Cubic Toric — `4.63x` reduction)**, the transversal CCZ has physical depth **2**, preserves the code space exactly, implements all 6 $S_3$ logical CCZ triples, and achieves exact fault-tolerant distance **$d_{\text{FT}}(\text{CCZ}) = 3$** under single-block $X \to CZ$ propagation (and `3 × 153 = 459` qubits vs. `1,944` Toric, `4.24x` reduction, with $d_{\text{FT}} \ge 3$ exact for `[[153, 3, 6]]`).
- **Dual-sector anti-hook certification on `[[81, 3, 5]]`:**
  - *Weight-4 Z-plaquette hooks (X-memory / $d_Z$):* An interleaved corner order `(a, b, a, b)` drops Z-hook circuit distance from $5 \to 3$; our conflict-free paired-axis schedule `(a, a, b, b)` preserves full **$d_Z^{\text{circ}} = 5$ exact** (confirmed live in Stim above).
  - *Weight-6 star-supported hooks:* A naive axis-grouped 6-CNOT order `(0+, 0-, 1+, 1-, 2+, 2-)` drops worst-case star-hook distance from $5 \to 3$; our conflict-free palindromic schedule `(0+, 1+, 2+, 2-, 1-, 0-)` restores **$d^{\text{circ}} = 4$ exact** with zero qubit conflicts across all 6 parallel X-ticks and 4 parallel Z-ticks.

### 3. Single-Thread C++20 Min-Sum BP + Bit-Packed OSD-0 Performance (Code-Capacity, 5,000 shots/point)

| Code (Z-error / $H_X$) | $p = 0.01$ Block $p_L$ | $p = 0.01$ Per-Qubit $p_L/k$ | $p = 0.02$ Block $p_L$ | BP Convergence ($p=0.01$) | Mean Latency (1 thread) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Odd 3D Lens `[[81, 3, 5]]`** | `0.00520` | `0.001736` | `0.04780` | `95.1%` | **`2.9–5.5 µs/shot`** |
| **Odd 3D Lens `[[153, 3, 6]]`** | `0.00660` | `0.002205` | `0.05680` | `90.6%` | **`10.0–24.6 µs/shot`** |
| **Non-Abelian `D6xZ4 [[96, 8, 8]]`** | **`0.00040`** | **`0.000050`** | **`0.00780`** | **`99.4%`** | **`3.1–6.9 µs/shot`** |
| **IBM BB `[[72, 12, 6]]`** *(baseline)* | `0.00160` | `0.000133` | `0.01560` | `99.8%` | `1.7–2.2 µs/shot` |

> **Technical note on `[[153, 3, 6]]` vs. `[[81, 3, 5]]` under plain OSD-0:** At $p = 0.01$, `[[153, 3, 6]]` sits near the code-capacity crossing point because its block length is nearly $2\times$ larger ($n=153$ vs. $81$) and plain OSD-0 loses accuracy when BP fails to converge (`90.6%` vs. `95.1%`). At lower noise ($p \le 0.005$, 20k shots), `[[153, 3, 6]]` outperforms `[[81, 3, 5]]` (`p_L = 0.00085` vs. `0.00110` at $p=0.005$; `0.00005` vs. `0.00010` at $p=0.002$). Implementing higher-order **OSD-CS** and **serial/damped BP** in C++20 is a core goal of our v0.2 roadmap.
>
> **Unit-test guarantee:** `tests/test_qec_suite.py` exhaustively verifies 100% correction of **all 81 weight-1** and **all $\binom{81}{2} = 3{,}240$ weight-2** Z-errors on `[[81, 3, 5]]` (zero logical failures).

### 4. Exported & Deterministically Verified `.stim` Circuits (`stim_circuits/`)
All 7 exported circuits pass exact reverse-time Pauli flow verification (zero qubit conflicts, 100% noiseless determinism) and are verified live against `stim` in GitHub Actions CI:
- `lens81_d5_Xmem_grouped_R5.stim` (`2,430` CX, `486` dets, `3` obs)
- `lens81_d5_Xmem_palindromic_R5.stim` (`2,430` CX, `486` dets, `3` obs)
- `lens81_d5_Zmem_singleshot_R1.stim` (`486` CX, `162` dets, `3` obs)
- `lens153_d6_Xmem_palindromic_R6.stim` (`5,508` CX, `1,122` dets, `3` obs)
- `d6z4_96_d8_Xmem_R8.stim` (`4,608` CX, `768` dets, `8` obs)
- `ibm_bb72_d6_Xmem_R6.stim` (`2,592` CX, `432` dets, `12` obs)
- `toric375_d5_Xmem_palindromic_R5.stim` (`11,250` CX, `2,250` dets, `3` obs)

---

## Python API Quickstart

```python
import numpy as np
from odd_lens_qec import (
    build_3d_lens_code,
    build_d6z4_96_with_schedules,
    extract_logical_basis,
    MinSumBpOsdDecoder,
    certify_exact_distance_cpp,
)

# 1. Exact distance certification (no ISD heuristics)
Hx, Hz = build_3d_lens_code(27, 1, 4, 10)  # [[81, 3, 5]]
Lx = extract_logical_basis(Hx, Hz)
assert certify_exact_distance_cpp(Hx, Lx, max_w=4, use_pure_bf_le4=True)["found_w"] == 0
assert certify_exact_distance_cpp(Hx, Lx, max_w=5)["found_w"] == 5

# 2. Fast C++20 Min-Sum BP + Bit-Packed OSD-0 decoding
dec = MinSumBpOsdDecoder(Hx, error_rate=0.01, max_iter=30, alpha=0.625)
e = np.zeros(81, dtype=np.uint8)
e[[3, 17]] = 1
e_hat, bp_converged = dec.decode((Hx @ e) & 1, return_converged=True)
assert not np.any((Lx @ (e ^ e_hat)) & 1)
```

---

## Related Work

`odd-lens-qec` builds directly on established theoretical foundations in 3D topological codes, group-algebra qLDPC constructions, and open-source QEC software, and focuses on providing a **self-contained open-source engineering suite for exact algebraic certification, conflict-free anti-hook scheduling, deterministic Stim circuit generation, and real-time C++20 decoding**:

- **3D Topological Codes & Transversal Non-Clifford (CCZ / T) Gates:** A. Kubica and M. E. Beverland, *"Universal transversal gates with color codes: A simplified approach,"* Phys. Rev. A **91**, 032330 (2015); M. Vasmer and D. E. Browne, *"Three-dimensional surface codes: Transversal gates and fault-tolerant architectures,"* Phys. Rev. A **100**, 012312 (2019).
- **Two-Block Group Algebra (2BGA) & Bivariate Bicycle qLDPC Codes:** H.-K. Lin and L. P. Pryadko, *"Quantum two-block group algebra codes,"* Phys. Rev. A **109**, 022414 (2024), [arXiv:2306.16400](https://arxiv.org/abs/2306.16400); S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, and T. J. Yoder, *"High-threshold and low-overhead fault-tolerant quantum memory,"* Nature **627**, 778–782 (2024).
- **BP+OSD Decoding & Open-Source Circuit Simulation:** P. Panteleev and G. Kalachev, *"Degenerate Quantum LDPC Codes With Good Finite Length Performance,"* Quantum **5**, 585 (2021); J. Roffe et al., *"Decoding across the quantum low-density parity-check code landscape,"* Phys. Rev. Research **2**, 043423 (2020); C. Gidney, *"Stim: a fast stabilizer circuit simulator,"* Quantum **5**, 497 (2021).

---

## Open-Source Roadmap (3–6 Months)

`odd-lens-qec` v0.1.0 establishes the verified mathematical core, bit-packed C++20 engine, and Stim circuit generators. Planned milestones for v0.2–v1.0:

1. **Native `sinter.Decoder` Plugin & PyPI Wheels (`cibuildwheel`):** Ship `pip install odd-lens-qec` precompiled wheels for Linux, macOS, and Windows with drop-in `sinter` custom-decoder support for parallel circuit-level threshold sweeps.
2. **Higher-Order C++20 OSD-CS & Serial/Damped BP:** Extend `include/lens_qec.hpp` with combination-sweep OSD (`osd_cs` up to order 10), serial-schedule BP, multi-threaded batch decoding, and arbitrary-$m$ bitsets for the exact distance certifier.
3. **Expanded Circuit-Level Threshold Study & Code Search CLI:** Publish reproducible `stim` + `sinter` sweeps down to $p = 10^{-4}$ across 3D Lens, 3D Cubic Toric, Non-Abelian 2BGA, and IBM BB codes, plus an automated search/certification CLI and interactive Jupyter tutorials.

---

## Citation & Archival (Zenodo DOI)

`odd-lens-qec` v0.1.0 is archived on Zenodo with DOI **[10.5281/zenodo.24917152](https://doi.org/10.5281/zenodo.24917152)** (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{sampaio_2026_odd_lens_qec,
  author    = {Sampaio, Jo{\~a}o Vitor},
  title     = {odd-lens-qec: C++20 Min-Sum BP+OSD-0 Decoder, Exact Distance Certifier \& Stim Generators for Compact qLDPC Codes},
  version   = {v0.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24917152},
  url       = {https://doi.org/10.5281/zenodo.24917152}
}
```

## Repository Structure

```text
odd-lens-qec/
├── .github/workflows/ci.yml            # Cross-platform CI (Linux/macOS/Windows + live Stim DEM job)
├── include/lens_qec.hpp                # Header-only C++20 Min-Sum BP + Bit-Packed OSD-0 & Exact Distance Certifier
├── src/lens_qec_c_api.cpp              # C ABI exports (liblens_qec.so / .dylib / lens_qec.dll)
├── python/odd_lens_qec/
│   ├── __init__.py
│   ├── _native.py                      # Zero-dependency ctypes bridge
│   ├── codes.py                        # 3D Lens [[81,3,5]], [[153,3,6]], D6xZ4 [[96,8,8]], BB [[72,12,6]], Toric [[375,3,5]]
│   ├── decoder.py                      # MinSumBpOsdDecoder (uniform & Stim DEM channels) + C++20 distance certifier
│   ├── ccz_audit.py                    # Depth-2 transversal CCZ & exact d_FT = 3 audit
│   └── stim_export.py                  # Stim circuit generator + determinism prover + CSS-sector C++20 Stim DEM bridge
├── scripts/
│   ├── verify_all_2min.py              # Single-command (<5s) complete reproducibility & benchmark script
│   └── plot_stim_benchmarks.py         # Reproducible Stim circuit-level sweep & plot generator
├── docs/
│   ├── circuit_threshold_benchmark.png # Live Stim circuit-level benchmark plot (3,000 shots/pt)
│   └── stim_benchmark_results.json     # Raw JSON benchmark measurements
├── tests/test_qec_suite.py             # Unit tests (exact distances, 100% w<=2 correction, input checks, live Stim DEM)
├── stim_circuits/                      # 7 pre-verified .stim circuits ready for Stim/Sinter
├── CITATION.cff / .zenodo.json / Makefile / build_windows.ps1 / pyproject.toml / .gitignore / LICENSE
```

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
