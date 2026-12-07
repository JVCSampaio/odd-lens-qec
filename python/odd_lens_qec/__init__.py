"""
odd-lens-qec: Open-Source C++20 Min-Sum BP + OSD-0 Decoder, Exact Distance Certifier,
and Stim-Compatible Generators for Odd-Order 3D Lens-Space & Non-Abelian 2BGA qLDPC Codes.
"""
from .codes import (
    rank_mod2,
    nullspace_mod2,
    extract_logical_basis,
    build_3d_lens_code,
    build_lens_schedules,
    build_3d_cubic_toric_with_schedules,
    build_d6z4_96_with_schedules,
    verify_d6z4_automorphism_orbits,
    build_ibm_bb72_with_schedules,
    certify_exact_dZ_cayley,
    certify_hook_circuit_distance_N27,
    certify_z_plaquette_hook_distance_N27,
)
from .decoder import (
    MinSumBpOsdDecoder,
    certify_exact_distance_cpp,
    verify_logical_witness,
)
from .ccz_audit import audit_ccz_and_ft
from .stim_export import (
    generate_stim_circuit_text,
    verify_stim_syntax_and_determinism,
    decode_stim_circuit_with_cpp_bposd,
)

__version__ = "0.1.0"
__all__ = [
    "rank_mod2", "nullspace_mod2", "extract_logical_basis",
    "build_3d_lens_code", "build_lens_schedules", "build_3d_cubic_toric_with_schedules",
    "build_d6z4_96_with_schedules", "verify_d6z4_automorphism_orbits",
    "build_ibm_bb72_with_schedules", "certify_exact_dZ_cayley",
    "certify_hook_circuit_distance_N27", "certify_z_plaquette_hook_distance_N27",
    "MinSumBpOsdDecoder", "certify_exact_distance_cpp", "verify_logical_witness",
    "audit_ccz_and_ft",
    "generate_stim_circuit_text", "verify_stim_syntax_and_determinism", "decode_stim_circuit_with_cpp_bposd",
]
