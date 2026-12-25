"""对标验证层：验证我们的封装与工业标准（Pulser）一致，并提供标准基准场景。"""
from .pulser_consistency import verify_wrapper_matches_pulser
from .scenarios import single_atom_rabi, blockade_bell, afm_state_preparation

__all__ = [
    "verify_wrapper_matches_pulser",
    "single_atom_rabi", "blockade_bell", "afm_state_preparation",
]
