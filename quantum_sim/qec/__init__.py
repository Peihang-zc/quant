"""量子纠错层：稳定子模拟 + 表面码/色码 + 解码器。

技术栈（对标工业界，Google/QuEra 同款）：
- stim：高效稳定子（Clifford）模拟器，内置表面码/色码/重复码生成
- pymatching：最小权完美匹配（MWPM）解码器

支持：表面码（rotated/unrotated）、色码、重复码；噪声模型（退极化）；
逻辑错误率 vs 码距 vs 物理错误率的阈值曲线。
"""
from .surface_code import SurfaceCode, ColorCode, RepetitionCode
from .simulator import StimSimulator, build_circuit
from .decoder import MWPMDecoder
from .threshold import logical_error_rate, threshold_scan

__all__ = [
    "SurfaceCode", "ColorCode", "RepetitionCode",
    "StimSimulator", "build_circuit",
    "MWPMDecoder", "logical_error_rate", "threshold_scan",
]
