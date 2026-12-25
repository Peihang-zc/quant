"""量子纠错层 · 码定义。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SurfaceCode:
    """旋转表面码（rotated surface code）。

    - distance：码距 d，逻辑错误率随 d 增大而指数下降（阈值定理的核心）。
    - memory_basis："Z"（Z 基存储，纠 X 错误）或 "X"。
    - 数据比特 d² 个，辅助比特 d²-1 个，共 2d²-1 个物理比特。
    """

    distance: int
    memory_basis: str = "Z"

    def __post_init__(self):
        if self.distance < 2:
            raise ValueError("码距至少为 2")
        if self.memory_basis.upper() not in ("Z", "X"):
            raise ValueError("memory_basis 需为 Z 或 X")

    @property
    def n_data_qubits(self) -> int:
        return self.distance ** 2

    @property
    def n_ancilla_qubits(self) -> int:
        return self.distance ** 2 - 1

    @property
    def n_physical_qubits(self) -> int:
        return self.n_data_qubits + self.n_ancilla_qubits

    def stim_code_name(self) -> str:
        """对应的 stim 内置码名。"""
        return f"surface_code:rotated_memory_{self.memory_basis.lower()}"


@dataclass(frozen=True)
class ColorCode:
    """色码（QuEra 2023 使用的另一种拓扑码）。stim 内置 color_code:memory_xyz。"""

    distance: int

    @property
    def stim_code_name(self) -> str:
        return "color_code:memory_xyz"


@dataclass(frozen=True)
class RepetitionCode:
    """一维重复码（最简纠错码，用于教学/基线）。"""

    distance: int

    @property
    def stim_code_name(self) -> str:
        return "repetition_code:memory"
