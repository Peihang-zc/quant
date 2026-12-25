"""本地量子计算机模拟器（中性原子平台风格 · MVP）。

包含：
- StateVectorSimulator : 从零实现的态矢量模拟器（NumPy），支持 2~20 qubit
- Circuit / parse_circuit : 轻量电路表示与字符串解析
- AtomRegister / RydbergSimulator : 中性原子寄存器与里德堡哈密顿量模拟
- QiskitBackend : 可选 Qiskit + Qiskit Aer 后端封装
- examples : 内置示例（Bell 态、GHZ 态、里德堡阻塞）

比特序约定：qubit 0 为最高位（比特串最左边），
基矢整数 index = Σ_i b_i · 2^(n-1-i)。
"""

from .gates import H, X, Y, Z, CNOT, CZ, SWAP, RX, RY, RZ, CP, U3, RXX, RYY, RZZ, CCX, CSWAP
from .circuit import Circuit, parse_circuit
from .statevector import StateVectorSimulator, sample_counts, bitstring
from .density_matrix import DensityMatrixSimulator
from .neutral_atom import AtomRegister, RydbergSimulator, DEFAULT_C6
from .backends import QiskitBackend
from . import examples
from . import shor
from . import algorithms
from . import qasm
from . import visualization
from . import hardware
from . import platform
from . import qec
from . import benchmark
from .factory import NeutralAtomPlatform, PlatformReport

__version__ = "0.3.0"

__all__ = [
    "H", "X", "Y", "Z", "CNOT", "CZ", "SWAP", "RX", "RY", "RZ", "CP",
    "U3", "RXX", "RYY", "RZZ", "CCX", "CSWAP",
    "Circuit", "parse_circuit",
    "StateVectorSimulator", "DensityMatrixSimulator", "sample_counts", "bitstring",
    "AtomRegister", "RydbergSimulator", "DEFAULT_C6",
    "QiskitBackend", "examples", "shor", "algorithms", "qasm", "visualization",
    "hardware", "platform", "qec", "benchmark",
    "NeutralAtomPlatform", "PlatformReport",
    "__version__",
]
