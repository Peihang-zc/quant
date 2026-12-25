"""量子门矩阵（复矩阵，dtype=complex128）。

约定：
- 单比特门按 |0⟩, |1⟩ 基矢排列。
- 两比特门（CNOT / CZ / SWAP）按 |00⟩, |01⟩, |10⟩, |11⟩ 排列，
  其中第一个比特为控制比特（高位置）。
"""
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
H = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
S = np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
T = np.array([[1.0, 0.0], [0.0, np.exp(1j * np.pi / 4.0)]], dtype=complex)


def RX(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def RY(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=complex)


def RZ(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-1j * theta / 2.0), 0.0], [0.0, np.exp(1j * theta / 2.0)]],
        dtype=complex,
    )


def Phase(phi: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)


def CP(phi: float) -> np.ndarray:
    """受控相位门（控制比特为高位置），diag(1, 1, 1, e^{i·phi})。"""
    return np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, np.exp(1j * phi)]],
        dtype=complex,
    )


# 两比特门（控制比特为高位置，即矩阵的第一个比特）
CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
)
CZ = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=complex
)
SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)


def U3(theta: float, phi: float, lam: float) -> np.ndarray:
    """通用单比特门 U(θ, φ, λ)。"""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array(
        [[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
        dtype=complex,
    )


def RXX(theta: float) -> np.ndarray:
    """exp(-i θ/2 X⊗X)。"""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array(
        [[c, 0, 0, -1j * s], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [-1j * s, 0, 0, c]],
        dtype=complex,
    )


def RYY(theta: float) -> np.ndarray:
    """exp(-i θ/2 Y⊗Y)。"""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array(
        [[c, 0, 0, 1j * s], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [1j * s, 0, 0, c]],
        dtype=complex,
    )


def RZZ(theta: float) -> np.ndarray:
    """exp(-i θ/2 Z⊗Z)。"""
    return np.diag(
        [
            np.exp(-1j * theta / 2.0),
            np.exp(1j * theta / 2.0),
            np.exp(1j * theta / 2.0),
            np.exp(-1j * theta / 2.0),
        ]
    ).astype(complex)


def CU(U: np.ndarray) -> np.ndarray:
    """受控单比特门：|0⟩⟨0|⊗I + |1⟩⟨1|⊗U（控制为高位置）。"""
    U = np.asarray(U, dtype=complex)
    out = np.zeros((4, 4), dtype=complex)
    out[:2, :2] = np.eye(2, dtype=complex)
    out[2:, 2:] = U
    return out


# 三比特门（矩阵基矢 |abc⟩，a 为最高位）
CCX = np.eye(8, dtype=complex)  # Toffoli：控制 a,b 均为 1 时翻转 c
CCX[6, 6], CCX[6, 7], CCX[7, 7], CCX[7, 6] = 0, 1, 0, 1

CSWAP = np.eye(8, dtype=complex)  # Fredkin：控制 a 为 1 时交换 b,c
CSWAP[5, 5], CSWAP[5, 6], CSWAP[6, 6], CSWAP[6, 5] = 0, 1, 0, 1
