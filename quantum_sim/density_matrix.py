"""密度矩阵模拟器 + 噪声模型。

与 StateVectorSimulator（纯态）不同，这里用密度矩阵 ρ（2^n × 2^n）描述混合态，
支持 Kraus 噪声信道（退极化、振幅阻尼、相位阻尼、比特/相位翻转）。

内存 O(4^n)，CPU 上约支持 12~13 qubit，GPU 上约 14 qubit。
"""
import string

import numpy as np

from . import gates
from .statevector import bitstring


class DensityMatrixSimulator:
    """密度矩阵模拟器，支持混合态与噪声信道。"""

    MAX_QUBITS = 14

    def __init__(self, n_qubits: int):
        if not isinstance(n_qubits, int) or not (1 <= n_qubits <= self.MAX_QUBITS):
            raise ValueError(f"量子比特数需为 1~{self.MAX_QUBITS} 的整数，收到 {n_qubits}")
        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits
        self.reset()

    def reset(self) -> None:
        self.rho = np.zeros((self.dim, self.dim), dtype=complex)
        self.rho[0, 0] = 1.0

    def _apply_matrix(self, rho, matrix, qubit_axes):
        """对 rho 的指定轴作用 matrix（收缩旧轴、产生新轴），返回新矩阵。"""
        T = np.asarray(rho).reshape((2,) * (2 * self.n_qubits))
        k = len(qubit_axes)
        U = np.asarray(matrix, dtype=complex).reshape((2,) * (2 * k))
        letters = list(string.ascii_letters)
        n2 = 2 * self.n_qubits
        in_labels = letters[:n2]
        out_labels = in_labels.copy()
        g_out = letters[n2: n2 + k]
        g_in = letters[n2 + k: n2 + 2 * k]
        for idx, q in enumerate(qubit_axes):
            out_labels[q] = g_out[idx]
            in_labels[q] = g_in[idx]
        sub = "".join(g_out + g_in) + "," + "".join(in_labels) + "->" + "".join(out_labels)
        T = np.einsum(sub, U, T)
        return T.reshape((self.dim, self.dim))

    def apply_gate(self, matrix, qubits):
        """酉门 U：ρ → U ρ U†。"""
        qubits = list(qubits) if isinstance(qubits, (list, tuple)) else [qubits]
        U = np.asarray(matrix, dtype=complex)
        n = self.n_qubits
        rho = self._apply_matrix(self.rho, U, qubits)
        rho = self._apply_matrix(rho, U.conj(), [n + q for q in qubits])
        self.rho = rho

    # ---------- 便捷门 ----------
    def h(self, q): self.apply_gate(gates.H, [q])
    def x(self, q): self.apply_gate(gates.X, [q])
    def y(self, q): self.apply_gate(gates.Y, [q])
    def z(self, q): self.apply_gate(gates.Z, [q])
    def rx(self, q, t): self.apply_gate(gates.RX(t), [q])
    def ry(self, q, t): self.apply_gate(gates.RY(t), [q])
    def rz(self, q, t): self.apply_gate(gates.RZ(t), [q])
    def cnot(self, c, t): self.apply_gate(gates.CNOT, [c, t])
    def cz(self, c, t): self.apply_gate(gates.CZ, [c, t])
    def swap(self, a, b): self.apply_gate(gates.SWAP, [a, b])
    def ccx(self, c1, c2, t): self.apply_gate(gates.CCX, [c1, c2, t])

    def run(self, circuit):
        for name, qubits, params in circuit.instructions:
            self._dispatch(name, qubits, params)
        return self

    def _dispatch(self, name, qubits, params):
        q = qubits[0]
        if name == "H": self.h(q)
        elif name == "X": self.x(q)
        elif name == "Y": self.y(q)
        elif name == "Z": self.z(q)
        elif name == "RX": self.rx(q, params["theta"])
        elif name == "RY": self.ry(q, params["theta"])
        elif name == "RZ": self.rz(q, params["theta"])
        elif name == "CNOT": self.cnot(qubits[0], qubits[1])
        elif name == "CZ": self.cz(qubits[0], qubits[1])
        elif name == "SWAP": self.swap(qubits[0], qubits[1])
        elif name == "CCX": self.ccx(qubits[0], qubits[1], qubits[2])
        else: raise ValueError(f"未知门: {name}")

    # ---------- 噪声信道（Kraus 算符） ----------
    def apply_kraus(self, kraus_ops, qubit):
        """Kraus 信道：ρ → Σ_i K_i ρ K_i†。kraus_ops 为 2x2 算符列表。"""
        n = self.n_qubits
        rho_new = np.zeros_like(self.rho)
        for K in kraus_ops:
            term = self._apply_matrix(self.rho, K, [qubit])
            term = self._apply_matrix(term, K.conj(), [n + qubit])
            rho_new += term
        self.rho = rho_new

    def depolarizing(self, qubit, p):
        """退极化信道，p 为出错概率。"""
        sq = np.sqrt(p / 4.0)
        self.apply_kraus([
            np.sqrt(1.0 - 3.0 * p / 4.0) * gates.I,
            sq * gates.X, sq * gates.Y, sq * gates.Z,
        ], qubit)

    def amplitude_damping(self, qubit, gamma):
        """振幅阻尼（能量弛豫，T1 型），gamma 为衰减概率。"""
        self.apply_kraus([
            np.array([[1, 0], [0, np.sqrt(1.0 - gamma)]], dtype=complex),
            np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
        ], qubit)

    def phase_damping(self, qubit, gamma):
        """相位阻尼（纯退相干，T2 型），gamma 为相位丢失概率。"""
        self.apply_kraus([
            np.array([[1, 0], [0, np.sqrt(1.0 - gamma)]], dtype=complex),
            np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex),
        ], qubit)

    def bit_flip(self, qubit, p):
        self.apply_kraus([np.sqrt(1.0 - p) * gates.I, np.sqrt(p) * gates.X], qubit)

    def phase_flip(self, qubit, p):
        self.apply_kraus([np.sqrt(1.0 - p) * gates.I, np.sqrt(p) * gates.Z], qubit)

    def bit_phase_flip(self, qubit, p):
        self.apply_kraus([np.sqrt(1.0 - p) * gates.I, np.sqrt(p) * gates.Y], qubit)

    # ---------- 测量 / 性质 ----------
    def probabilities(self):
        return np.real(np.diag(self.rho))

    def measure(self, shots=1024, seed=None):
        probs = np.clip(self.probabilities(), 0.0, None)
        probs = probs / probs.sum()
        rng = np.random.default_rng(seed)
        samples = rng.choice(self.dim, size=int(shots), p=probs)
        counts = {}
        for m in samples:
            key = bitstring(int(m), self.n_qubits)
            counts[key] = counts.get(key, 0) + 1
        return counts, probs

    def purity(self):
        """纯度 Tr(ρ²)，1 为纯态，<1 为混合态。"""
        return float(np.real(np.trace(self.rho @ self.rho)))

    def reduced_density_matrix(self, keep_qubits):
        """对指定 qubits 求偏迹，返回约化密度矩阵（2^k × 2^k）。"""
        keep = sorted(set(int(q) for q in keep_qubits))
        n = self.n_qubits
        k = len(keep)
        T = self.rho.reshape((2,) * (2 * n))
        letters = list(string.ascii_letters)
        row_label = []
        col_label = []
        next_letter = 0
        for q in range(n):
            if q in keep:
                row_label.append(letters[next_letter]); next_letter += 1
                col_label.append(letters[next_letter]); next_letter += 1
            else:
                # 被偏迹的 qubit：行/列用同一标签 → 求迹（对角求和）
                row_label.append(letters[next_letter])
                col_label.append(letters[next_letter])
                next_letter += 1
        in_labels = row_label + col_label
        out_labels = [row_label[q] for q in keep] + [col_label[q] for q in keep]
        sub = "".join(in_labels) + "->" + "".join(out_labels)
        T = np.einsum(sub, T)
        return T.reshape((1 << k, 1 << k))

