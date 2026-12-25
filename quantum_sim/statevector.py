"""从零实现的态矢量量子模拟器（NumPy）。

约定：
- 量子比特编号 0..n-1，比特串从左到右对应 qubit 0..n-1（qubit 0 为最高位）。
- 基矢整数 index = Σ_i b_i · 2^(n-1-i)。
"""
import string

import numpy as np

from . import gates


def bitstring(index: int, n_qubits: int) -> str:
    """把基矢整数转成 n 位二进制串（qubit 0 在左边）。"""
    return format(int(index), f"0{n_qubits}b")


def sample_counts(state, shots: int, seed=None):
    """按 |振幅|² 概率采样，返回 (counts: dict[str, int], probabilities: ndarray)。"""
    probs = np.abs(np.asarray(state, dtype=complex)) ** 2
    probs = probs / probs.sum()
    dim = probs.shape[0]
    n_qubits = int(round(np.log2(dim)))
    rng = np.random.default_rng(seed)
    samples = rng.choice(dim, size=int(shots), p=probs)
    counts = {}
    for m in samples:
        key = bitstring(int(m), n_qubits)
        counts[key] = counts.get(key, 0) + 1
    return counts, probs


class StateVectorSimulator:
    """态矢量模拟器，支持 1~20 个量子比特。"""

    MAX_QUBITS = 28

    def __init__(self, n_qubits: int, backend: str = "numpy", dtype: str = "complex128"):
        if not isinstance(n_qubits, int) or not (1 <= n_qubits <= self.MAX_QUBITS):
            raise ValueError(f"量子比特数需为 1~{self.MAX_QUBITS} 的整数，收到 {n_qubits}")
        if backend in ("numpy", "cpu"):
            self.xp = np
        elif backend in ("cupy", "gpu"):
            import cupy
            self.xp = cupy
        else:
            raise ValueError(f"未知后端: {backend}（可选 numpy / cupy）")
        if dtype == "complex64":
            self.dtype = self.xp.complex64
        elif dtype in ("complex128", "complex"):
            self.dtype = self.xp.complex128
        else:
            raise ValueError(f"未知 dtype: {dtype}（可选 complex64 / complex128）")
        self.backend = "gpu" if self.xp is not np else "cpu"
        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits
        self.reset()

    def reset(self) -> None:
        self.state = self.xp.zeros(self.dim, dtype=self.dtype)
        self.state[0] = 1.0

    def statevector(self):
        """返回 numpy 态矢量（用于 CPU 对比 / 导出）。"""
        return self.xp.asnumpy(self.state) if self.xp is not np else self.state

    # ---------- 通用门作用（einsum，避免构造 2^n x 2^n 大矩阵） ----------
    def apply_gate(self, matrix, qubits):
        qubits = list(qubits) if isinstance(qubits, (list, tuple)) else [qubits]
        k = len(qubits)
        if k < 1:
            raise ValueError("至少需要一个量子比特")
        T = self.state.reshape((2,) * self.n_qubits)
        U = self.xp.asarray(matrix, dtype=self.dtype).reshape((2,) * (2 * k))
        letters = list(string.ascii_letters)
        in_labels = letters[: self.n_qubits]
        out_labels = in_labels.copy()
        g_out = letters[self.n_qubits: self.n_qubits + k]
        g_in = letters[self.n_qubits + k: self.n_qubits + 2 * k]
        for idx, q in enumerate(qubits):
            out_labels[q] = g_out[idx]
            in_labels[q] = g_in[idx]
        sub = "".join(g_out + g_in) + "," + "".join(in_labels) + "->" + "".join(out_labels)
        T = self.xp.einsum(sub, U, T)
        self.state = T.reshape(-1)

    # ---------- 单比特门 ----------
    def h(self, q):
        self.apply_gate(gates.H, [q])

    def x(self, q):
        self.apply_gate(gates.X, [q])

    def y(self, q):
        self.apply_gate(gates.Y, [q])

    def z(self, q):
        self.apply_gate(gates.Z, [q])

    def rx(self, q, theta):
        self.apply_gate(gates.RX(theta), [q])

    def ry(self, q, theta):
        self.apply_gate(gates.RY(theta), [q])

    def rz(self, q, theta):
        self.apply_gate(gates.RZ(theta), [q])

    def p(self, q, phi):
        self.apply_gate(gates.Phase(phi), [q])

    # ---------- 两比特门 ----------
    def cp(self, a, b, phi):
        self.apply_gate(gates.CP(phi), [a, b])
    def cnot(self, control, target):
        self.apply_gate(gates.CNOT, [control, target])

    def cz(self, control, target):
        self.apply_gate(gates.CZ, [control, target])

    def swap(self, a, b):
        self.apply_gate(gates.SWAP, [a, b])

    def u(self, q, theta, phi, lam):
        self.apply_gate(gates.U3(theta, phi, lam), [q])

    def rxx(self, a, b, theta):
        self.apply_gate(gates.RXX(theta), [a, b])

    def ryy(self, a, b, theta):
        self.apply_gate(gates.RYY(theta), [a, b])

    def rzz(self, a, b, theta):
        self.apply_gate(gates.RZZ(theta), [a, b])

    def cu(self, control, target, matrix):
        self.apply_gate(gates.CU(matrix), [control, target])

    # ---------- 三比特门 ----------
    def ccx(self, c1, c2, t):
        self.apply_gate(gates.CCX, [c1, c2, t])

    def cswap(self, c, a, b):
        self.apply_gate(gates.CSWAP, [c, a, b])

    # ---------- 受控置换（用于 Shor 等算法的模乘） ----------
    def apply_controlled_permutation(self, control, target_qubits, perm_func):
        """受控置换：当 control 为 |1⟩ 时，对 target_qubits 施加值域置换 perm_func。

        perm_func 接收一个 int64 数组（target 值），返回同形状的新值数组。
        该方法通过位运算直接对态矢量做置换，等价于一个酉门，且不构造大矩阵。
        """
        n = self.n_qubits
        idx = self.xp.arange(1 << n, dtype=self.xp.int64)
        cbit = (idx >> (n - 1 - control)) & 1
        target_qubits = list(target_qubits)
        L = len(target_qubits)
        # 提取 target 值 y
        y = self.xp.zeros(1 << n, dtype=self.xp.int64)
        for k, t in enumerate(target_qubits):
            y |= ((idx >> (n - 1 - t)) & 1) << (L - 1 - k)
        yp = self.xp.asarray(perm_func(y), dtype=self.xp.int64)
        # 构造新索引：先清空 target 位，再写入新值
        clear_mask = self.xp.int64(0)
        for t in target_qubits:
            clear_mask |= self.xp.int64(1) << (n - 1 - t)
        new_idx = idx & (~clear_mask)
        for k, t in enumerate(target_qubits):
            new_idx |= ((yp >> (L - 1 - k)) & 1) << (n - 1 - t)
        perm_index = self.xp.where(cbit == 1, new_idx, idx)
        self.state = self.state[perm_index]

    # ---------- 电路执行 ----------
    def run(self, circuit):
        for name, qubits, params in circuit.instructions:
            self._dispatch(name, qubits, params)
        return self

    def _dispatch(self, name, qubits, params):
        q = qubits[0]
        if name == "H":
            self.h(q)
        elif name == "X":
            self.x(q)
        elif name == "Y":
            self.y(q)
        elif name == "Z":
            self.z(q)
        elif name == "RX":
            self.rx(q, params["theta"])
        elif name == "RY":
            self.ry(q, params["theta"])
        elif name == "RZ":
            self.rz(q, params["theta"])
        elif name == "P":
            self.p(q, params["phi"])
        elif name == "CP":
            self.cp(qubits[0], qubits[1], params["phi"])
        elif name == "CNOT":
            self.cnot(qubits[0], qubits[1])
        elif name == "CZ":
            self.cz(qubits[0], qubits[1])
        elif name == "SWAP":
            self.swap(qubits[0], qubits[1])
        elif name == "U3":
            self.u(q, params["theta"], params["phi"], params["lam"])
        elif name == "RXX":
            self.rxx(qubits[0], qubits[1], params["theta"])
        elif name == "RYY":
            self.ryy(qubits[0], qubits[1], params["theta"])
        elif name == "RZZ":
            self.rzz(qubits[0], qubits[1], params["theta"])
        elif name == "CCX":
            self.ccx(qubits[0], qubits[1], qubits[2])
        elif name == "CSWAP":
            self.cswap(qubits[0], qubits[1], qubits[2])
        else:
            raise ValueError(f"未知门: {name}")

    # ---------- 测量 ----------
    def probabilities(self):
        return self.xp.abs(self.state) ** 2

    def probability_dict(self):
        probs = self.xp.asnumpy(self.probabilities()) if self.xp is not np else self.probabilities()
        return {bitstring(i, self.n_qubits): float(p) for i, p in enumerate(probs)}

    def measure(self, shots: int = 1024, seed=None):
        if self.xp is not np:
            return sample_counts(self.xp.asnumpy(self.state), shots, seed)
        return sample_counts(self.state, shots, seed)

    def measure_qubits(self, qubits, shots=1024, seed=None):
        """测量指定的 qubits 子集，返回 {子集比特串: 次数}。"""
        qubits = sorted(set(int(q) for q in qubits))
        counts, _ = self.measure(shots=shots, seed=seed)
        result = {}
        for bs, cnt in counts.items():
            sub = "".join(bs[q] for q in qubits)
            result[sub] = result.get(sub, 0) + cnt
        return result
