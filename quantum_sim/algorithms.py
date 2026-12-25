"""量子算法：Grover 搜索、QAOA（MaxCut）、VQE。"""
import string

import numpy as np

from . import gates
from .statevector import StateVectorSimulator


# ================= Grover 搜索 =================
def grover_search(n_qubits, marked, shots=1024, backend="numpy", seed=None):
    """Grover 搜索：marked 为目标基矢整数列表。返回 (counts, probs, sim)。

    迭代次数 ≈ ⌊π/4 · √(N/M)⌋，M 为目标个数。
    """
    sim = StateVectorSimulator(n_qubits, backend=backend)
    for q in range(n_qubits):
        sim.h(q)
    N = 1 << n_qubits
    iters = max(1, int(np.floor(np.pi / 4.0 * np.sqrt(N / max(1, len(marked))))))
    for _ in range(iters):
        for m in marked:
            sim.state[m] *= -1          # 相位 oracle：标记态翻转相位
        for q in range(n_qubits):
            sim.h(q)
        sim.state[0] *= -1              # 扩散算子 2|s⟩⟨s|-I = H^⊗n (2|0⟩⟨0|-I) H^⊗n
        for q in range(n_qubits):
            sim.h(q)
    counts, probs = sim.measure(shots=shots, seed=seed)
    return counts, probs, sim


# ================= 泡利算符工具 =================
def parse_pauli_string(s):
    """解析 'Z0X1Y2' 或 'I' → [(qubit, 'Z'), ...]。"""
    s = s.strip().upper()
    if s == "I":
        return []
    ops = []
    i = 0
    while i < len(s):
        p = s[i]
        if p not in "XYZ":
            raise ValueError(f"非法泡利串: {s}")
        i += 1
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        ops.append((int(s[i:j]), p))
        i = j
    return ops


def apply_single_pauli(state, qubit, pauli):
    """把单比特泡利门作用到态矢量，返回新态（numpy）。"""
    n = int(round(np.log2(len(state))))
    g = {"X": gates.X, "Y": gates.Y, "Z": gates.Z}[pauli]
    T = np.asarray(state, dtype=complex).reshape((2,) * n)
    U = np.asarray(g, dtype=complex).reshape((2, 2))
    letters = list(string.ascii_letters)
    in_labels = letters[:n]
    out_labels = in_labels.copy()
    gi, gj = letters[n], letters[n + 1]
    out_labels[qubit] = gi
    in_labels[qubit] = gj
    sub = f"{gi}{gj}," + "".join(in_labels) + "->" + "".join(out_labels)
    T = np.einsum(sub, U, T)
    return T.reshape(-1)


def pauli_expectation(state, pauli_ops):
    """⟨ψ|P|ψ⟩，pauli_ops 为 [(qubit, 'X'/'Y'/'Z'), ...]。"""
    psi = np.asarray(state, dtype=complex).copy()
    for q, p in pauli_ops:
        psi = apply_single_pauli(psi, q, p)
    return float(np.real(np.vdot(np.asarray(state), psi)))


def hamiltonian_expectation(state, hamiltonian, n_qubits):
    """hamiltonian: [(coeff, 'Z0X1'), ...] → ⟨ψ|H|ψ⟩。"""
    E = 0.0
    for coeff, pstr in hamiltonian:
        E += coeff * pauli_expectation(state, parse_pauli_string(pstr))
    return E


# ================= QAOA（MaxCut） =================
def maxcut_expectation(sim, edges):
    """给定态矢量的 MaxCut 期望 cut = Σ_{(i,j)} (1 - ⟨Z_i Z_j⟩)/2。"""
    state = sim.statevector()
    probs = np.abs(state) ** 2
    n = sim.n_qubits
    idx = np.arange(1 << n)
    total = 0.0
    for i, j in edges:
        bi = (idx >> (n - 1 - i)) & 1
        bj = (idx >> (n - 1 - j)) & 1
        sign = 1.0 - 2.0 * ((bi + bj) & 1)  # (-1)^(bi⊕bj)
        total += (1.0 - float(np.sum(sign * probs))) / 2.0
    return total


def qaoa_maxcut(edges, n_qubits, p=1, backend="numpy", maxiter=100, seed=None):
    """QAOA 解 MaxCut。返回 (scipy.OptimizeResult, 最优参数, 最优 cut 值)。"""
    from scipy.optimize import minimize
    edges = [tuple(sorted(e)) for e in edges]

    def objective(params):
        gammas, betas = params[:p], params[p:]
        sim = StateVectorSimulator(n_qubits, backend=backend)
        for q in range(n_qubits):
            sim.h(q)
        for layer in range(p):
            for (i, j) in edges:
                sim.rzz(i, j, 2.0 * gammas[layer])
            for q in range(n_qubits):
                sim.rx(q, 2.0 * betas[layer])
        return -maxcut_expectation(sim, edges)

    rng = np.random.default_rng(seed)
    init = rng.uniform(0.1, 0.5, size=2 * p)
    res = minimize(objective, init, method="COBYLA", options={"maxiter": maxiter})
    return res, res.x, -res.fun


# ================= VQE =================
def vqe(hamiltonian, ansatz, n_qubits, init_params, maxiter=200):
    """VQE：最小化 ⟨ψ(θ)|H|ψ(θ)⟩，返回 (scipy.OptimizeResult, 最优能量)。

    hamiltonian: [(coeff, 'Z0X1'), ...]；ansatz(params) -> Circuit。
    """
    from scipy.optimize import minimize

    def energy(params):
        sim = StateVectorSimulator(n_qubits).run(ansatz(params))
        return hamiltonian_expectation(sim.statevector(), hamiltonian, n_qubits)

    res = minimize(energy, np.asarray(init_params, dtype=float), method="COBYLA",
                   options={"maxiter": maxiter})
    return res, res.fun
