"""Shor 算法：量子质因数分解（含经典前后处理）。

流程：
1. 经典归约：分解 N 归约为求随机基底 a 的模阶 r（a^r ≡ 1 mod N）。
2. 量子求阶（相位估计 QPE）：计数寄存器 m=2L 个 qubit + 目标寄存器 L 个 qubit，
   目标置 |1⟩，计数寄存器做 H，施加受控模乘 U^{2^j}，再逆 QFT，测量得 c ≈ s·2^m/r。
3. 连分数：从 c/2^m 的连分数逼近恢复阶 r。
4. 经典后处理：r 为偶数且 a^{r/2} ≠ ±1 (mod N) 时，gcd(a^{r/2} ∓ 1, N) 给因子。

实现说明：模乘 U_a 用「受控置换」直接作用于态矢量（位运算 + 花式索引），
是态矢量模拟器实现 Shor 的标准做法，避免把模乘分解成大量基本门。
"""
import math
import random

import numpy as np

from .circuit import Circuit
from .statevector import StateVectorSimulator


# ================= 数论工具 =================
def is_prime(n: int) -> bool:
    """Miller-Rabin 确定性素性测试（对 n < 3.3e24 精确）。"""
    if n < 2:
        return False
    small = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    for p in small:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2
    for a in small:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _integer_kth_root(n: int, k: int) -> int:
    if n < 2:
        return n
    lo, hi = 1, 1
    while hi ** k < n:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def perfect_power(n: int):
    """若 n = b^k (k>1, b<n)，返回 b；否则 None。"""
    for k in range(2, n.bit_length() + 1):
        b = _integer_kth_root(n, k)
        if b >= 2 and b ** k == n:
            return b
    return None


def integer_order(a: int, N: int) -> int:
    """经典求 a 模 N 的阶（O(N)，仅用于小 N 测试/对照）。"""
    if math.gcd(a, N) != 1:
        raise ValueError(f"gcd({a}, {N}) = {math.gcd(a, N)} != 1")
    for r in range(1, N):
        if pow(a, r, N) == 1:
            return r
    raise RuntimeError("未找到阶")


def continued_fraction(numerator: int, denominator: int, max_denominator: int):
    """返回 num/den 的连分数收敛子 (p, q) 列表，按 q 递增，q <= max_denominator。"""
    results = []
    a, b = numerator, denominator
    p2, p1 = 0, 1
    q2, q1 = 1, 0
    while b != 0:
        c = a // b
        a, b = b, a % b
        p = c * p1 + p2
        q = c * q1 + q2
        if q > max_denominator:
            break
        results.append((p, q))
        p2, p1 = p1, p
        q2, q1 = q1, q
    return results


# ================= QFT =================
def qft_matrix(n: int) -> np.ndarray:
    """QFT 矩阵（自然序，qubit 0 为最高位）。"""
    dim = 1 << n
    js = np.arange(dim)
    return np.exp(2j * np.pi * np.outer(js, js) / dim) / np.sqrt(dim)


def iqft_matrix(n: int) -> np.ndarray:
    return qft_matrix(n).conj().T


def qft_circuit(n: int) -> Circuit:
    """基于门电路（H + 受控相位 CP）的 QFT，与 qft_matrix 等价（自然序）。

    标准 H+CP 构造产生 bit-reversed 输出，末尾加 SWAP 层反转 qubit 顺序得自然序。
    """
    c = Circuit(n)
    for i in range(n):
        c.h(i)
        for j in range(i + 1, n):
            c.cp(j, i, np.pi / (1 << (j - i)))
    for i in range(n // 2):
        c.swap(i, n - 1 - i)
    return c


def iqft_circuit(n: int) -> Circuit:
    """逆 QFT 电路（先 SWAP 反转，再逆序、角度取负的 CP/H）。"""
    c = Circuit(n)
    for i in range(n // 2):
        c.swap(i, n - 1 - i)
    for i in range(n - 1, -1, -1):
        for j in range(n - 1, i, -1):
            c.cp(j, i, -np.pi / (1 << (j - i)))
        c.h(i)
    return c


# ================= 模乘置换 =================
def modular_multiplication_permutation(multiplier: int, N: int, L: int):
    """返回 target 寄存器值域置换函数：y<N 时 y→(multiplier·y) mod N，y≥N 不变。"""
    def perm(y):
        out = y.copy()
        mask = y < N
        out[mask] = (multiplier * y[mask]) % N
        return out
    return perm


# ================= 量子求阶 =================
def shor_order_finding(N: int, a: int, m: int = None, shots: int = 1, seed=None, backend: str = "numpy", dtype: str = "complex128"):
    """运行 Shor 量子求阶，返回测量到的计数寄存器整数值列表（长度 = shots）。"""
    if math.gcd(a, N) != 1:
        raise ValueError(f"a={a} 与 N={N} 不互素（gcd={math.gcd(a, N)}），可直接得因子")
    L = (N - 1).bit_length()
    if m is None:
        m = 2 * L
    sim = StateVectorSimulator(m + L, backend=backend, dtype=dtype)
    sim.x(m + L - 1)          # 目标寄存器置 |1⟩
    for c in range(m):        # 计数寄存器 H
        sim.h(c)
    for c in range(m):        # 受控模乘：control = 计数 qubit c，指数 j = m-1-c
        j = m - 1 - c
        multiplier = pow(a, 1 << j, N)  # a^{2^j} mod N
        sim.apply_controlled_permutation(
            c,
            list(range(m, m + L)),
            modular_multiplication_permutation(multiplier, N, L),
        )
    sim.run(iqft_circuit(m))   # 逆 QFT
    counts, _ = sim.measure(shots=shots, seed=seed)
    values = []
    for bs, cnt in counts.items():
        values.extend([int(bs[:m], 2)] * cnt)
    return values


def modular_multiplication_matrix(multiplier: int, N: int, L: int) -> np.ndarray:
    """模乘 U_a 的 2^L × 2^L 置换矩阵：|y⟩→|a·y mod N⟩（y<N），y≥N 不变。"""
    dim = 1 << L
    U = np.zeros((dim, dim), dtype=complex)
    for y in range(N):
        U[(multiplier * y) % N, y] = 1.0
    for y in range(N, dim):
        U[y, y] = 1.0
    return U


def shor_order_finding_gates(N: int, a: int, m: int = None, shots: int = 1,
                             seed=None, backend: str = "numpy", dtype: str = "complex128"):
    """门电路版 Shor 量子求阶（用真实受控模乘矩阵门，而非态矢量置换技巧）。

    与 shor_order_finding 物理等价，但门电路形态更「对标工业级」，
    且可指定 dtype=complex64 减少一半内存，以推到更大的 N。
    """
    if math.gcd(a, N) != 1:
        raise ValueError(f"a={a} 与 N={N} 不互素（gcd={math.gcd(a, N)}），可直接得因子")
    L = (N - 1).bit_length()
    if m is None:
        m = 2 * L
    sim = StateVectorSimulator(m + L, backend=backend, dtype=dtype)
    sim.x(m + L - 1)          # 目标寄存器置 |1⟩
    for c in range(m):        # 计数寄存器 H
        sim.h(c)
    for c in range(m):        # 受控模乘 U^{2^j}
        j = m - 1 - c
        U = modular_multiplication_matrix(pow(a, 1 << j, N), N, L)
        # 受控 U：block_diag(I, U)
        d = 1 << L
        CU = np.zeros((2 * d, 2 * d), dtype=complex)
        CU[:d, :d] = np.eye(d)
        CU[d:, d:] = U
        sim.apply_gate(CU, [c] + list(range(m, m + L)))
    sim.run(iqft_circuit(m))   # 逆 QFT
    counts, _ = sim.measure(shots=shots, seed=seed)
    values = []
    for bs, cnt in counts.items():
        values.extend([int(bs[:m], 2)] * cnt)
    return values


def shor_factor_gates(N: int, max_attempts: int = 20, shots: int = 8, seed=None,
                      backend: str = "numpy", dtype: str = "complex128"):
    """门电路版完整 Shor：分解 N，返回一个非平凡因子（或 None）。"""
    if N < 2:
        raise ValueError("N 必须 >= 2")
    if N % 2 == 0:
        return 2
    if is_prime(N):
        return None
    pp = perfect_power(N)
    if pp is not None:
        return pp
    for p in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]:
        if N % p == 0:
            return p
    rng = random.Random(seed)
    L = (N - 1).bit_length()
    m = 2 * L
    for _ in range(max_attempts):
        a = rng.randint(2, N - 1)
        g = math.gcd(a, N)
        if g > 1:
            return g
        values = shor_order_finding_gates(N, a, m=m, shots=shots,
                                          seed=rng.randint(0, 2 ** 31 - 1),
                                          backend=backend, dtype=dtype)
        for c in values:
            r = estimate_order(c, m, N, a)
            if r is None or r % 2 != 0:
                continue
            if pow(a, r, N) != 1:
                continue
            x = pow(a, r // 2, N)
            if (x + 1) % N == 0 or (x - 1) % N == 0:
                continue
            f = math.gcd(x - 1, N)
            if 1 < f < N:
                return f
            f = math.gcd(x + 1, N)
            if 1 < f < N:
                return f
    return None


def estimate_order(c: int, m: int, N: int, a: int):
    """从相位估计测量值 c 用连分数恢复模阶 r。"""
    if c == 0:
        return None
    denoms = [q for (_, q) in continued_fraction(c, 1 << m, N) if q >= 2]
    for q in denoms:
        for cand in range(q, N, q):  # q, 2q, 3q, ...（处理 gcd(s,r)>1 的约分）
            if pow(a, cand, N) == 1:
                return cand
    return None


# ================= 完整 Shor =================
def shor_factor(N: int, max_attempts: int = 20, shots: int = 8, seed=None):
    """完整 Shor 算法，返回 N 的一个非平凡因子（或 None，若 N 为质数）。"""
    if N < 2:
        raise ValueError("N 必须 >= 2")
    if N % 2 == 0:
        return 2
    if is_prime(N):
        return None
    pp = perfect_power(N)
    if pp is not None:
        return pp
    for p in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]:
        if N % p == 0:
            return p
    rng = random.Random(seed)
    L = (N - 1).bit_length()
    m = 2 * L
    for _ in range(max_attempts):
        a = rng.randint(2, N - 1)
        g = math.gcd(a, N)
        if g > 1:
            return g
        values = shor_order_finding(N, a, m=m, shots=shots,
                                    seed=rng.randint(0, 2 ** 31 - 1))
        for c in values:
            r = estimate_order(c, m, N, a)
            if r is None or r % 2 != 0:
                continue
            if pow(a, r, N) != 1:
                continue
            x = pow(a, r // 2, N)
            if (x + 1) % N == 0 or (x - 1) % N == 0:
                continue
            f = math.gcd(x - 1, N)
            if 1 < f < N:
                return f
            f = math.gcd(x + 1, N)
            if 1 < f < N:
                return f
    return None


