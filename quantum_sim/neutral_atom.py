"""中性原子平台模拟：原子寄存器 + Rydberg 哈密顿量 + 模拟量子模拟。

物理模型（ℏ=1 单位）：
    H(t) = (Ω(t)/2) Σ_i σ_x^i - δ(t) Σ_i n_i + Σ_{i<j} V_ij n_i n_j
其中 n_i = |r⟩⟨r| = (I - σ_z^i)/2 为里德堡粒子数算符，
V_ij = C6 / r_ij^6 为里德堡相互作用（van der Waals）。

单位约定：
- Ω、δ 为角频率（rad/µs，即 2π×MHz）。
- C6 为角频率×距离^6（rad/µs·µm^6）。
- 默认 C6 = 2π × 862690 MHz·µm^6 ≈ 5.42e6 rad/µs·µm^6（Rb 里德堡态量级，可配置）。

阻塞半径 r_b = (C6/Ω)^(1/6)：间距小于 r_b 的两个原子不能同时处于 |r⟩。
"""
import string

import numpy as np

from .gates import X
from .statevector import sample_counts, bitstring

DEFAULT_C6 = 2.0 * np.pi * 862690.0  # rad/µs · µm^6


class AtomRegister:
    """二维原子寄存器（光学镊子排布）。"""

    def __init__(self, positions):
        self.positions = np.asarray(positions, dtype=float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError("positions 需为 (n, 2) 形状的二维坐标列表")
        self.n = self.positions.shape[0]

    @classmethod
    def line(cls, n, spacing=5.0):
        return cls([(i * spacing, 0.0) for i in range(n)])

    @classmethod
    def square_lattice(cls, rows, cols, spacing=5.0):
        return cls([(c * spacing, r * spacing) for r in range(rows) for c in range(cols)])

    @classmethod
    def triangle_lattice(cls, rows, cols, spacing=5.0):
        pos = []
        for r in range(rows):
            for c in range(cols):
                x = c * spacing + (r % 2) * spacing / 2.0
                y = r * spacing * np.sqrt(3.0) / 2.0
                pos.append((x, y))
        return cls(pos)

    def distances(self):
        d = self.positions[:, None, :] - self.positions[None, :, :]
        return np.sqrt((d ** 2).sum(axis=-1))

    def interaction_strengths(self, C6=DEFAULT_C6):
        dist = self.distances()
        V = np.zeros_like(dist)
        mask = dist > 1e-9
        V[mask] = C6 / dist[mask] ** 6
        return V

    def blockade_radius(self, Omega, C6=DEFAULT_C6):
        """r_b = (C6/Ω)^(1/6)。"""
        return (C6 / abs(Omega)) ** (1.0 / 6.0)


class RydbergSimulator:
    """全局脉冲下的里德堡哈密顿量演化（模拟模式，四阶 Runge-Kutta）。"""

    MAX_ATOMS = 20

    def __init__(self, register, C6=DEFAULT_C6):
        self.register = register
        self.n = register.n
        if self.n > self.MAX_ATOMS:
            raise ValueError(f"模拟演化最多支持 {self.MAX_ATOMS} 个原子，收到 {self.n}")
        self.C6 = C6
        self.V = register.interaction_strengths(C6)
        self.bits = self._bit_table()
        self.E_int = self._interaction_energies()
        self.state = self._ground()

    def _bit_table(self):
        idx = np.arange(1 << self.n)[:, None]
        shifts = np.arange(self.n - 1, -1, -1)  # qubit 0 = 最高位
        return ((idx >> shifts) & 1).astype(int)

    def _interaction_energies(self):
        E = np.zeros(1 << self.n)
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if self.V[i, j] > 0:
                    E += self.V[i, j] * self.bits[:, i] * self.bits[:, j]
        return E

    def _ground(self):
        psi = np.zeros(1 << self.n, dtype=complex)
        psi[0] = 1.0
        return psi

    @staticmethod
    def _coerce(p, t):
        return p(t) if callable(p) else p

    def apply_hamiltonian(self, psi, t, Omega, delta):
        """返回 -i H(t) ψ（不含 ℏ）。Ω/delta 可为常数或 callable(t)。"""
        om = self._coerce(Omega, t)
        de = self._coerce(delta, t)
        psi = np.asarray(psi, dtype=complex)
        out = np.zeros_like(psi)

        # 非对角项：(Ω/2) Σ σ_x^i
        base = psi.reshape((2,) * self.n)
        letters = list(string.ascii_lowercase)
        in_labels = letters[: self.n]
        for i in range(self.n):
            in_i = in_labels.copy()
            out_labels = in_labels.copy()
            gi, gj = letters[self.n], letters[self.n + 1]
            in_i[i] = gj
            out_labels[i] = gi
            sub = f"{gi}{gj}," + "".join(in_i) + "->" + "".join(out_labels)
            x_psi = np.einsum(sub, X, base)
            out += (om / 2.0) * x_psi.reshape(-1)

        # 对角项：Σ V_ij n_i n_j - δ Σ n_i
        n_ryd = self.bits.sum(axis=1)
        out += (self.E_int - de * n_ryd) * psi
        return -1j * out

    def evolve(self, T_total, dt, Omega, delta=0.0, init=None, renorm=True):
        """四阶 Runge-Kutta 演化。Ω/delta 可为常数或 callable(t)。"""
        steps = max(1, int(round(T_total / dt)))
        h = T_total / steps
        psi = np.asarray(init, dtype=complex) if init is not None else self._ground().copy()
        for s in range(steps):
            t = s * h
            k1 = self.apply_hamiltonian(psi, t, Omega, delta)
            k2 = self.apply_hamiltonian(psi + h / 2.0 * k1, t + h / 2.0, Omega, delta)
            k3 = self.apply_hamiltonian(psi + h / 2.0 * k2, t + h / 2.0, Omega, delta)
            k4 = self.apply_hamiltonian(psi + h * k3, t + h, Omega, delta)
            psi = psi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if renorm:
                psi = psi / np.linalg.norm(psi)
        self.state = psi
        return psi

    def probabilities(self):
        return np.abs(self.state) ** 2

    def probability_dict(self):
        return {bitstring(i, self.n): float(p) for i, p in enumerate(self.probabilities())}

    def measure(self, shots=1024, seed=None):
        return sample_counts(self.state, shots, seed)


def pulse_scan(register, omegas, delta=0.0, T=1.0, C6=DEFAULT_C6):
    """对 Rabi 频率 Ω 做扫描，返回 [(Ω, probability_dict), ...]，用于画相图。"""
    results = []
    for om in omegas:
        sim = RydbergSimulator(register, C6=C6)
        sim.evolve(T, dt=min(T / 200.0, 0.01), Omega=om, delta=delta)
        results.append((om, sim.probability_dict()))
    return results


# ---------- 脉冲波形 ----------
def square_pulse(amplitude, t_start=0.0, t_end=None):
    def f(t):
        if t_start <= t and (t_end is None or t <= t_end):
            return amplitude
        return 0.0
    return f


def gaussian_pulse(amplitude, center, sigma):
    def f(t):
        return amplitude * np.exp(-((t - center) ** 2) / (2.0 * sigma ** 2))
    return f
