"""内置示例：Bell 态、GHZ 态、里德堡阻塞演示。"""
import numpy as np

from .circuit import Circuit
from .neutral_atom import AtomRegister, RydbergSimulator


def bell_circuit():
    """Bell 态 (|00⟩+|11⟩)/√2：H(0) + CNOT(0→1)。"""
    c = Circuit(2)
    c.h(0)
    c.cnot(0, 1)
    return c


def ghz_circuit(n_qubits=3):
    """GHZ 态 (|0...0⟩+|1...1⟩)/√2：H(0) + CNOT(0→i)。"""
    if n_qubits < 2:
        raise ValueError("GHZ 需要至少 2 个量子比特")
    c = Circuit(n_qubits)
    c.h(0)
    for q in range(1, n_qubits):
        c.cnot(0, q)
    return c


def rydberg_bell(spacing=4.0, Omega=2.0 * np.pi, C6=None):
    """里德堡阻塞制备 Bell 类态 (|01⟩+|10⟩)/√2。

    两个原子间距小于阻塞半径，全局 π 脉冲把 |gg⟩ 驱动到
    (|gr⟩+|rg⟩)/√2，而 |rr⟩ 因里德堡阻塞被强烈抑制。
    """
    reg = AtomRegister.line(2, spacing=spacing)
    sim = RydbergSimulator(reg) if C6 is None else RydbergSimulator(reg, C6=C6)
    # 对称子空间内的有效耦合为 Ω/√2，π 脉冲条件 Ω·T = π/√2
    T = np.pi / (np.sqrt(2.0) * Omega)
    sim.evolve(T, dt=T / 400.0, Omega=Omega, delta=0.0)
    return sim


def rydberg_chain(n=4, spacing=6.0, Omega=2.0 * np.pi, delta=0.0, T=1.0, C6=None):
    """一维原子链的模拟演化演示（可用于观察反铁磁序）。"""
    reg = AtomRegister.line(n, spacing=spacing)
    sim = RydbergSimulator(reg) if C6 is None else RydbergSimulator(reg, C6=C6)
    sim.evolve(T, dt=min(T / 200.0, 0.01), Omega=Omega, delta=delta)
    return sim
