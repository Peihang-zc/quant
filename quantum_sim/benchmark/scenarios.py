"""对标验证 · 标准基准场景（用于与 Pulser/Bloqade 参照值对比）。"""
import numpy as np

from ..platform import AnalogSimulator, PULSER_ANALOG


def single_atom_rabi(device_spec=PULSER_ANALOG, n_periods=1.0):
    """单原子 Rabi 振荡基准。

    单原子施加 π 脉冲 → 完全激发到里德堡态（布居≈1）。
    返回 (里德堡布居, 末态)。
    """
    sim = AnalogSimulator([(0.0, 0.0)], device_spec)
    omega = device_spec.omega_max_rad_us
    T = np.pi / omega * n_periods  # π 脉冲
    sim.pulse(T, omega, 0.0)
    res = sim.run(shots=0)
    return float(res.rydberg_population()[0]), res


def blockade_bell(device_spec=PULSER_ANALOG, spacing=5.0):
    """里德堡阻塞 Bell 态基准。

    2 原子、间距 < 阻塞半径、全局 π 脉冲 → (|gr>+|rg>)/√2，|rr>≈0。
    返回 (概率字典, 末态)。
    """
    sim = AnalogSimulator([(0.0, 0.0), (spacing, 0.0)], device_spec)
    omega = device_spec.omega_max_rad_us
    T = np.pi / (np.sqrt(2.0) * omega)
    sim.pulse(T, omega, 0.0)
    res = sim.run(shots=0)
    return res.probability_dict(), res


def afm_state_preparation(n_atoms=8, spacing=7.0, device_spec=PULSER_ANALOG):
    """一维链反铁磁态（Z2 序）制备基准。

    全局脉冲 + 失谐扫描，把 |g...g> 驱动到反铁磁序 |r g r g ...> 或 |g r g r ...>。
    返回 (里德堡布居数组, 末态)。这里用有限时长演示（完整绝热需脉冲优化）。
    """
    sim = AnalogSimulator([(i * spacing, 0.0) for i in range(n_atoms)], device_spec)
    omega = device_spec.omega_max_rad_us
    # 线性失谐扫描（简化的绝热协议示意）
    sim.ramp_detuning(2.0, omega, -3.0 * omega, 3.0 * omega, phase=0.0)
    res = sim.run(shots=0)
    return res.rydberg_population(), res
