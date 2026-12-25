"""物理底座层 · 数字门模式（中性原子原生门集）。

中性原子数字量子计算的两种原生操作：
- 全局旋转 R(θ,φ)：全局激光脉冲，作用于所有原子的 {|g⟩,|r⟩} 跃迁；
- 里德堡 CZ 门：利用里德堡阻塞，对特定原子对施加受控相位门（π-2π-π 协议 + 局域寻址）。

用 DigitalAnalogDevice（含局域里德堡通道 rydberg_local）。
"""
import numpy as np

from .simulator import SimulationResult


class DigitalSimulator:
    """数字门模式仿真器：全局旋转 + 里德堡 CZ 门。"""

    def __init__(self, positions):
        from pulser import Register, Sequence
        from pulser.devices import DigitalAnalogDevice

        self.device = DigitalAnalogDevice
        self.positions = np.asarray(positions, dtype=float)
        self.register = Register.from_coordinates(self.positions, prefix="q")
        self.sequence = Sequence(self.register, self.device)
        self.sequence.declare_channel("ryd", "rydberg_global")
        first_qubit = list(self.register.qubits.keys())[0]
        self.sequence.declare_channel("ryd_local", "rydberg_local", initial_target={first_qubit})
        self.n = len(self.register.qubits)
        self._measured = False

    @property
    def qubits(self):
        return list(self.register.qubits.keys())

    # ---- 原生门 ----
    def global_rotation(self, theta, phi=0.0, omega_rad_us=None):
        """全局旋转 R(θ,φ)：|g⟩↔|r⟩ 的全局脉冲。"""
        from pulser import Pulse
        om = omega_rad_us if omega_rad_us is not None else 2 * np.pi * 2
        T = abs(theta) / om
        self.sequence.add(
            Pulse.ConstantPulse(int(round(T * 1e3)), om, 0.0, phi), "ryd"
        )
        return self

    def cz(self, control, target, omega_rad_us=None):
        """里德堡阻塞 CZ 门（π-2π-π 协议，局域寻址）。"""
        from pulser import Pulse
        om = omega_rad_us if omega_rad_us is not None else 2 * np.pi * 2
        T_pi = np.pi / om
        # 1. π 脉冲：控制比特激发到 |r>
        self.sequence.target([control], "ryd_local")
        self.sequence.add(Pulse.ConstantPulse(int(round(T_pi * 1e3)), om, 0.0, 0.0), "ryd_local")
        # 2. 2π 脉冲：目标比特积累相位（若控制在 |r> 则被阻塞）
        self.sequence.target([target], "ryd_local")
        self.sequence.add(Pulse.ConstantPulse(int(round(2 * T_pi * 1e3)), om, 0.0, 0.0), "ryd_local")
        # 3. π 脉冲：控制比特退激发
        self.sequence.target([control], "ryd_local")
        self.sequence.add(Pulse.ConstantPulse(int(round(T_pi * 1e3)), om, 0.0, 0.0), "ryd_local")
        return self

    # ---- 运行 ----
    def run(self, shots=1000):
        """运行仿真，返回 SimulationResult（与 AnalogSimulator 一致的结果格式）。"""
        from pulser.backends import QutipBackendV2

        if not self._measured:
            self.sequence.measure()
            self._measured = True

        res = QutipBackendV2(self.sequence).run()
        state = res.final_state
        probs = {k.replace("g", "0").replace("r", "1"): float(v)
                 for k, v in state.probabilities().items()}
        counts = dict(state.sample(num_shots=int(shots))) if shots and shots > 0 else None
        vec = np.asarray(state.to_qobj().full()).reshape(-1)
        return SimulationResult(probs, self.n, counts=counts, state_vector=vec)
