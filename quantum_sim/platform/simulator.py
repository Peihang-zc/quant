"""物理底座层 · 模拟模式（AQT）仿真器。

封装 Pulser：给定原子位置与全局脉冲序列，做 Rydberg 哈密顿量时间演化，
返回末态概率、测量计数、里德堡布居。

约定（与 Pulser 的 bitstring 一致）：
- 比特串 '0' = 基态 |g⟩，'1' = 里德堡态 |r⟩；qubit 0 为最高位（最左）。
- 单位：位置 μm，时间 μs，Ω/Δ 用角频率 rad/μs。
"""
import numpy as np

from .device import DeviceSpec, PULSER_ANALOG, get_pulser_device


class SimulationResult:
    """仿真结果（以 bitstring 概率为核心，避免内部态矢量位序歧义）。"""

    def __init__(self, probabilities, n_qubits, counts=None, state_vector=None):
        # probabilities: {bitstring: prob}，'0'=基态，'1'=里德堡
        # state_vector: 原始 qutip 态矢量（仅供对标/高级使用，内部位序）
        self.probabilities = probabilities
        self.n_qubits = n_qubits
        self.counts = counts
        self.state_vector = state_vector

    def probability_dict(self):
        """比特串→概率（'0'=基态，'1'=里德堡）。"""
        return dict(self.probabilities)

    def probability_array(self):
        """按整数 index（bit 0 = 基态）排列的概率数组。"""
        arr = np.zeros(1 << self.n_qubits)
        for bs, p in self.probabilities.items():
            arr[int(bs, 2)] = p
        return arr

    def rydberg_population(self):
        """每个位点的里德堡布居 ⟨n_i⟩（即该位点为 '1' 的概率）。"""
        pop = []
        for i in range(self.n_qubits):
            pop.append(sum(v for bs, v in self.probabilities.items() if bs[i] == "1"))
        return np.array(pop)

    def rydberg_fraction(self):
        """平均里德堡激发比例。"""
        return float(np.mean(self.rydberg_population()))


class AnalogSimulator:
    """模拟模式（AQT）仿真器：全局脉冲驱动下的里德堡演化。"""

    def __init__(self, positions, device_spec: DeviceSpec = PULSER_ANALOG):
        from pulser import Register, Sequence

        self.spec = device_spec
        self.device = get_pulser_device(device_spec)
        self.positions = np.asarray(positions, dtype=float)
        self.register = Register.from_coordinates(self.positions, prefix="q")
        self.sequence = Sequence(self.register, self.device)
        self.sequence.declare_channel("rydberg", "rydberg_global")
        self._measured = False

    @property
    def n_atoms(self) -> int:
        return len(self.register.qubits)

    # ---- 脉冲构建 ----
    def pulse(self, duration_us, omega_rad_us, delta_rad_us, phase=0.0):
        """添加恒定（方波）脉冲。duration 单位 μs。"""
        from pulser import Pulse
        p = Pulse.ConstantPulse(
            int(round(duration_us * 1e3)), float(omega_rad_us), float(delta_rad_us), float(phase)
        )
        self.sequence.add(p, "rydberg")
        return self

    def ramp_detuning(self, duration_us, omega_rad_us, delta_start, delta_end, phase=0.0):
        """恒定 Ω、失谐线性扫描（用于里德堡激发 / 反铁磁态制备）。"""
        from pulser import Pulse
        p = Pulse.ConstantDetuning(
            int(round(duration_us * 1e3)), float(omega_rad_us), float(delta_start), float(delta_end), float(phase)
        )
        self.sequence.add(p, "rydberg")
        return self

    def ramp_amplitude(self, duration_us, omega_start, omega_end, delta_rad_us, phase=0.0):
        """Ω 线性扫描、恒定失谐（用于绝热脉冲）。"""
        from pulser import Pulse
        p = Pulse.ConstantAmplitude(
            int(round(duration_us * 1e3)), float(omega_start), float(omega_end), float(delta_rad_us), float(phase)
        )
        self.sequence.add(p, "rydberg")
        return self

    # ---- 运行 ----
    def run(self, shots=1000, noise=None):
        """运行仿真，返回 SimulationResult。

        noise: NoiseSpec（可选），传入后做含噪仿真。
        """
        from pulser.backends import QutipBackendV2

        if not self._measured:
            self.sequence.measure()
            self._measured = True

        config = None
        if noise is not None:
            from pulser.backend import EmulationConfig, StateResult
            config = EmulationConfig(noise_model=noise.to_pulser(), observables=[StateResult()])

        backend = QutipBackendV2(self.sequence, config=config)
        res = backend.run()
        state = res.final_state

        probs = {k.replace("g", "0").replace("r", "1"): float(v)
                 for k, v in state.probabilities().items()}
        counts = dict(state.sample(num_shots=int(shots))) if shots and shots > 0 else None
        vec = np.asarray(state.to_qobj().full()).reshape(-1)
        return SimulationResult(probs, self.n_atoms, counts=counts, state_vector=vec)

