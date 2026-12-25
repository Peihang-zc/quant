"""物理底座层：以 Pulser 为引擎的中性原子仿真封装。

提供：
- DeviceSpec：设备规格（对标 Pulser Device / Bloqade 参数）
- AnalogSimulator：模拟模式（AQT）仿真（Rydberg 哈密顿量时间演化 + 测量 + 可观测）
- 噪声模型（doppler / amplitude / SPAM / dephasing）

单位约定（与 Pulser 一致）：长度 μm、时间 μs、频率用角频率 rad/μs。
"""
from .device import DeviceSpec, PULSER_ANALOG, BLOQADE_RB70, get_pulser_device
from .noise import NoiseSpec, REALISTIC_NOISE, NO_NOISE
from .simulator import AnalogSimulator, SimulationResult
from .digital import DigitalSimulator

__all__ = [
    "DeviceSpec", "PULSER_ANALOG", "BLOQADE_RB70", "get_pulser_device",
    "NoiseSpec", "REALISTIC_NOISE", "NO_NOISE",
    "AnalogSimulator", "SimulationResult", "DigitalSimulator",
]
