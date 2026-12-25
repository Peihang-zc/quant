"""物理底座层 · 设备规格（对标 Pulser Device / Bloqade）。

一个 DeviceSpec 描述一台中性原子量子计算机的物理约束：
里德堡能级、C6 相互作用、最大 Rabi/失谐、最小间距、最大原子数。
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeviceSpec:
    """设备规格。"""

    name: str
    rydberg_level: int          # 里德堡主量子数 n
    c6_mhz_um6: float           # C6/h (MHz·μm^6)
    omega_max_rad_us: float     # 最大 Rabi 频率 Ω_max (rad/μs)
    delta_max_rad_us: float     # 最大失谐 |Δ|_max (rad/μs)
    min_atom_distance_um: float  # 原子最小间距 (μm)
    max_atoms: int              # 最大原子数

    @property
    def omega_max_mhz(self) -> float:
        return self.omega_max_rad_us / (2.0 * np.pi)

    @property
    def delta_max_mhz(self) -> float:
        return self.delta_max_rad_us / (2.0 * np.pi)

    def blockade_radius_um(self, omega_rad_us: float = None) -> float:
        """里德堡阻塞半径 r_b = (C6/Ω)^{1/6}。"""
        om = omega_rad_us if omega_rad_us is not None else self.omega_max_rad_us
        c6_rad = 2.0 * np.pi * self.c6_mhz_um6
        return (c6_rad / abs(om)) ** (1.0 / 6.0)


# 预置：对标 Pulser AnalogDevice（n=60，Pasqal 设备参数）
PULSER_ANALOG = DeviceSpec(
    name="PulserAnalog(Rb-60S1/2)",
    rydberg_level=60,
    c6_mhz_um6=865723.02,
    omega_max_rad_us=12.566370614359172,   # 2π × 2 MHz
    delta_max_rad_us=125.66370614359172,   # 2π × 20 MHz
    min_atom_distance_um=5.0,
    max_atoms=80,
)

# 预置：对标 Bloqade（n=70，QuEra 默认里德堡能级）
BLOQADE_RB70 = DeviceSpec(
    name="Bloqade(Rb-70S1/2)",
    rydberg_level=70,
    c6_mhz_um6=862690.0,
    omega_max_rad_us=12.566370614359172,
    delta_max_rad_us=125.66370614359172,
    min_atom_distance_um=4.0,
    max_atoms=200,
)


def get_pulser_device(spec: DeviceSpec = PULSER_ANALOG):
    """把 DeviceSpec 映射到 Pulser 的 Device 对象。

    - 若规格与 Pulser 内置 AnalogDevice 一致，直接返回内置设备；
    - 否则用 Device 构造器创建自定义设备（相同物理约束）。
    """
    from pulser.devices import AnalogDevice

    if spec.rydberg_level == 60 and abs(spec.c6_mhz_um6 - 865723.02) < 1.0:
        return AnalogDevice

    from pulser.channels import Rydberg
    from pulser.devices import Device

    channel = Rydberg.Global(spec.delta_max_rad_us, spec.omega_max_rad_us)
    return Device(
        name=spec.name,
        dimensions=2,
        rydberg_level=spec.rydberg_level,
        max_atom_num=spec.max_atoms,
        max_radial_distance=100.0,
        min_atom_distance=spec.min_atom_distance_um,
        _channels=(channel,),
        interaction_coeff=spec.c6_mhz_um6,
    )
