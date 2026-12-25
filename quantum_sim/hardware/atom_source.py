"""硬件装配层 · 原子制备（原子源 + 磁光阱 MOT）。

功能级仿真：用真实物理参数范围，建模冷原子从原子蒸汽到可被光镊捕获的原子云。

参考：Henriet et al., "Quantum computing with neutral atoms", Quantum 4, 327 (2020)。

单位约定（与 Pulser/Bloqade 对齐）：
- 长度 μm，时间 μs，频率 MHz（角频率 = 2π×MHz，单位 rad/μs）
- 温度 μK，质量 kg / amu
"""
from dataclasses import dataclass

import numpy as np

# 物理常数
HBAR = 1.0545718e-34   # J·s
KB = 1.380649e-23      # J/K
AMU = 1.660539e-27     # kg


@dataclass(frozen=True)
class AtomSpecies:
    """原子种类与关键物理参数（对标 Pulser/Bloqade 标准）。"""

    name: str
    mass_amu: float           # 原子质量 (amu)
    d2_wavelength_nm: float   # D2 线波长 (nm)，冷却/光镊主跃迁
    linewidth_mhz: float      # 自然线宽 Γ/2π (MHz)
    ry_level: str             # 里德堡能级，如 "70S1/2"
    c6_mhz_um6: float         # 里德堡相互作用 C6/h (MHz·μm^6)
    qubit_states: tuple = ("|g>", "|h>")  # 数字门编码的两个超精细基态 |0>,|1>

    @property
    def mass_kg(self) -> float:
        return self.mass_amu * AMU

    @property
    def gamma_rad_us(self) -> float:
        """自然线宽（角频率，rad/μs）。"""
        return 2.0 * np.pi * self.linewidth_mhz

    @property
    def doppler_temperature_uk(self) -> float:
        """多普勒冷却极限 T_D = ħΓ/(2k_B)，单位 μK。"""
        return HBAR * (2 * np.pi * self.linewidth_mhz * 1e6) / (2.0 * KB) * 1e6

    @property
    def c6_rad_us_um6(self) -> float:
        """C6 的角频率形式（rad/μs · μm^6），直接用于 Rydberg 哈密顿量。"""
        return 2.0 * np.pi * self.c6_mhz_um6


# ---- 预置常用原子种类（工业标准参数） ----
# ⁸⁷Rb 是中性原子量子计算最常用的原子（Pasqal/QuEra 均用），
# |70S1/2⟩ 里德堡态对应 C6 = 862690 MHz·μm^6（Bloqade 默认值）。
Rb87 = AtomSpecies(
    name="87Rb",
    mass_amu=86.909,
    d2_wavelength_nm=780.241,
    linewidth_mhz=6.065,
    ry_level="70S1/2",
    c6_mhz_um6=862690.0,
    qubit_states=("|5S1/2, F=1>", "|5S1/2, F=2>"),
)

Rb85 = AtomSpecies(
    name="85Rb",
    mass_amu=84.912,
    d2_wavelength_nm=780.027,
    linewidth_mhz=6.065,
    ry_level="70S1/2",
    c6_mhz_um6=862690.0,
    qubit_states=("|5S1/2, F=2>", "|5S1/2, F=3>"),
)


@dataclass
class AtomCloud:
    """制备好的冷原子云（供光镊装载）。"""

    species: AtomSpecies
    atom_number: int         # 原子数
    temperature_uk: float    # 温度 (μK)
    rms_size_um: float       # 1/e 半径 (μm)

    @property
    def peak_density_per_um3(self) -> float:
        """峰值数密度 n0 = N / ((2π)^{3/2} σ³)，单位 atoms/μm³。"""
        return self.atom_number / ((2.0 * np.pi) ** 1.5 * self.rms_size_um ** 3)

    def __repr__(self):
        return (f"AtomCloud({self.species.name}, N={self.atom_number:.2e}, "
                f"T={self.temperature_uk:.1f} μK, σ={self.rms_size_um:.1f} μm)")


class MagnetoOpticalTrap:
    """磁光阱（MOT）：把原子蒸汽冷却、囚禁成冷原子云。

    装载动力学（含两体碰撞损失）：
        dN/dt = R - N/τ_bg - β · ∫n²dV

    其中 R 为装载率，τ_bg 为背景气压决定的寿命，β 为两体损失系数。
    稳态（低密度，忽略 β 项）N_ss ≈ R·τ_bg。
    """

    def __init__(
        self,
        species: AtomSpecies = Rb87,
        loading_rate: float = 1e8,          # 装载率 (atoms/s)
        background_lifetime_s: float = 1.0,  # 背景气压寿命 (s)
        two_body_loss_cm3s: float = 1e-10,   # 两体损失系数 β (cm³/s)
        temperature_uk: float = None,
        rms_size_um: float = 1000.0,
    ):
        self.species = species
        self.loading_rate = loading_rate
        self.background_lifetime_s = background_lifetime_s
        self.two_body_loss_cm3s = two_body_loss_cm3s
        self.temperature_uk = (
            temperature_uk if temperature_uk is not None else species.doppler_temperature_uk
        )
        self.rms_size_um = rms_size_um

    @property
    def effective_volume_um3(self) -> float:
        """高斯云的有效体积 ∫n²dV 归一化量，(2π)^{3/2} σ³。"""
        return (2.0 * np.pi) ** 1.5 * self.rms_size_um ** 3

    def _dndt(self, t, n):
        """dN/dt = R - N/τ - β N²/V_eff。"""
        beta_um3s = self.two_body_loss_cm3s * 1e12  # cm³ → μm³
        return (
            self.loading_rate
            - n / self.background_lifetime_s
            - beta_um3s * n ** 2 / self.effective_volume_um3
        )

    def steady_state_number(self) -> float:
        """稳态原子数（忽略两体损失的一阶解 N_ss = R·τ_bg）。"""
        return self.loading_rate * self.background_lifetime_s

    def number_after(self, t_s: float) -> int:
        """装载 t 秒后的原子数（数值解真实 ODE，含两体损失）。"""
        from scipy.integrate import solve_ivp

        sol = solve_ivp(
            self._dndt, (0.0, t_s), [0.0],
            method="LSODA", rtol=1e-9, atol=1e-9,
        )
        return int(max(0.0, sol.y[0, -1]))

    def cloud(self, t_s: float = 1.0) -> AtomCloud:
        """装载 t 秒，返回可交给光镊的原子云。"""
        return AtomCloud(
            species=self.species,
            atom_number=self.number_after(t_s),
            temperature_uk=self.temperature_uk,
            rms_size_um=self.rms_size_um,
        )
