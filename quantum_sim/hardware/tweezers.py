"""硬件装配层 · 光镊陷阱与阵列生成。

功能级仿真：建模高斯光束光镊，以及用 AOD/SLM 生成任意二维原子阵列。
提供真实物理公式（陷阱深度↔激光功率/失谐、陷阱频率、散射率）。

参考：Henriet et al. (2020)；Grimm et al., "Optical dipole traps for neutral atoms" (2000)。
"""
from dataclasses import dataclass

import numpy as np

from .atom_source import AtomSpecies, Rb87, HBAR, KB

# 光速 (m/s)
C_LIGHT = 2.99792458e8


class OpticalTweezer:
    """单个光镊陷阱（高斯光束偶极阱）。

    核心物理量：
    - 陷阱深度 U0（偶极阱深，由激光功率 P、失谐 Δ、束腰 w0 决定）
    - 径向陷阱频率 ω_r = √(4U0/(m·w0²))
    - 光子散射率（造成加热/损失）
    """

    def __init__(
        self,
        position,
        species: AtomSpecies = Rb87,
        trap_depth_uk: float = 1000.0,   # 陷阱深度 (μK)
        waist_um: float = 1.0,           # 束腰 1/e² 半径 (μm)
        detuning_nm: float = 0.01,       # 相对 D2 线的红失谐 (nm)，用于算散射率
    ):
        self.position = np.asarray(position, dtype=float)
        self.species = species
        self.trap_depth_uk = trap_depth_uk
        self.waist_um = waist_um
        self.detuning_nm = detuning_nm

    @property
    def trap_depth_joule(self) -> float:
        return self.trap_depth_uk * 1e-6 * KB

    @property
    def trap_frequency_rad_us(self) -> float:
        """径向陷阱频率 ω_r（rad/μs）。"""
        w0_m = self.waist_um * 1e-6
        omega_rad_s = np.sqrt(4.0 * self.trap_depth_joule / (self.species.mass_kg * w0_m ** 2))
        return omega_rad_s * 1e-6

    @property
    def trap_frequency_khz(self) -> float:
        """径向陷阱频率（kHz），更直观的单位。"""
        return self.trap_frequency_rad_us * 1e3 / (2.0 * np.pi)

    def scattering_rate(self, detuning_mhz: float = None) -> float:
        """光子散射率 Γ_sc = Γ/2 · (U0/ħ)/(Δ/Γ)·… 的一阶估计，单位 kHz。

        简化式：Γ_sc ≈ Γ · (U0/ħ) / (2|Δ|) ，其中 Δ 为失谐（角频率）。
        """
        delta = detuning_mhz if detuning_mhz is not None else self._detuning_mhz()
        gamma = self.species.linewidth_mhz  # Γ/2π (MHz)
        # 角频率 (rad/μs)
        gamma_rad = 2.0 * np.pi * gamma
        delta_rad = 2.0 * np.pi * delta
        U0_over_hbar_rad_us = self.trap_depth_joule / HBAR * 1e-6
        sc = gamma_rad * U0_over_hbar_rad_us / (2.0 * abs(delta_rad))
        return sc * 1e3 / (2.0 * np.pi)  # 转 kHz

    def _detuning_mhz(self) -> float:
        """把波长失谐 (nm) 转成频率失谐 (MHz)。"""
        lam0 = self.species.d2_wavelength_nm * 1e-9
        lam = (self.species.d2_wavelength_nm + self.detuning_nm) * 1e-9
        c_lam = C_LIGHT * (1.0 / lam - 1.0 / lam0)
        return c_lam / 1e6  # MHz

    @staticmethod
    def trap_depth_from_power(power_mw: float, waist_um: float, detuning_mhz: float,
                              species: AtomSpecies = Rb87) -> float:
        """由激光功率与失谐估算陷阱深度 U0（μK）。

        偶极阱深 U0 = (3πc²/(2ω0³))·(Γ/Δ)·I，I = 2P/(πw0²)（高斯峰值光强）。
        """
        w0 = waist_um * 1e-6
        omega0 = 2.0 * np.pi * C_LIGHT / (species.d2_wavelength_nm * 1e-9)  # rad/s
        gamma = species.gamma_rad_us * 1e6  # rad/s
        delta = 2.0 * np.pi * detuning_mhz * 1e6  # rad/s
        intensity = 2.0 * power_mw * 1e-3 / (np.pi * w0 ** 2)  # W/m²
        prefactor = 3.0 * np.pi * C_LIGHT ** 2 / (2.0 * omega0 ** 3)
        U0_joule = prefactor * (gamma / delta) * intensity
        return U0_joule / (KB * 1e-6)  # → μK


@dataclass
class TweezerArray:
    """光镊阵列：一组高斯光镊（由 AOD 或 SLM 生成），定义原子寄存器几何。"""

    species: AtomSpecies = Rb87
    positions: np.ndarray = None
    trap_depth_uk: float = 1000.0
    waist_um: float = 1.0

    def __init__(self, positions, species=Rb87, trap_depth_uk=1000.0, waist_um=1.0):
        self.species = species
        self.positions = np.asarray(positions, dtype=float)
        self.trap_depth_uk = trap_depth_uk
        self.waist_um = waist_um

    @property
    def n_sites(self) -> int:
        return self.positions.shape[0]

    def tweezers(self):
        return [OpticalTweezer(p, self.species, self.trap_depth_uk, self.waist_um)
                for p in self.positions]

    def nearest_neighbor_distance(self) -> float:
        """最近邻间距（μm），用于估算里德堡阻塞条件。"""
        if self.n_sites < 2:
            return np.inf
        d = self.positions[:, None, :] - self.positions[None, :, :]
        dist = np.sqrt((d ** 2).sum(axis=-1))
        np.fill_diagonal(dist, np.inf)
        return float(dist.min())

    # ---- 工厂方法：常用阵列几何 ----
    @classmethod
    def line(cls, n, spacing=5.0, species=Rb87, **kw):
        return cls([(i * spacing, 0.0) for i in range(n)], species=species, **kw)

    @classmethod
    def square(cls, rows, cols, spacing=5.0, species=Rb87, **kw):
        return cls([(c * spacing, r * spacing) for r in range(rows) for c in range(cols)],
                   species=species, **kw)

    @classmethod
    def triangular(cls, rows, cols, spacing=5.0, species=Rb87, **kw):
        pos = []
        for r in range(rows):
            for c in range(cols):
                x = c * spacing + (r % 2) * spacing / 2.0
                y = r * spacing * np.sqrt(3.0) / 2.0
                pos.append((x, y))
        return cls(pos, species=species, **kw)
