"""生产工作流：端到端中性原子量子平台（装配 → 重排 → 仿真 → 报告）。"""
from dataclasses import dataclass

import numpy as np

from .hardware import (
    AtomSpecies, Rb87, MagnetoOpticalTrap, TweezerArray,
    StochasticLoading, Rearranger, AtomTransport, Zone,
)
from .platform import DeviceSpec, PULSER_ANALOG, AnalogSimulator, SimulationResult


@dataclass
class PlatformReport:
    """一次端到端运行的可审计报告。"""

    device_name: str
    geometry: str
    n_sites: int
    n_loaded_atoms: int
    loading_defect_rate: float
    n_rearranged_atoms: int
    final_occupation: np.ndarray
    simulation_result: SimulationResult = None

    def summary(self) -> str:
        lines = [
            f"设备: {self.device_name}",
            f"几何: {self.geometry}（{self.n_sites} 位点）",
            f"装载: {self.n_loaded_atoms} 原子，缺陷率 {self.loading_defect_rate:.3f}",
            f"重排后: {self.n_rearranged_atoms} 原子",
        ]
        if self.simulation_result is not None:
            lines.append(
                f"里德堡布居: {np.round(self.simulation_result.rydberg_population(), 3)}"
            )
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()


class NeutralAtomPlatform:
    """中性原子量子平台：把硬件装配与量子仿真串成一条生产线。"""

    def __init__(self, device_spec: DeviceSpec = PULSER_ANALOG, species: AtomSpecies = Rb87, seed=None):
        self.device_spec = device_spec
        self.species = species
        self.seed = seed
        self._array = None
        self._occupation = None
        self._report = None

    # ---- 硬件装配 ----
    def assemble(self, geometry="square", n1=4, n2=4, spacing=5.0,
                 loading_prob=0.5, move_success=0.99):
        """装配：生成光镊阵列 → 随机装载 → 重排，得到可计算阵列。"""
        if geometry == "square":
            self._array = TweezerArray.square(n1, n2, spacing=spacing, species=self.species)
        elif geometry == "line":
            self._array = TweezerArray.line(n1, spacing=spacing, species=self.species)
        elif geometry == "triangular":
            self._array = TweezerArray.triangular(n1, n2, spacing=spacing, species=self.species)
        else:
            raise ValueError(f"未知几何: {geometry}")

        loader = StochasticLoading(single_atom_probability=loading_prob, seed=self.seed)
        loaded = loader.load(self._array)
        rrr = Rearranger(move_success_prob=move_success, seed=self.seed)
        rearranged = rrr.rearrange(loaded)
        self._occupation = rearranged.occupation

        self._report = PlatformReport(
            device_name=self.device_spec.name,
            geometry=geometry,
            n_sites=self._array.n_sites,
            n_loaded_atoms=loaded.n_atoms,
            loading_defect_rate=loaded.defect_rate,
            n_rearranged_atoms=rearranged.n_atoms,
            final_occupation=self._occupation,
        )
        return self

    # ---- 量子仿真 ----
    @property
    def occupied_positions(self):
        """装载成功的原子坐标（传给量子仿真）。"""
        if self._array is None or self._occupation is None:
            raise RuntimeError("请先 assemble()")
        return self._array.positions[np.where(self._occupation == 1)[0]]

    def run_analog(self, pulses, shots=1000):
        """在已装配阵列上跑模拟模式仿真。pulses: [(dur_us, omega, delta, phase), ...]。"""
        pos = self.occupied_positions
        sim = AnalogSimulator(pos, self.device_spec)
        for (dur, om, de, ph) in pulses:
            sim.pulse(dur, om, de, ph)
        res = sim.run(shots=shots)
        if self._report is not None:
            self._report.simulation_result = res
        return res

    @property
    def report(self) -> PlatformReport:
        if self._report is None:
            raise RuntimeError("请先 assemble()")
        return self._report
