"""硬件装配层 · 随机装载与缺陷（碰撞阻塞）。

功能级仿真：把 MOT 制备的原子云随机装载进光镊阵列，产生 0/1 占据。
关键物理：碰撞阻塞（collisional blockade）保证每个光镊最多 1 个原子。

参考：Schlosser et al., Nature 411, 1024 (2001)（单原子装载的奠基工作）。
"""
from dataclasses import dataclass

import numpy as np

from .atom_source import AtomCloud, AtomSpecies, Rb87
from .tweezers import TweezerArray


@dataclass
class LoadedArray:
    """装载结果：每个位点的占据情况。"""

    array: TweezerArray
    occupation: np.ndarray   # 0/1，1 表示该位点有一个原子

    @property
    def n_atoms(self) -> int:
        return int(self.occupation.sum())

    @property
    def defect_rate(self) -> float:
        """缺陷率（空位比例）。"""
        return 1.0 - self.occupation.mean()

    def defect_sites(self):
        """空位索引列表。"""
        return np.where(self.occupation == 0)[0].tolist()


class StochasticLoading:
    """随机装载：每个光镊以概率 p 捕获单个原子（碰撞阻塞 → 至多 1 个）。"""

    def __init__(
        self,
        species: AtomSpecies = Rb87,
        single_atom_probability: float = 0.5,   # 单原子装载概率 p（典型 0.5~0.6）
        seed=None,
    ):
        if not 0.0 <= single_atom_probability <= 1.0:
            raise ValueError("single_atom_probability 需在 [0,1]")
        self.species = species
        self.single_atom_probability = single_atom_probability
        self.rng = np.random.default_rng(seed)

    def load(self, array: TweezerArray, cloud: AtomCloud = None) -> LoadedArray:
        """把原子云装载进阵列，返回每个位点的 0/1 占据。

        cloud 用于检查原子数是否足够（若原子数 < 位点数则按可用数截断）。
        """
        n = array.n_sites
        occ = self.rng.binomial(1, self.single_atom_probability, size=n)
        # 若原子云原子数不足，随机把超出的位点清空（原子数守恒）
        if cloud is not None and occ.sum() > cloud.atom_number:
            idx = np.where(occ == 1)[0]
            drop = self.rng.choice(idx, size=int(occ.sum() - cloud.atom_number), replace=False)
            occ[drop] = 0
        return LoadedArray(array, occ)

    def expected_defect_rate(self) -> float:
        """理论缺陷率 = 1 - p。"""
        return 1.0 - self.single_atom_probability
