"""硬件装配层 · 阵列重排（缺陷修复）。

功能级仿真：装载后存在空位（缺陷），通过搬运原子填补空位，
尽可能得到无缺陷（defect-free）阵列。

算法：贪心最近邻匹配（compression/rearrangement 的一阶实现），
每次搬运有成功概率（搬运中原子可能丢失）。
"""
from dataclasses import dataclass

import numpy as np

from .loading import LoadedArray
from .tweezers import TweezerArray


@dataclass
class RearrangedArray:
    """重排后的阵列状态。"""

    array: TweezerArray
    occupation: np.ndarray   # 0/1
    n_moves: int             # 执行的搬运次数

    @property
    def n_atoms(self) -> int:
        return int(self.occupation.sum())

    def defect_rate(self, target_sites) -> float:
        """目标位点的剩余缺陷率。"""
        occ = self.occupation[list(target_sites)]
        return 1.0 - occ.mean()

    def is_defect_free(self, target_sites) -> bool:
        return all(self.occupation[s] == 1 for s in target_sites)


class Rearranger:
    """阵列重排器：把可移动原子搬运到目标位点，填补空位。"""

    def __init__(self, move_success_prob: float = 0.99, move_time_us: float = 50.0, seed=None):
        if not 0.0 <= move_success_prob <= 1.0:
            raise ValueError("move_success_prob 需在 [0,1]")
        self.move_success_prob = move_success_prob
        self.move_time_us = move_time_us
        self.rng = np.random.default_rng(seed)

    def rearrange(self, loaded: LoadedArray, target_sites=None) -> RearrangedArray:
        """重排：优先用非目标区的原子填充目标区的空位。

        target_sites: 目标区（计算区）位点索引，默认全部。
        返回最终占据、搬运次数。
        """
        array = loaded.array
        n = array.n_sites
        if target_sites is None:
            target_sites = list(range(n))
        target_sites = list(target_sites)
        target_set = set(target_sites)
        occ = loaded.occupation.copy()

        # 目标区空位（需填充）
        defects = [s for s in target_sites if occ[s] == 0]
        # 非目标区的原子（可移动储备）
        mobile = [s for s in range(n) if s not in target_set and occ[s] == 1]

        n_moves = 0
        for d in sorted(defects):
            if not mobile:
                break
            d_pos = array.positions[d]
            m = min(mobile, key=lambda s: float(np.linalg.norm(array.positions[s] - d_pos)))
            mobile.remove(m)
            if self.rng.random() < self.move_success_prob:
                occ[d], occ[m] = 1, 0   # 搬运成功
            else:
                occ[m] = 0              # 搬运失败：原子丢失
            n_moves += 1
        return RearrangedArray(array, occ, n_moves)

    def total_time_us(self, loaded, target_sites=None):
        """估算重排总耗时（搬运次数 × 单次耗时）。"""
        r = self.rearrange(loaded, target_sites)
        return r.n_moves * self.move_time_us
