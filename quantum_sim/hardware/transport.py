"""硬件装配层 · 原子搬运与分区架构（zoned architecture）。

功能级仿真：在分区（存储区 / 纠缠区 / 读出区）之间搬运原子，
建模搬运损失（成功率）与耗时。这是中性原子实现表面码纠错的关键——
辅助原子(ancilla)需要在纠缠区与读出区之间来回搬运（QuEra 2023 的 zoned 架构）。
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Zone:
    """一个功能分区。"""

    name: str
    positions: np.ndarray   # (n,2) 该区的位点坐标
    occupation: np.ndarray  # 0/1 占据

    @property
    def n_sites(self) -> int:
        return self.positions.shape[0]


class AtomTransport:
    """原子搬运器：在分区之间移动单个原子或整批原子。"""

    def __init__(self, move_success_prob: float = 0.999, move_time_us: float = 10.0, seed=None):
        self.move_success_prob = move_success_prob
        self.move_time_us = move_time_us
        self.rng = np.random.default_rng(seed)

    def move_atom(self, zones, from_zone, from_site, to_zone, to_site):
        """把一个原子从 from_zone 的 from_site 搬到 to_zone 的 to_site。

        返回是否成功（失败=原子丢失）。
        """
        fz = zones[from_zone]
        tz = zones[to_zone]
        if fz.occupation[from_site] != 1:
            raise ValueError("源位点无原子")
        if self.rng.random() < self.move_success_prob:
            fz.occupation[from_site] = 0
            tz.occupation[to_site] = 1
            return True
        fz.occupation[from_site] = 0  # 搬运失败：丢失
        return False

    def shuttle(self, zones, from_zone, to_zone):
        """把 from_zone 所有原子搬到 to_zone 对应位点（一次往返计 2×move_time）。"""
        n = 0
        fz = zones[from_zone]
        tz = zones[to_zone]
        for i in range(min(fz.n_sites, tz.n_sites)):
            if fz.occupation[i] == 1:
                if self.move_atom(zones, from_zone, i, to_zone, i):
                    n += 1
        return n

    def round_trip_time_us(self, n_shuttles=1):
        """一次「搬到纠缠区→操作→搬回」的搬运耗时（往返）。"""
        return 2.0 * self.move_time_us * n_shuttles
