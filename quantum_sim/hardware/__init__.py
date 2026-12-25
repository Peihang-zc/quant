"""硬件装配层：从原子制备到可计算阵列的完整冷原子流水线。

各模块：
- atom_source.py    原子制备（原子种类 + 磁光阱 MOT）
- tweezers.py       光镊陷阱与阵列生成（AOD/SLM）
- loading.py        随机装载与缺陷（碰撞阻塞）
- rearrangement.py  阵列重排（缺陷修复/压缩/搬运算法）
- transport.py      原子搬运与分区架构（zoned architecture）

设计原则：功能级但尽量深入——使用真实物理参数范围，
明确标注每一步的物理模型与简化假设。
"""
from .atom_source import AtomSpecies, AtomCloud, MagnetoOpticalTrap, Rb87, Rb85
from .tweezers import OpticalTweezer, TweezerArray
from .loading import StochasticLoading, LoadedArray
from .rearrangement import Rearranger, RearrangedArray
from .transport import AtomTransport, Zone

__all__ = [
    "AtomSpecies", "AtomCloud", "MagnetoOpticalTrap", "Rb87", "Rb85",
    "OpticalTweezer", "TweezerArray",
    "StochasticLoading", "LoadedArray",
    "Rearranger", "RearrangedArray",
    "AtomTransport", "Zone",
]
