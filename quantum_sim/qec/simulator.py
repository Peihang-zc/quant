"""量子纠错层 · stim 稳定子模拟器封装。"""
import numpy as np
import stim

from .surface_code import SurfaceCode, ColorCode, RepetitionCode


def build_circuit(code, rounds, noise_p, **kw):
    """用 stim 生成含噪声的纠错电路。

    参数：
    - code：SurfaceCode / ColorCode / RepetitionCode
    - rounds：纠错轮数
    - noise_p：物理错误率（after_clifford_depolarization，即每次 Clifford 门后的退极化概率）
    """
    return stim.Circuit.generated(
        code.stim_code_name(),
        distance=code.distance,
        rounds=rounds,
        after_clifford_depolarization=noise_p,
        **kw,
    )


class StimSimulator:
    """stim 稳定子模拟器：采样探测事件与逻辑观测量。"""

    def __init__(self, circuit):
        self.circuit = circuit

    @classmethod
    def from_code(cls, code, rounds, noise_p, **kw):
        return cls(build_circuit(code, rounds, noise_p, **kw))

    def sample_detections(self, shots):
        """采样探测事件（syndrome），形状 (shots, n_detectors)，dtype bool。"""
        sampler = self.circuit.compile_detector_sampler()
        return sampler.sample(shots)

    def sample_observables(self, shots):
        """采样逻辑观测量（0=无逻辑错误，1=有），形状 (shots, n_observables)。"""
        sampler = self.circuit.compile_detector_sampler()
        _, obs = sampler.sample(shots, separate_observables=True)
        return obs

    def sample(self, shots):
        """同时返回 (detections, observables)。"""
        sampler = self.circuit.compile_detector_sampler()
        return sampler.sample(shots, separate_observables=True)

    @property
    def n_detectors(self):
        return self.circuit.num_detectors

    @property
    def n_observables(self):
        return self.circuit.num_observables
