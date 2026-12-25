"""量子纠错层 · MWPM 解码器（pymatching）。"""
import numpy as np
import pymatching


class MWPMDecoder:
    """最小权完美匹配（MWPM）解码器。"""

    def __init__(self, circuit):
        self.circuit = circuit
        self.matching = pymatching.Matching.from_stim_circuit(circuit)

    def decode(self, detections):
        """把探测事件解码为「预测的逻辑观测量翻转」。

        detections: (shots, n_detectors) bool 数组。
        返回 (shots, n_observables) bool 数组。
        """
        return self.matching.decode_batch(detections)

    def logical_errors(self, shots):
        """解码并统计逻辑错误率：返回 (ler, 逻辑错误次数, 总次数)。"""
        dets, obs = _sample(self.circuit, shots)
        corrected = self.decode(dets)
        n_err = int(np.sum(np.any(corrected != obs, axis=1)))
        return n_err / shots, n_err, shots


def _sample(circuit, shots):
    sampler = circuit.compile_detector_sampler()
    dets, obs = sampler.sample(shots, separate_observables=True)
    return dets, obs
