"""量子纠错层 · 逻辑错误率与阈值扫描。"""
from .simulator import StimSimulator, build_circuit
from .decoder import MWPMDecoder


def logical_error_rate(code, rounds, noise_p, shots=10000):
    """单点的逻辑错误率估计。返回 (ler, 逻辑错误次数, shots)。"""
    circuit = build_circuit(code, rounds, noise_p)
    sim = StimSimulator(circuit)
    dets, obs = sim.sample(shots)
    dec = MWPMDecoder(circuit)
    corrected = dec.decode(dets)
    import numpy as np
    n_err = int(np.sum(np.any(corrected != obs, axis=1)))
    return n_err / shots, n_err, shots


def threshold_scan(code_factory, distances, noise_ps, rounds=None, shots=5000):
    """扫描不同码距 d 与物理错误率 p 下的逻辑错误率，用于画阈值曲线。

    code_factory: 接收 distance 返回码对象（如 lambda d: SurfaceCode(d)）。
    noise_ps: 物理错误率列表。
    返回 dict: {(d, p): ler} 以及二维数组便于绘图。
    """
    import numpy as np
    grid = np.zeros((len(distances), len(noise_ps)))
    for i, d in enumerate(distances):
        code = code_factory(d)
        r = rounds if rounds is not None else d
        for j, p in enumerate(noise_ps):
            ler, _, _ = logical_error_rate(code, r, p, shots=shots)
            grid[i, j] = ler
    return {"distances": distances, "noise_ps": noise_ps, "grid": grid}
