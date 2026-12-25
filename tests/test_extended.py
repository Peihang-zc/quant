"""扩展功能测试：新门集、密度矩阵/噪声、GPU 后端。"""
import unittest

import numpy as np

from quantum_sim import StateVectorSimulator, DensityMatrixSimulator, examples
from quantum_sim import gates


class TestNewGates(unittest.TestCase):
    def test_ccx_toffoli(self):
        sim = StateVectorSimulator(3)
        sim.x(0)
        sim.x(1)          # |110⟩
        sim.ccx(0, 1, 2)  # → |111⟩
        np.testing.assert_allclose(sim.state, [0, 0, 0, 0, 0, 0, 0, 1], atol=1e-12)

    def test_ccx_no_flip(self):
        sim = StateVectorSimulator(3)
        sim.x(0)
        sim.x(2)          # |101⟩（控制不全为 1）
        sim.ccx(0, 1, 2)
        np.testing.assert_allclose(sim.state, [0, 0, 0, 0, 0, 1, 0, 0], atol=1e-12)

    def test_cswap_fredkin(self):
        sim = StateVectorSimulator(3)
        sim.x(0)
        sim.x(2)          # |101⟩
        sim.cswap(0, 1, 2)  # 控制=1，交换 1,2 → |110⟩
        np.testing.assert_allclose(sim.state, [0, 0, 0, 0, 0, 0, 1, 0], atol=1e-12)

    def test_u3(self):
        sim = StateVectorSimulator(1)
        sim.u(0, np.pi / 2, 0.0, 0.0)
        np.testing.assert_allclose(sim.probabilities(), [0.5, 0.5], atol=1e-12)

    def test_rxx(self):
        sim = StateVectorSimulator(2)
        sim.rxx(0, 1, np.pi)  # |00⟩ → -i|11⟩
        p = sim.probabilities()
        np.testing.assert_allclose(p[3], 1.0, atol=1e-12)

    def test_rzz_diagonal(self):
        sim = StateVectorSimulator(2)
        sim.h(0)
        sim.h(1)
        sim.rzz(0, 1, np.pi / 2)
        self.assertAlmostEqual(float(np.linalg.norm(sim.state)), 1.0, places=12)

    def test_cu_equals_cnot(self):
        sim = StateVectorSimulator(2)
        sim.x(0)          # |10⟩
        sim.cu(0, 1, gates.X)  # 受控 X = CNOT → |11⟩
        np.testing.assert_allclose(sim.state, [0, 0, 0, 1], atol=1e-12)


class TestDensityMatrix(unittest.TestCase):
    def test_bell_reduced_density_matrix(self):
        dm = DensityMatrixSimulator(2)
        dm.h(0)
        dm.cnot(0, 1)  # Bell 态
        r = dm.reduced_density_matrix([0])
        np.testing.assert_allclose(r, 0.5 * np.eye(2), atol=1e-12)

    def test_bell_probs(self):
        dm = DensityMatrixSimulator(2)
        dm.h(0)
        dm.cnot(0, 1)
        p = dm.probabilities()
        np.testing.assert_allclose(p[0], 0.5, atol=1e-12)
        np.testing.assert_allclose(p[3], 0.5, atol=1e-12)

    def test_depolarizing_mixes(self):
        dm = DensityMatrixSimulator(1)
        dm.depolarizing(0, 1.0)  # 完全退极化 → I/2
        self.assertAlmostEqual(dm.purity(), 0.5, places=12)

    def test_amplitude_damping_relaxes(self):
        dm = DensityMatrixSimulator(1)
        dm.x(0)                 # |1⟩
        dm.amplitude_damping(0, 1.0)  # → |0⟩
        np.testing.assert_allclose(dm.probabilities(), [1.0, 0.0], atol=1e-12)

    def test_pure_state_purity_one(self):
        dm = DensityMatrixSimulator(2)
        dm.h(0)
        dm.cnot(0, 1)
        self.assertAlmostEqual(dm.purity(), 1.0, places=12)


class TestGPU(unittest.TestCase):
    def _cupy_available(self):
        try:
            import cupy  # noqa
            return True
        except Exception:
            return False

    def test_bell_on_gpu(self):
        if not self._cupy_available():
            self.skipTest("cupy 不可用")
        sim_cpu = StateVectorSimulator(2, backend="numpy").run(examples.bell_circuit())
        sim_gpu = StateVectorSimulator(2, backend="cupy").run(examples.bell_circuit())
        np.testing.assert_allclose(sim_gpu.statevector(), sim_cpu.statevector(), atol=1e-12)

    def test_shor_on_gpu(self):
        if not self._cupy_available():
            self.skipTest("cupy 不可用")
        from collections import Counter
        from quantum_sim import shor
        vals = shor.shor_order_finding(15, 2, m=8, shots=200, seed=0, backend="cupy")
        dist = Counter(vals)
        expected = {0, 64, 128, 192}
        total = sum(dist.values())
        hits = sum(k for c, k in dist.items() if c in expected)
        self.assertGreaterEqual(hits / total, 0.95)


if __name__ == "__main__":
    unittest.main()
