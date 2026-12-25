"""从零实现模拟器 + 中性原子 Rydberg 模拟的单元测试。

运行：
    python -m unittest discover -s tests -v
（仅依赖 numpy，无第三方测试框架。）
"""
import unittest

import numpy as np

from quantum_sim import (
    StateVectorSimulator,
    Circuit,
    AtomRegister,
    examples,
)


class TestSingleQubitGates(unittest.TestCase):
    def test_x_flips_zero(self):
        sim = StateVectorSimulator(1)
        sim.x(0)
        np.testing.assert_allclose(sim.state, [0, 1], atol=1e-12)

    def test_h_superposition(self):
        sim = StateVectorSimulator(1)
        sim.h(0)
        np.testing.assert_allclose(sim.probabilities(), [0.5, 0.5], atol=1e-12)

    def test_ry_half_pi(self):
        sim = StateVectorSimulator(1)
        sim.ry(0, np.pi / 2)
        p = sim.probabilities()
        np.testing.assert_allclose(p, [0.5, 0.5], atol=1e-12)


class TestTwoQubitGates(unittest.TestCase):
    def test_cnot_flips_target(self):
        sim = StateVectorSimulator(2)
        sim.x(0)          # |10⟩
        sim.cnot(0, 1)    # → |11⟩
        np.testing.assert_allclose(sim.state, [0, 0, 0, 1], atol=1e-12)

    def test_cnot_no_effect_when_control_zero(self):
        sim = StateVectorSimulator(2)
        sim.x(1)          # |01⟩
        sim.cnot(0, 1)    # 控制为 0，目标不变
        np.testing.assert_allclose(sim.state, [0, 1, 0, 0], atol=1e-12)


class TestUnitarity(unittest.TestCase):
    def test_norm_preserved(self):
        sim = StateVectorSimulator(4)
        sim.h(0)
        sim.cnot(0, 1)
        sim.rx(2, 0.7)
        sim.cnot(0, 3)
        sim.ry(1, 1.2)
        sim.rz(3, 0.3)
        self.assertAlmostEqual(np.linalg.norm(sim.state), 1.0, places=12)


class TestExamples(unittest.TestCase):
    def test_bell(self):
        sim = StateVectorSimulator(2).run(examples.bell_circuit())
        p = sim.probabilities()
        np.testing.assert_allclose(p[0], 0.5, atol=1e-12)   # |00⟩
        np.testing.assert_allclose(p[3], 0.5, atol=1e-12)   # |11⟩
        np.testing.assert_allclose(p[1] + p[2], 0.0, atol=1e-12)

    def test_ghz(self):
        sim = StateVectorSimulator(3).run(examples.ghz_circuit(3))
        p = sim.probabilities()
        np.testing.assert_allclose(p[0], 0.5, atol=1e-12)   # |000⟩
        np.testing.assert_allclose(p[7], 0.5, atol=1e-12)   # |111⟩
        self.assertAlmostEqual(p.sum(), 1.0, places=12)


class TestMeasurement(unittest.TestCase):
    def test_counts_sum(self):
        sim = StateVectorSimulator(3).run(examples.ghz_circuit(3))
        counts, _ = sim.measure(shots=1000)
        self.assertEqual(sum(counts.values()), 1000)

    def test_deterministic(self):
        sim = StateVectorSimulator(2)
        sim.x(0)  # |10⟩
        counts, _ = sim.measure(shots=100)
        self.assertEqual(set(counts.keys()), {"10"})

    def test_seed_reproducible(self):
        sim = StateVectorSimulator(2).run(examples.bell_circuit())
        c1, _ = sim.measure(shots=500, seed=42)
        c2, _ = sim.measure(shots=500, seed=42)
        self.assertEqual(c1, c2)


class TestRydberg(unittest.TestCase):
    def test_blockade_suppresses_rr(self):
        sim = examples.rydberg_bell()
        p = sim.probabilities()
        # |11⟩（两个原子同时处于里德堡态）被阻塞抑制
        self.assertLess(p[3], 0.05)
        # |01⟩ 与 |10⟩ 各约占 0.5
        self.assertGreater(p[1], 0.4)
        self.assertGreater(p[2], 0.4)

    def test_register_distances(self):
        reg = AtomRegister.line(3, spacing=5.0)
        d = reg.distances()
        self.assertAlmostEqual(d[0, 1], 5.0, places=12)
        self.assertAlmostEqual(d[0, 2], 10.0, places=12)

    def test_blockade_radius(self):
        reg = AtomRegister.line(2, spacing=4.0)
        rb = reg.blockade_radius(2.0 * np.pi)
        # 4 µm 间距应小于阻塞半径，从而发生阻塞
        self.assertGreater(rb, 4.0)


if __name__ == "__main__":
    unittest.main()
