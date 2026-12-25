"""算法测试：Grover、QAOA、VQE。"""
import unittest

import numpy as np

from quantum_sim import StateVectorSimulator, Circuit, algorithms


class TestGrover(unittest.TestCase):
    def test_single_target_2qubit(self):
        # N=4, 标记 |10⟩（index 2），1 次迭代应几乎确定测到目标
        counts, probs, _ = algorithms.grover_search(2, [2], shots=512, seed=0)
        self.assertGreater(probs[2], 0.99)
        self.assertEqual(set(counts.keys()), {"10"})

    def test_target_amplified(self):
        # 无目标场景对照：目标概率显著大于均匀
        _, probs, _ = algorithms.grover_search(3, [5], shots=200, seed=0)
        self.assertGreater(probs[5], 0.9)


class TestPauli(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(algorithms.parse_pauli_string("Z0X1"), [(0, "Z"), (1, "X")])
        self.assertEqual(algorithms.parse_pauli_string("I"), [])

    def test_pauli_expectation(self):
        # |0⟩ 的 ⟨Z⟩ = 1
        state = np.array([1.0, 0.0], dtype=complex)
        self.assertAlmostEqual(algorithms.pauli_expectation(state, [(0, "Z")]), 1.0, places=12)
        # |1⟩ 的 ⟨Z⟩ = -1
        state = np.array([0.0, 1.0], dtype=complex)
        self.assertAlmostEqual(algorithms.pauli_expectation(state, [(0, "Z")]), -1.0, places=12)


class TestVQE(unittest.TestCase):
    def test_single_z_ground_state(self):
        # H = Z，基态 |1⟩，能量 -1。ansatz: Ry(θ)|0⟩
        def ansatz(params):
            c = Circuit(1)
            c.ry(0, params[0])
            return c
        res, energy = algorithms.vqe([(1.0, "Z0")], ansatz, 1, [0.0], maxiter=100)
        self.assertLess(energy, -0.98)

    def test_xx_ground_state(self):
        # H = X0X1，基态是纠缠态 (|01⟩-|10⟩)/√2 之类，能量 -1
        def ansatz(params):
            c = Circuit(2)
            c.ry(0, params[0])
            c.cnot(0, 1)
            c.ry(1, params[1])
            return c
        res, energy = algorithms.vqe([(1.0, "X0X1")], ansatz, 2, [0.5, 0.5], maxiter=150)
        self.assertLess(energy, -0.9)


class TestQAOA(unittest.TestCase):
    def test_single_edge_maxcut(self):
        # 两点一条边，最大割 = 1
        res, params, cut = algorithms.qaoa_maxcut([(0, 1)], 2, p=1, maxiter=200, seed=0)
        self.assertGreater(cut, 0.99)

    def test_triangle_maxcut(self):
        # 三角形，最大割 = 2（最多切两条边）
        edges = [(0, 1), (1, 2), (0, 2)]
        res, params, cut = algorithms.qaoa_maxcut(edges, 3, p=2, maxiter=300, seed=1)
        self.assertGreater(cut, 1.8)


if __name__ == "__main__":
    unittest.main()
