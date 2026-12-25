"""Shor 算法与 QFT 的单元测试。

运行：python -m unittest discover -s tests -v
"""
import unittest
from collections import Counter

import numpy as np

from quantum_sim import StateVectorSimulator
from quantum_sim import shor


class TestNumberTheory(unittest.TestCase):
    def test_is_prime(self):
        self.assertTrue(shor.is_prime(2))
        self.assertTrue(shor.is_prime(17))
        self.assertTrue(shor.is_prime(97))
        self.assertFalse(shor.is_prime(1))
        self.assertFalse(shor.is_prime(15))
        self.assertFalse(shor.is_prime(91))

    def test_perfect_power(self):
        self.assertEqual(shor.perfect_power(9), 3)
        self.assertEqual(shor.perfect_power(27), 3)
        self.assertIn(shor.perfect_power(16), (2, 4))
        self.assertIsNone(shor.perfect_power(15))

    def test_integer_order(self):
        self.assertEqual(shor.integer_order(2, 15), 4)
        self.assertEqual(shor.integer_order(4, 15), 2)
        self.assertEqual(shor.integer_order(7, 15), 4)

    def test_continued_fraction(self):
        cf = shor.continued_fraction(1, 2, 10)
        self.assertEqual(cf[-1], (1, 2))


class TestQFT(unittest.TestCase):
    def _matrix(self, n, circuit):
        dim = 1 << n
        M = np.zeros((dim, dim), dtype=complex)
        for col in range(dim):
            sim = StateVectorSimulator(n)
            sim.state = np.zeros(dim, dtype=complex)
            sim.state[col] = 1.0
            sim.run(circuit)
            M[:, col] = sim.state
        return M

    def test_qft_circuit_matches_matrix(self):
        for n in (1, 2, 3):
            M = self._matrix(n, shor.qft_circuit(n))
            np.testing.assert_allclose(M, shor.qft_matrix(n), atol=1e-12)

    def test_iqft_inverts_qft(self):
        Q = shor.qft_matrix(3)
        IQ = shor.iqft_matrix(3)
        np.testing.assert_allclose(IQ @ Q, np.eye(8), atol=1e-12)

    def test_qft_of_zero_state(self):
        sim = StateVectorSimulator(3).run(shor.qft_circuit(3))
        np.testing.assert_allclose(sim.probabilities(), np.full(8, 1 / 8), atol=1e-12)


class TestShor(unittest.TestCase):
    def test_order_finding_peaks(self):
        # N=15, a=2, 阶 r=4, m=8 → 峰值在 {0, 64, 128, 192}
        vals = shor.shor_order_finding(15, 2, m=8, shots=400, seed=0)
        dist = Counter(vals)
        expected = {0, 64, 128, 192}
        total = sum(dist.values())
        hits = sum(cnt for c, cnt in dist.items() if c in expected)
        self.assertGreaterEqual(hits / total, 0.95)

    def test_estimate_order(self):
        self.assertEqual(shor.estimate_order(64, 8, 15, 2), 4)
        self.assertEqual(shor.estimate_order(128, 8, 15, 2), 4)

    def test_factor_15(self):
        self.assertIn(shor.shor_factor(15, shots=8, seed=1), (3, 5))

    def test_factor_21(self):
        self.assertIn(shor.shor_factor(21, shots=8, seed=2), (3, 7))

    def test_factor_even(self):
        self.assertEqual(shor.shor_factor(10), 2)


if __name__ == "__main__":
    unittest.main()
