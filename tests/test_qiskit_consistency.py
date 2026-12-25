"""与 Qiskit/Aer 的一致性对照测试（可选，需安装 qiskit）。"""
import unittest

import numpy as np

from quantum_sim import Circuit, StateVectorSimulator, QiskitBackend


def _qiskit_available():
    try:
        import qiskit  # noqa
        import qiskit_aer  # noqa
        return True
    except Exception:
        return False


class TestQiskitConsistency(unittest.TestCase):
    def _compare(self, circuit, shots=20000, delta=0.05):
        if not _qiskit_available():
            self.skipTest("qiskit 不可用")
        n = circuit.n_qubits
        my_probs = StateVectorSimulator(n).run(circuit).probabilities()
        counts = QiskitBackend(n).run(circuit, shots=shots, seed=42)
        total = sum(counts.values())
        for i in range(1 << n):
            qiskit_prob = counts.get(format(i, f"0{n}b"), 0) / total
            self.assertAlmostEqual(float(my_probs[i]), qiskit_prob, delta=delta)

    def test_bell(self):
        c = Circuit(2)
        c.h(0)
        c.cnot(0, 1)
        self._compare(c)

    def test_ghz(self):
        c = Circuit(3)
        c.h(0)
        c.cnot(0, 1)
        c.cnot(0, 2)
        self._compare(c)

    def test_toffoli(self):
        c = Circuit(3)
        c.x(0)
        c.x(1)
        c.ccx(0, 1, 2)
        self._compare(c)

    def test_rxx_entangle(self):
        c = Circuit(2)
        c.h(0)
        c.h(1)
        c.rxx(0, 1, np.pi / 2)
        self._compare(c)

    def test_u3(self):
        c = Circuit(1)
        c.u(0, 0.5, 0.3, 1.1)
        self._compare(c)


if __name__ == "__main__":
    unittest.main()
