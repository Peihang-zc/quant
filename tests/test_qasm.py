"""OpenQASM 导入/导出测试。"""
import unittest

import numpy as np

from quantum_sim import Circuit, StateVectorSimulator, qasm


class TestQASM(unittest.TestCase):
    def test_roundtrip_instructions(self):
        c = Circuit(3)
        c.h(0)
        c.cnot(0, 1)
        c.rx(2, 0.5)
        c.ry(1, 1.2)
        c.rz(0, 0.3)
        c.ccx(0, 1, 2)
        s = qasm.circuit_to_qasm(c)
        c2 = qasm.qasm_to_circuit(s)
        self.assertEqual(c2.n_qubits, 3)
        self.assertEqual(len(c2.instructions), len(c.instructions))

    def test_roundtrip_statevector(self):
        c = Circuit(2)
        c.h(0)
        c.cnot(0, 1)
        c.rz(1, 0.7)
        c2 = qasm.qasm_to_circuit(qasm.circuit_to_qasm(c))
        s1 = StateVectorSimulator(2).run(c).state
        s2 = StateVectorSimulator(2).run(c2).state
        np.testing.assert_allclose(s1, s2, atol=1e-12)

    def test_export_format(self):
        c = Circuit(2)
        c.h(0)
        c.cnot(0, 1)
        s = qasm.circuit_to_qasm(c)
        self.assertIn("OPENQASM 2.0;", s)
        self.assertIn("h q[0];", s)
        self.assertIn("cx q[0],q[1];", s)


if __name__ == "__main__":
    unittest.main()
