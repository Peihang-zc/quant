"""可选后端：Qiskit + Qiskit Aer 封装。

仅在已安装 qiskit 与 qiskit-aer 时可用；否则抛错并提示安装命令。
"""
from .circuit import Circuit


class QiskitBackend:
    """把本项目的 Circuit 翻译成 Qiskit 电路，并在 AerSimulator 上运行。"""

    def __init__(self, n_qubits):
        self.n_qubits = n_qubits

    def _import(self):
        try:
            from qiskit import QuantumCircuit
            from qiskit_aer import AerSimulator
            return QuantumCircuit, AerSimulator
        except ImportError as exc:
            raise RuntimeError(
                "未安装 Qiskit/Aer。请先执行: pip install qiskit qiskit-aer"
            ) from exc

    def build_qiskit_circuit(self, circuit):
        QuantumCircuit, _ = self._import()
        qc = QuantumCircuit(self.n_qubits, self.n_qubits)
        for name, qubits, params in circuit.instructions:
            q = qubits[0]
            if name == "H":
                qc.h(q)
            elif name == "X":
                qc.x(q)
            elif name == "Y":
                qc.y(q)
            elif name == "Z":
                qc.z(q)
            elif name == "RX":
                qc.rx(params["theta"], q)
            elif name == "RY":
                qc.ry(params["theta"], q)
            elif name == "RZ":
                qc.rz(params["theta"], q)
            elif name == "P":
                qc.p(params["phi"], q)
            elif name == "CP":
                qc.cp(params["phi"], qubits[0], qubits[1])
            elif name == "U3":
                qc.u(params["theta"], params["phi"], params["lam"], q)
            elif name == "CNOT":
                qc.cx(qubits[0], qubits[1])
            elif name == "CZ":
                qc.cz(qubits[0], qubits[1])
            elif name == "SWAP":
                qc.swap(qubits[0], qubits[1])
            elif name == "RXX":
                qc.rxx(params["theta"], qubits[0], qubits[1])
            elif name == "RYY":
                qc.ryy(params["theta"], qubits[0], qubits[1])
            elif name == "RZZ":
                qc.rzz(params["theta"], qubits[0], qubits[1])
            elif name == "CCX":
                qc.ccx(qubits[0], qubits[1], qubits[2])
            elif name == "CSWAP":
                qc.cswap(qubits[0], qubits[1], qubits[2])
            else:
                raise ValueError(f"未知门: {name}")
        qc.measure(range(self.n_qubits), range(self.n_qubits))
        return qc

    def run(self, circuit, shots=1024, seed=None):
        _, AerSimulator = self._import()
        qc = self.build_qiskit_circuit(circuit)
        sim = AerSimulator()
        job = sim.run(qc, shots=int(shots), seed_simulator=seed)
        counts = job.result().get_counts()
        # Qiskit 默认小端序（qubit 0 在最低位），反转以匹配本项目「qubit 0 为最高位」约定
        return {k[::-1]: v for k, v in counts.items()}
