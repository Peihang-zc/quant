"""轻量电路表示。

电路 = 指令列表 [(name, qubits, params), ...]，例如：
    [("H", (0,), {}), ("CNOT", (0, 1), {}), ("RX", (2,), {"theta": 0.5})]
"""


class Circuit:
    def __init__(self, n_qubits: int):
        self.n_qubits = int(n_qubits)
        self.instructions = []

    def _check(self, *qs):
        for q in qs:
            if not (0 <= q < self.n_qubits):
                raise ValueError(f"量子比特 {q} 超出范围 0..{self.n_qubits - 1}")

    def _add(self, name, qubits, params=None):
        self.instructions.append((name, tuple(qubits), params or {}))

    # 单比特门
    def h(self, q):
        self._check(q)
        self._add("H", [q])

    def x(self, q):
        self._check(q)
        self._add("X", [q])

    def y(self, q):
        self._check(q)
        self._add("Y", [q])

    def z(self, q):
        self._check(q)
        self._add("Z", [q])

    def rx(self, q, theta):
        self._check(q)
        self._add("RX", [q], {"theta": float(theta)})

    def ry(self, q, theta):
        self._check(q)
        self._add("RY", [q], {"theta": float(theta)})

    def rz(self, q, theta):
        self._check(q)
        self._add("RZ", [q], {"theta": float(theta)})

    def p(self, q, phi):
        self._check(q)
        self._add("P", [q], {"phi": float(phi)})

    # 两比特门
    def cp(self, a, b, phi):
        self._check(a, b)
        self._add("CP", [a, b], {"phi": float(phi)})

    def cnot(self, control, target):
        self._check(control, target)
        self._add("CNOT", [control, target])

    def cz(self, control, target):
        self._check(control, target)
        self._add("CZ", [control, target])

    def swap(self, a, b):
        self._check(a, b)
        self._add("SWAP", [a, b])

    def u(self, q, theta, phi, lam):
        self._check(q)
        self._add("U3", [q], {"theta": float(theta), "phi": float(phi), "lam": float(lam)})

    def rxx(self, a, b, theta):
        self._check(a, b)
        self._add("RXX", [a, b], {"theta": float(theta)})

    def ryy(self, a, b, theta):
        self._check(a, b)
        self._add("RYY", [a, b], {"theta": float(theta)})

    def rzz(self, a, b, theta):
        self._check(a, b)
        self._add("RZZ", [a, b], {"theta": float(theta)})

    # 三比特门
    def ccx(self, c1, c2, t):
        self._check(c1, c2, t)
        self._add("CCX", [c1, c2, t])

    def cswap(self, c, a, b):
        self._check(c, a, b)
        self._add("CSWAP", [c, a, b])

    def __iter__(self):
        return iter(self.instructions)

    def __len__(self):
        return len(self.instructions)


def parse_circuit(n_qubits: int, text: str) -> Circuit:
    """解析形如 "H 0; CNOT 0 1; RX(0.5) 1" 的电路字符串。

    支持：
      H/X/Y/Z q
      RX/RY/RZ(theta) q
      CNOT/CZ/SWAP c t
    多条指令用分号 ';' 分隔。
    """
    circuit = Circuit(n_qubits)
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        tokens = chunk.replace("(", " ").replace(")", " ").replace(",", " ").split()
        gate = tokens[0].upper()
        if gate in ("H", "X", "Y", "Z"):
            if len(tokens) < 2:
                raise ValueError(f"指令缺少比特: {chunk}")
            getattr(circuit, gate.lower())(int(tokens[1]))
        elif gate in ("RX", "RY", "RZ"):
            if len(tokens) < 3:
                raise ValueError(f"指令缺少角度或比特: {chunk}")
            theta = float(tokens[1])
            q = int(tokens[2])
            getattr(circuit, gate.lower())(q, theta)
        elif gate == "P":
            if len(tokens) < 3:
                raise ValueError(f"指令缺少角度或比特: {chunk}")
            circuit.p(int(tokens[2]), float(tokens[1]))
        elif gate == "CP":
            if len(tokens) < 4:
                raise ValueError(f"指令缺少角度或两个比特: {chunk}")
            circuit.cp(int(tokens[2]), int(tokens[3]), float(tokens[1]))
        elif gate == "U3":
            if len(tokens) < 5:
                raise ValueError(f"指令缺少参数或比特: {chunk}")
            circuit.u(int(tokens[4]), float(tokens[1]), float(tokens[2]), float(tokens[3]))
        elif gate in ("RXX", "RYY", "RZZ"):
            if len(tokens) < 4:
                raise ValueError(f"指令缺少角度或两个比特: {chunk}")
            getattr(circuit, gate.lower())(int(tokens[2]), int(tokens[3]), float(tokens[1]))
        elif gate == "CCX":
            if len(tokens) < 4:
                raise ValueError(f"指令缺少三个比特: {chunk}")
            circuit.ccx(int(tokens[1]), int(tokens[2]), int(tokens[3]))
        elif gate == "CSWAP":
            if len(tokens) < 4:
                raise ValueError(f"指令缺少三个比特: {chunk}")
            circuit.cswap(int(tokens[1]), int(tokens[2]), int(tokens[3]))
        elif gate in ("CNOT", "CZ", "SWAP"):
            if len(tokens) < 3:
                raise ValueError(f"指令缺少两个比特: {chunk}")
            getattr(circuit, gate.lower())(int(tokens[1]), int(tokens[2]))
        else:
            raise ValueError(f"未知门: {gate}")
    return circuit
