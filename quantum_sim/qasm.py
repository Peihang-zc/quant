"""OpenQASM 2.0 导入/导出（与 Qiskit 生态互通）。"""
import re

from .circuit import Circuit


def circuit_to_qasm(circuit: Circuit) -> str:
    """把 Circuit 导出为 OpenQASM 2.0 字符串。"""
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circuit.n_qubits}];"]
    for name, qubits, params in circuit.instructions:
        qs = ",".join(f"q[{q}]" for q in qubits)
        if name == "H": lines.append(f"h {qs};")
        elif name == "X": lines.append(f"x {qs};")
        elif name == "Y": lines.append(f"y {qs};")
        elif name == "Z": lines.append(f"z {qs};")
        elif name == "RX": lines.append(f"rx({params['theta']}) {qs};")
        elif name == "RY": lines.append(f"ry({params['theta']}) {qs};")
        elif name == "RZ": lines.append(f"rz({params['theta']}) {qs};")
        elif name == "P": lines.append(f"u1({params['phi']}) {qs};")
        elif name == "CP": lines.append(f"cu1({params['phi']}) {qs};")
        elif name == "CNOT": lines.append(f"cx {qs};")
        elif name == "CZ": lines.append(f"cz {qs};")
        elif name == "SWAP": lines.append(f"swap {qs};")
        elif name == "CCX": lines.append(f"ccx {qs};")
        elif name == "CSWAP": lines.append(f"cswap {qs};")
        elif name == "U3": lines.append(f"u3({params['theta']},{params['phi']},{params['lam']}) {qs};")
        elif name == "RXX": lines.append(f"rxx({params['theta']}) {qs};")
        elif name == "RYY": lines.append(f"ryy({params['theta']}) {qs};")
        elif name == "RZZ": lines.append(f"rzz({params['theta']}) {qs};")
        else: raise ValueError(f"无法导出该门: {name}")
    return "\n".join(lines) + "\n"


def qasm_to_circuit(qasm_str: str) -> Circuit:
    """解析 OpenQASM 2.0 字符串为 Circuit。"""
    raw = []
    n_qubits = None
    for line in qasm_str.splitlines():
        line = line.split("//")[0].strip()
        if not line or line.startswith("OPENQASM") or line.startswith("include"):
            continue
        if line.startswith("qreg"):
            m = re.search(r"qreg\s+\w+\[(\d+)\]", line)
            n_qubits = int(m.group(1))
            continue
        if line.startswith(("creg", "measure", "barrier")):
            continue
        raw.append(line)

    # 解析门指令
    parsed = []
    for line in raw:
        line = line.rstrip(";").strip()
        if not line:
            continue
        if "(" in line:
            name = line[: line.index("(")].strip().lower()
            body = line[line.index("(") + 1: line.index(")")]
            params = [float(x) for x in body.split(",") if x.strip()]
            rest = line[line.index(")") + 1:]
        else:
            parts = line.split()
            name = parts[0].lower()
            params = []
            rest = line[len(parts[0]):]
        qubits = [int(q) for q in re.findall(r"\[(\d+)\]", rest)]
        parsed.append((name, params, qubits))

    if n_qubits is None:
        maxq = max((q for _, _, qs in parsed for q in qs), default=0)
        n_qubits = maxq + 1

    circuit = Circuit(n_qubits)
    for name, params, qubits in parsed:
        q = qubits[0] if qubits else 0
        if name == "h": circuit.h(q)
        elif name == "x": circuit.x(q)
        elif name == "y": circuit.y(q)
        elif name == "z": circuit.z(q)
        elif name == "rx": circuit.rx(q, params[0])
        elif name == "ry": circuit.ry(q, params[0])
        elif name == "rz": circuit.rz(q, params[0])
        elif name == "u1": circuit.p(q, params[0])
        elif name == "u3": circuit.u(q, params[0], params[1], params[2])
        elif name == "cx": circuit.cnot(qubits[0], qubits[1])
        elif name == "cz": circuit.cz(qubits[0], qubits[1])
        elif name == "swap": circuit.swap(qubits[0], qubits[1])
        elif name == "ccx": circuit.ccx(qubits[0], qubits[1], qubits[2])
        elif name == "cswap": circuit.cswap(qubits[0], qubits[1], qubits[2])
        elif name == "rxx": circuit.rxx(qubits[0], qubits[1], params[0])
        elif name == "ryy": circuit.ryy(qubits[0], qubits[1], params[0])
        elif name == "rzz": circuit.rzz(qubits[0], qubits[1], params[0])
        else: raise ValueError(f"不支持的 QASM 门: {name}")
    return circuit
