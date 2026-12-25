"""命令行入口。

用法示例：
  python cli.py bell --shots 1024
  python cli.py ghz --n 3 --shots 1024
  python cli.py custom --qubits 2 --gates "H 0; CNOT 0 1" --shots 1024
  python cli.py analog --atoms "0,0;4,0" --omega 6.283 --time 0.354 --shots 1024
"""
import argparse
import sys

import numpy as np

from quantum_sim import (
    StateVectorSimulator,
    AtomRegister,
    RydbergSimulator,
    parse_circuit,
    bitstring,
    examples,
    QiskitBackend,
    shor,
    algorithms,
    Circuit,
    qasm,
    visualization,
)


def _parse_hamiltonian(text):
    """解析 '1.0*Z0 + 0.5*X0X1' → [(coeff, pauli_string), ...]"""
    terms = []
    for part in text.split("+"):
        part = part.strip()
        if not part:
            continue
        if "*" in part:
            coeff, pstr = part.split("*", 1)
            terms.append((float(coeff.strip()), pstr.strip()))
        else:
            terms.append((1.0, part))
    return terms


def ascii_histogram(counts, width=40):
    total = sum(counts.values())
    if total == 0:
        return ""
    maxc = max(counts.values())
    lines = []
    for k in sorted(counts):
        nbar = int(round(counts[k] / maxc * width)) if maxc else 0
        pct = counts[k] / total * 100.0
        bar = "#" * nbar
        lines.append(f"{k} | {bar:<{width}} | {counts[k]:>6d}  ({pct:5.1f}%)")
    return "\n".join(lines)


def print_results(counts, probabilities, n_qubits):
    print(f"\n测量结果（{sum(counts.values())} shots）:\n")
    print(ascii_histogram(counts))
    print("\n精确概率:")
    for i, p in enumerate(probabilities):
        print(f"  {bitstring(i, n_qubits)}: {p:.4f}")


def run_digital(circuit, shots, backend):
    n = circuit.n_qubits
    if backend == "qiskit":
        counts = QiskitBackend(n).run(circuit, shots=shots)
        total = sum(counts.values())
        probabilities = np.zeros(1 << n)
        for k, v in counts.items():
            probabilities[int(k, 2)] = v / total
    else:
        sim = StateVectorSimulator(n).run(circuit)
        counts, probabilities = sim.measure(shots=shots)
    print_results(counts, probabilities, n)


def main(argv=None):
    parser = argparse.ArgumentParser(description="本地量子计算机模拟器（中性原子平台）")
    sub = parser.add_subparsers(dest="command")

    p_bell = sub.add_parser("bell", help="Bell 态（2 qubits）")
    p_bell.add_argument("--shots", type=int, default=1024)
    p_bell.add_argument("--backend", choices=["numpy", "qiskit"], default="numpy")

    p_ghz = sub.add_parser("ghz", help="GHZ 态（默认 3 qubits）")
    p_ghz.add_argument("--n", type=int, default=3)
    p_ghz.add_argument("--shots", type=int, default=1024)
    p_ghz.add_argument("--backend", choices=["numpy", "qiskit"], default="numpy")

    p_custom = sub.add_parser("custom", help="自定义门电路")
    p_custom.add_argument("--qubits", type=int, required=True)
    p_custom.add_argument("--gates", required=True, help='例: "H 0; CNOT 0 1; RX(0.5) 1"')
    p_custom.add_argument("--shots", type=int, default=1024)
    p_custom.add_argument("--backend", choices=["numpy", "qiskit"], default="numpy")

    p_analog = sub.add_parser("analog", help="中性原子模拟演化（Rydberg 哈密顿量）")
    p_analog.add_argument("--atoms", required=True, help='原子坐标，例: "0,0;4,0;0,4"')
    p_analog.add_argument("--omega", type=float, default=2 * np.pi, help="Rabi 频率（rad/µs）")
    p_analog.add_argument("--delta", type=float, default=0.0, help="失谐（rad/µs）")
    p_analog.add_argument("--time", type=float, required=True, help="演化总时长（µs）")
    p_analog.add_argument("--shots", type=int, default=1024)

    p_shor = sub.add_parser("shor", help="Shor 算法质因数分解")
    p_shor.add_argument("--n", type=int, required=True, help="要分解的数 N")
    p_shor.add_argument("--a", type=int, default=None, help="可选：指定基底 a，仅演示量子求阶")
    p_shor.add_argument("--shots", type=int, default=8)
    p_shor.add_argument("--attempts", type=int, default=20)

    p_grover = sub.add_parser("grover", help="Grover 搜索")
    p_grover.add_argument("--qubits", type=int, required=True, help="量子比特数（搜索空间 2^n）")
    p_grover.add_argument("--target", type=int, required=True, help="目标基矢整数")
    p_grover.add_argument("--shots", type=int, default=1024)
    p_grover.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")

    p_qaoa = sub.add_parser("qaoa", help="QAOA 解 MaxCut")
    p_qaoa.add_argument("--edges", required=True, help='边，例 "0-1;1-2;0-2"')
    p_qaoa.add_argument("--qubits", type=int, required=True)
    p_qaoa.add_argument("--p", type=int, default=1)

    p_vqe = sub.add_parser("vqe", help="VQE 求基态能量")
    p_vqe.add_argument("--qubits", type=int, required=True)
    p_vqe.add_argument("--hamiltonian", required=True, help='例 "1.0*Z0 + 0.5*X0X1"')

    p_qasm = sub.add_parser("qasm", help="打印电路的 OpenQASM 2.0")
    p_qasm.add_argument("--gates", required=True, help='电路字符串，例 "H 0; CNOT 0 1"')
    p_qasm.add_argument("--qubits", type=int, required=True)

    args = parser.parse_args(argv)

    if args.command in ("bell", "ghz", "custom"):
        if args.command == "bell":
            circuit = examples.bell_circuit()
        elif args.command == "ghz":
            circuit = examples.ghz_circuit(args.n)
        else:
            circuit = parse_circuit(args.qubits, args.gates)
        run_digital(circuit, args.shots, args.backend)
    elif args.command == "analog":
        positions = [tuple(map(float, p.split(","))) for p in args.atoms.split(";")]
        reg = AtomRegister(positions)
        print(f"原子寄存器（{reg.n} 个原子）:\n{reg.positions}")
        print(f"阻塞半径 r_b ≈ {reg.blockade_radius(args.omega):.2f} µm")
        sim = RydbergSimulator(reg)
        sim.evolve(args.time, dt=min(args.time / 200.0, 0.01), Omega=args.omega, delta=args.delta)
        counts, probabilities = sim.measure(shots=args.shots)
        print_results(counts, probabilities, reg.n)
    elif args.command == "shor":
        from collections import Counter
        N = args.n
        if args.a is not None:
            L = (N - 1).bit_length()
            m = 2 * L
            vals = shor.shor_order_finding(N, args.a, m=m, shots=args.shots)
            dist = Counter(vals)
            print(f"N={N}, a={args.a}, 计数寄存器 (m={m}) 测量值分布:")
            for c in sorted(dist):
                print(f"  c={c:4d}  (c/2^m={c / (1 << m):.4f})  出现 {dist[c]} 次")
            for c in sorted(dist):
                r = shor.estimate_order(c, m, N, args.a)
                if r:
                    print(f"从 c={c} 连分数估计阶 r={r}，验证 a^r mod N = {pow(args.a, r, N)}")
                    break
            else:
                print("未能从测量值估计出阶（c=0 或需更多 shots）")
        else:
            print(f"对 N = {N} 运行 Shor 算法 ...")
            factor = shor.shor_factor(N, max_attempts=args.attempts, shots=args.shots)
            if factor:
                print(f"找到非平凡因子: {factor}  →  N = {factor} × {N // factor}")
            else:
                print("未找到因子（N 可能是质数，或需要更多尝试）")
    elif args.command == "grover":
        counts, probs, _ = algorithms.grover_search(
            args.qubits, [args.target], shots=args.shots, backend=args.backend)
        print(f"Grover 搜索（N=2^{args.qubits}={1 << args.qubits}，目标 {args.target}）:")
        print(f"目标 |{bitstring(args.target, args.qubits)}> 概率: {probs[args.target]:.4f}")
        print_results(counts, probs, args.qubits)
    elif args.command == "qaoa":
        edges = [tuple(map(int, e.split("-"))) for e in args.edges.split(";")]
        res, params, cut = algorithms.qaoa_maxcut(edges, args.qubits, p=args.p)
        print(f"QAOA MaxCut（{len(edges)} 条边）最优割: {cut:.4f}（最大 {len(edges)}）")
        print(f"最优参数: {np.round(params, 3)}")
    elif args.command == "vqe":
        hamiltonian = _parse_hamiltonian(args.hamiltonian)
        n = args.qubits

        def ansatz(params):
            c = Circuit(n)
            for q in range(n):
                c.ry(q, params[q])
            for q in range(n - 1):
                c.cnot(q, q + 1)
            return c

        res, energy = algorithms.vqe(hamiltonian, ansatz, n, [0.0] * n)
        print(f"VQE 基态能量: {energy:.6f}")
        print(f"最优参数: {np.round(res.x, 3)}")
    elif args.command == "qasm":
        c = parse_circuit(args.qubits, args.gates)
        print(qasm.circuit_to_qasm(c))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
