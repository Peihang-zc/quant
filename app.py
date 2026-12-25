"""Streamlit 网页界面。运行：streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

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

st.set_page_config(page_title="中性原子量子模拟器", layout="wide")
st.title("⚛️ 本地量子计算机模拟器（中性原子平台 · MVP）")
st.caption("纯本地运行：从零 NumPy 态矢量模拟 + 中性原子里德堡哈密顿量模拟")

mode = st.sidebar.radio(
    "模式",
    ["数字门电路（Bell / GHZ）", "自定义门电路", "量子算法（Grover/QAOA/VQE）", "Shor 算法（质因数分解）", "中性原子模拟演化"],
)


def bar_chart_of(counts_or_probs):
    """把 dict[str, number] 画成以态为 x 轴的柱状图。"""
    df = pd.DataFrame({"value": counts_or_probs})
    st.bar_chart(df)


if mode == "数字门电路（Bell / GHZ）":
    st.header("数字门电路示例")
    c1, c2 = st.columns(2)
    example = c1.selectbox("示例", ["Bell 态 (2 qubits)", "GHZ 态 (3 qubits)", "GHZ 态 (4 qubits)"])
    backend = c2.selectbox("后端", ["NumPy（从零实现）", "NumPy（GPU 加速）", "Qiskit/Aer（可选）"])
    shots = st.slider("shots", 128, 100000, 1024, step=128)

    if st.button("运行", type="primary"):
        n = 2 if "Bell" in example else (4 if "4" in example else 3)
        circuit = examples.bell_circuit() if "Bell" in example else examples.ghz_circuit(n)
        counts, probs = None, None
        with st.spinner("模拟中..."):
            if backend.startswith("Qiskit"):
                try:
                    counts = QiskitBackend(n).run(circuit, shots=shots)
                except RuntimeError as e:
                    st.error(str(e))
            else:
                be = "cupy" if "GPU" in backend else "numpy"
                sim = StateVectorSimulator(n, backend=be).run(circuit)
                counts, probs = sim.measure(shots=shots)
        if counts:
            st.subheader("测量计数直方图")
            bar_chart_of(counts)
            if probs is not None:
                st.subheader("精确概率")
                bar_chart_of({bitstring(i, n): float(p) for i, p in enumerate(probs)})
            st.dataframe([{"态": k, "次数": v} for k, v in sorted(counts.items())])

elif mode == "自定义门电路":
    st.header("自定义门电路")
    n = int(st.number_input("量子比特数", 2, 20, 2, step=1))
    gates_text = st.text_input("电路（分号分隔）", "H 0; CNOT 0 1")
    use_gpu = st.checkbox("使用 GPU（CuPy）", value=False)
    shots = st.slider("shots", 128, 100000, 1024, step=128)
    st.caption('支持: H/X/Y/Z、RX/RY/RZ(θ)、CNOT/CZ/SWAP、CCX/CSWAP、U3(θ,φ,λ)、RXX/RYY/RZZ(θ)。例: "H 0; CNOT 0 1; RX(0.5) 1"')
    if st.button("运行", type="primary"):
        try:
            circuit = parse_circuit(n, gates_text)
            st.code(visualization.ascii_circuit(circuit), language=None)
            sim = StateVectorSimulator(n, backend="cupy" if use_gpu else "numpy").run(circuit)
            counts, probs = sim.measure(shots=shots)
        except Exception as e:
            st.error(f"电路解析或运行出错: {e}")
        else:
            st.subheader("测量计数直方图")
            bar_chart_of(counts)
            st.subheader("精确概率")
            bar_chart_of({bitstring(i, n): float(p) for i, p in enumerate(probs)})

elif mode == "Shor 算法（质因数分解）":
    st.header("Shor 算法：质因数分解")
    st.caption("量子相位估计求模阶 + 连分数 + 经典后处理")
    N = int(st.number_input("要分解的数 N", 3, 200, 15, step=2))
    use_a = st.checkbox("指定基底 a（仅演示量子求阶）", value=False)
    a = None
    if use_a:
        a = int(st.number_input("基底 a", 2, max(2, N - 1), 2, step=1))
    shots = st.slider("量子求阶 shots", 1, 64, 8, step=1)
    if st.button("运行 Shor", type="primary"):
        from collections import Counter
        if a is not None:
            try:
                L = (N - 1).bit_length()
                m = 2 * L
                vals = shor.shor_order_finding(N, a, m=m, shots=shots)
                st.write("计数寄存器测量值分布:")
                st.bar_chart(pd.DataFrame({"count": dict(Counter(vals))}))
                found = False
                for c in sorted(set(vals)):
                    r = shor.estimate_order(c, m, N, a)
                    if r:
                        st.success(f"从 c={c} 估计阶 r={r}，验证 a^r mod N = {pow(a, r, N)}")
                        found = True
                        break
                if not found:
                    st.warning("未能从测量值估计出阶（c=0 或需更多 shots）")
            except Exception as e:
                st.error(str(e))
        else:
            try:
                factor = shor.shor_factor(N, shots=shots)
                if factor:
                    st.success(f"找到非平凡因子：{factor}  →  N = {factor} × {N // factor}")
                else:
                    st.warning("未找到因子（N 可能是质数）")
            except Exception as e:
                st.error(str(e))

elif mode == "量子算法（Grover/QAOA/VQE）":
    st.header("量子算法")
    algo = st.selectbox("算法", ["Grover 搜索", "QAOA（MaxCut）", "VQE（基态能量）"])
    use_gpu = st.checkbox("使用 GPU（CuPy）", value=False)
    be = "cupy" if use_gpu else "numpy"

    if algo == "Grover 搜索":
        n = int(st.number_input("量子比特数", 2, 16, 4, step=1))
        target = int(st.number_input("目标基矢整数", 0, (1 << n) - 1, 5, step=1))
        shots = st.slider("shots", 128, 100000, 1024, step=128)
        if st.button("运行 Grover", type="primary"):
            try:
                counts, probs, _ = algorithms.grover_search(n, [target], shots=shots, backend=be)
                st.success(f"目标 |{bitstring(target, n)}⟩ 概率: {probs[target]:.4f}")
                bar_chart_of(counts)
            except Exception as e:
                st.error(str(e))
    elif algo == "QAOA（MaxCut）":
        edges_text = st.text_input("边（a-b;c-d）", "0-1;1-2;0-2")
        n = int(st.number_input("节点数（量子比特）", 2, 12, 3, step=1))
        p = int(st.number_input("层数 p", 1, 4, 1, step=1))
        if st.button("运行 QAOA", type="primary"):
            try:
                edges = [tuple(map(int, e.split("-"))) for e in edges_text.split(";")]
                res, params, cut = algorithms.qaoa_maxcut(edges, n, p=p, backend=be, maxiter=200)
                st.success(f"最优割: {cut:.4f} / {len(edges)}")
                st.write(f"最优参数: {np.round(params, 3)}")
            except Exception as e:
                st.error(str(e))
    else:
        n = int(st.number_input("量子比特数", 1, 8, 2, step=1))
        h_text = st.text_input("哈密顿量（系数*泡利串，+ 分隔）", "1.0*Z0Z1")
        if st.button("运行 VQE", type="primary"):
            try:
                hamiltonian = []
                for part in h_text.split("+"):
                    part = part.strip()
                    if not part:
                        continue
                    if "*" in part:
                        c, ps = part.split("*", 1)
                        hamiltonian.append((float(c.strip()), ps.strip()))
                    else:
                        hamiltonian.append((1.0, part))

                def ansatz(params):
                    c = Circuit(n)
                    for q in range(n):
                        c.ry(q, params[q])
                    for q in range(n - 1):
                        c.cnot(q, q + 1)
                    return c

                res, energy = algorithms.vqe(hamiltonian, ansatz, n, [0.0] * n)
                st.success(f"基态能量: {energy:.6f}")
            except Exception as e:
                st.error(str(e))

else:
    st.header("中性原子模拟演化（Rydberg 哈密顿量）")
    st.caption("H(t) = (Ω/2)Σσ_x - δΣn + Σ V_ij n_i n_j，其中 V_ij = C6/r^6")
    preset = st.selectbox("排布预设", ["两原子（阻塞演示）", "一维链 ×4", "正方形 2×2", "自定义坐标"])
    omega = st.number_input("Ω Rabi 频率 (rad/µs)", 0.1, 100.0, 2 * np.pi, step=0.5)
    delta = st.number_input("δ 失谐 (rad/µs)", -50.0, 50.0, 0.0, step=0.5)
    shots = st.slider("shots", 128, 100000, 1024, step=128)

    if preset == "两原子（阻塞演示）":
        positions = [(0.0, 0.0), (4.0, 0.0)]
        T = np.pi / (np.sqrt(2.0) * omega)
        st.caption(f"全局 π 脉冲时长 T = π/(√2·Ω) ≈ {T:.4f} µs（自动）")
    elif preset == "一维链 ×4":
        positions = [(i * 6.0, 0.0) for i in range(4)]
        T = st.number_input("演化时长 (µs)", 0.01, 10.0, 1.0, step=0.01)
    elif preset == "正方形 2×2":
        positions = [(0.0, 0.0), (5.0, 0.0), (0.0, 5.0), (5.0, 5.0)]
        T = st.number_input("演化时长 (µs)", 0.01, 10.0, 1.0, step=0.01)
    else:
        text = st.text_input("坐标（x,y 用分号分隔）", "0,0;4,0;0,4")
        positions = [tuple(map(float, p.split(","))) for p in text.split(";")]
        T = st.number_input("演化时长 (µs)", 0.01, 10.0, 0.35, step=0.01)

    reg = AtomRegister(positions)
    st.info(f"原子数: {reg.n}，阻塞半径 r_b ≈ {reg.blockade_radius(omega):.2f} µm")
    pos_df = pd.DataFrame(reg.positions, columns=["x", "y"])
    pos_df["size"] = 40
    st.scatter_chart(pos_df, x="x", y="y", size="size")

    if st.button("运行模拟", type="primary"):
        try:
            sim = RydbergSimulator(reg)
            sim.evolve(T, dt=min(T / 200.0, 0.01), Omega=omega, delta=delta)
            counts, probs = sim.measure(shots=shots)
        except Exception as e:
            st.error(f"模拟出错: {e}")
        else:
            st.subheader("测量计数直方图")
            bar_chart_of(counts)
            st.subheader("精确概率")
            bar_chart_of({bitstring(i, reg.n): float(p) for i, p in enumerate(probs)})
