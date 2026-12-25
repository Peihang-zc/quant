"""可视化：ASCII 电路图、Bloch 球、概率/相位柱状图。"""
import string

import numpy as np

from .statevector import bitstring


def _gate_label(name, params):
    if name in ("H", "X", "Y", "Z"):
        return name
    if name == "RX": return f"RX({params['theta']:.2f})"
    if name == "RY": return f"RY({params['theta']:.2f})"
    if name == "RZ": return f"RZ({params['theta']:.2f})"
    if name == "P": return f"P({params['phi']:.2f})"
    if name == "U3": return f"U3({params['theta']:.2f},{params['phi']:.2f},{params['lam']:.2f})"
    if name == "RXX": return f"RXX({params['theta']:.2f})"
    if name == "RYY": return f"RYY({params['theta']:.2f})"
    if name == "RZZ": return f"RZZ({params['theta']:.2f})"
    if name == "CNOT": return "X"
    if name == "CZ": return "Z"
    if name == "SWAP": return "x"
    if name == "CCX": return "CCX"
    if name == "CSWAP": return "CSWAP"
    return name


def ascii_circuit(circuit):
    """返回电路的 ASCII 时序图（qubit 0 在最上）。"""
    n = circuit.n_qubits
    lines = ["" for _ in range(n)]
    for name, qubits, params in circuit.instructions:
        if len(qubits) == 1:
            q = qubits[0]
            label = _gate_label(name, params)
            for i in range(n):
                lines[i] += f"[{label}]" if i == q else "────"
        elif len(qubits) == 2:
            ctrl, tgt = qubits[0], qubits[1]
            lo, hi = min(ctrl, tgt), max(ctrl, tgt)
            for i in range(n):
                if i == ctrl:
                    lines[i] += "●───"
                elif i == tgt:
                    lines[i] += "┌─" + _gate_label(name, params) + "─"
                elif lo < i < hi:
                    lines[i] += "│───"
                else:
                    lines[i] += "────"
        else:
            label = _gate_label(name, params)
            for i in range(n):
                lines[i] += f"[{label}]" if i in qubits else "────"
    return "\n".join(f"q{i}: {lines[i]}" for i in range(n))


def single_qubit_reduced_density(state, n_qubits, qubit):
    """纯态 |ψ⟩ 对单 qubit 的约化密度矩阵（2x2）。"""
    T = np.asarray(state, dtype=complex).reshape((2,) * n_qubits)
    letters = list(string.ascii_letters)
    ket_labels = []
    bra_labels = []
    next_letter = 0
    for q in range(n_qubits):
        if q == qubit:
            ket_labels.append(letters[next_letter]); next_letter += 1
            bra_labels.append(letters[next_letter]); next_letter += 1
        else:
            ket_labels.append(letters[next_letter])
            bra_labels.append(letters[next_letter])
            next_letter += 1
    out_labels = [ket_labels[qubit], bra_labels[qubit]]
    sub = "".join(ket_labels) + "," + "".join(bra_labels) + "->" + "".join(out_labels)
    return np.einsum(sub, T, T.conj())


def bloch_vector(state, n_qubits, qubit):
    """单 qubit 的 Bloch 矢量 (x, y, z)。"""
    rho = single_qubit_reduced_density(state, n_qubits, qubit)
    x = 2.0 * np.real(rho[0, 1])
    y = 2.0 * np.imag(rho[1, 0])
    z = np.real(rho[0, 0] - rho[1, 1])
    return np.array([x, y, z])


def plot_bloch(state, n_qubits, qubit, ax=None):
    """用 matplotlib 画 Bloch 球（3D）。返回 (fig, ax)。"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    v = bloch_vector(state, n_qubits, qubit)
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
    # 球面
    u = np.linspace(0, 2 * np.pi, 50)
    w = np.linspace(0, np.pi, 25)
    ax.plot_surface(np.outer(np.cos(u), np.sin(w)),
                    np.outer(np.sin(u), np.sin(w)),
                    np.outer(np.ones_like(u), np.cos(w)),
                    color="lightblue", alpha=0.2)
    ax.quiver(0, 0, 0, v[0], v[1], v[2], color="r", linewidth=2)
    ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(f"Bloch 球 (qubit {qubit})")
    return fig, ax


def plot_probabilities(probs, ax=None, title="概率分布"):
    """用 matplotlib 画概率柱状图。probs 为 dict 或 array。"""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    if hasattr(probs, "items"):
        labels = list(probs.keys())
        values = [float(v) for v in probs.values()]
    else:
        n = int(round(np.log2(len(probs))))
        labels = [bitstring(i, n) for i in range(len(probs))]
        values = [float(p) for p in probs]
    ax.bar(labels, values)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    fig.autofmt_xdate()
    return fig, ax


def hardware_schematic(save_path="hardware_schematic.png"):
    """绘制中性原子量子计算机的硬件原理图，保存为 PNG 并返回 (fig, ax)。

    展示完整硬件流水线：
    原子源(MOT) → 光镊装载 → 原子阵列寄存器 → 里德堡激光 → 荧光测量。
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(14, 5), dpi=120)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("中性原子量子计算机 · 硬件原理图（仿真模型）", fontsize=16, weight="bold", pad=12)

    def box(x, y, w, h, text, fc, fs=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                     fc=fc, ec="#444", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                     mutation_scale=15, lw=2, color="#333"))

    box(0.3, 2.0, 2.2, 1.6, "① 原子源\n磁光阱 MOT\n(87Rb 原子云)", "#e3f2fd", 11)
    box(3.2, 2.0, 2.2, 1.6, "② 光镊装载\nAOD / SLM\n(随机装载)", "#fff3e0", 11)
    box(6.1, 2.0, 2.4, 1.6, "③ 原子阵列\n寄存器\n(可重排)", "#e8f5e9", 11)
    box(9.2, 2.0, 2.2, 1.6, "④ 里德堡激光\n全局脉冲\n(Ω, δ, φ)", "#fce4ec", 11)
    box(12.0, 2.0, 1.8, 1.6, "⑤ 荧光\n测量", "#ede7f6", 11)

    arrow(2.5, 2.8, 3.2, 2.8)
    arrow(5.4, 2.8, 6.1, 2.8)
    arrow(8.5, 2.8, 9.2, 2.8)
    arrow(11.4, 2.8, 12.0, 2.8)

    for i in range(4):
        for j in range(4):
            x = 6.4 + j * 0.45
            y = 0.6 + i * 0.45
            ax.add_patch(Circle((x, y), 0.13, fc="#00695c", ec="none"))
    ax.text(7.2, 0.3, "里德堡相互作用 V=C6/r^6", fontsize=9, color="#00695c")

    ax.text(0.5, 4.6, "关键物理参数（对标工业标准）", fontsize=11, weight="bold", color="#0b3d91")
    ax.text(0.5, 4.15, "87Rb |70S1/2>：C6 = 862690 MHz·um^6", fontsize=10, color="#333")
    ax.text(0.5, 3.8, "阻塞半径 r_b = (C6/Ω)^(1/6)，Ω_max = 2π×2 MHz", fontsize=10, color="#333")
    ax.text(0.5, 3.45, "最小间距 5 μm · 最多 80 原子 · 含噪声 Lindblad", fontsize=10, color="#333")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax
