"""中性原子量子平台 · 桌面 GUI（双击启动，无需浏览器）。

两个页签：
- 中性原子模拟：调节设备/几何/脉冲/噪声，看概率与里德堡布居
- Shor / RSA 分解：输入 N，做量子质因数分解
"""
import math
import tkinter as tk
from tkinter import ttk, messagebox
from collections import Counter

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from quantum_sim.platform import PULSER_ANALOG, BLOQADE_RB70, AnalogSimulator, REALISTIC_NOISE, NoiseSpec
from quantum_sim import shor

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("中性原子量子平台仿真器（对标 Pulser）")
        self.geometry("1150x720")
        self.minsize(900, 600)

        self.device_var = tk.StringVar(value="Pulser Analog (Rb-60S)")
        self.geometry_var = tk.StringVar(value="一维链")
        self.n_var = tk.IntVar(value=6)
        self.noise_var = tk.BooleanVar(value=False)
        self.omega_var = tk.StringVar(value="2.0")
        self.delta_var = tk.StringVar(value="0.0")
        self.T_var = tk.StringVar(value="0.25")
        self.phase_var = tk.StringVar(value="0.0")
        self.status_var = tk.StringVar(value="就绪：点「运行仿真」开始")

        self.N_var = tk.StringVar(value="15")
        self.shots_var = tk.StringVar(value="8")
        self.show_order_var = tk.BooleanVar(value=False)
        self.shor_status = tk.StringVar(value="输入一个合数 N（如 15、21、35、143），点「运行 Shor 分解」")

        self._build_ui()

    def _build_ui(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        tab1 = ttk.Frame(nb)
        nb.add(tab1, text=" 中性原子模拟 ")
        self._build_analog_tab(tab1)
        tab2 = ttk.Frame(nb)
        nb.add(tab2, text=" Shor / RSA 分解 ")
        self._build_shor_tab(tab2)

    # ================= 页签一：中性原子模拟 =================
    def _build_analog_tab(self, parent):
        left = ttk.Frame(parent, padding=(12, 12), width=300)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        ttk.Label(left, text="① 设备与阵列", font=("", 12, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Label(left, text="设备规格").pack(anchor="w")
        ttk.Combobox(left, textvariable=self.device_var, state="readonly",
                     values=["Pulser Analog (Rb-60S)", "Bloqade (Rb-70S)"]).pack(fill="x")
        ttk.Label(left, text="阵列几何").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(left, textvariable=self.geometry_var, state="readonly",
                     values=["一维链", "正方形", "三角晶格"]).pack(fill="x")
        ttk.Label(left, text="原子数").pack(anchor="w", pady=(8, 0))
        ttk.Scale(left, from_=2, to=12, variable=self.n_var, orient="horizontal",
                  command=lambda _: self.n_label.config(text=str(int(self.n_var.get())))).pack(fill="x")
        self.n_label = ttk.Label(left, text="6")
        self.n_label.pack(anchor="e")

        ttk.Separator(left).pack(fill="x", pady=10)
        ttk.Label(left, text="② 噪声", font=("", 12, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Checkbutton(left, text="启用真实噪声", variable=self.noise_var).pack(anchor="w")

        ttk.Separator(left).pack(fill="x", pady=10)
        ttk.Label(left, text="③ 脉冲参数", font=("", 12, "bold")).pack(anchor="w", pady=(0, 6))
        for label, var in [("Ω Rabi 频率 (MHz)", self.omega_var),
                           ("δ 失谐 (MHz)", self.delta_var),
                           ("脉冲时长 (μs)", self.T_var),
                           ("相位 φ (rad)", self.phase_var)]:
            ttk.Label(left, text=label).pack(anchor="w")
            ttk.Entry(left, textvariable=var).pack(fill="x", pady=(0, 4))

        ttk.Button(left, text="▶ 运行仿真", command=self.run).pack(fill="x", pady=(12, 0), ipady=4)
        ttk.Label(left, textvariable=self.status_var, wraplength=270,
                  foreground="#0b3d91").pack(anchor="w", pady=(12, 0))

        right = ttk.Frame(parent)
        right.pack(side="right", fill="both", expand=True)
        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        self._draw_placeholder()

    def _draw_placeholder(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.text(0.5, 0.5, "调节左侧参数，点击「运行仿真」\n即可查看结果", ha="center", va="center",
                fontsize=14, color="#888")
        ax.axis("off")
        self.canvas.draw()

    def _positions(self):
        n = int(self.n_var.get())
        g = self.geometry_var.get()
        if g == "一维链":
            return [(i * 6.0, 0.0) for i in range(n)]
        if g == "正方形":
            r = int(np.ceil(np.sqrt(n)))
            return [(c * 6.0, row * 6.0) for row in range(r) for c in range(r)][:n]
        r = int(np.ceil(np.sqrt(n)))
        pos = []
        for row in range(r):
            for c in range(r):
                pos.append((c * 6.0 + (row % 2) * 3.0, row * 6.0 * np.sqrt(3) / 2))
        return pos[:n]

    def run(self):
        try:
            device_spec = PULSER_ANALOG if "60S" in self.device_var.get() else BLOQADE_RB70
            positions = self._positions()
            omega = 2 * np.pi * float(self.omega_var.get())
            delta = 2 * np.pi * float(self.delta_var.get())
            T_us = float(self.T_var.get())
            phase = float(self.phase_var.get())
            noise = None
            if self.noise_var.get():
                n = REALISTIC_NOISE
                noise = NoiseSpec(
                    temperature_uk=n.temperature_uk, laser_waist_um=n.laser_waist_um,
                    amp_sigma=n.amp_sigma, detuning_sigma=n.detuning_sigma,
                    dephasing_rate=n.dephasing_rate, relaxation_rate=n.relaxation_rate,
                    depolarizing_rate=n.depolarizing_rate,
                    p_false_pos=n.p_false_pos, p_false_neg=n.p_false_neg,
                    state_prep_error=n.state_prep_error,
                )
            self.status_var.set("仿真中...")
            self.update_idletasks()
            sim = AnalogSimulator(positions, device_spec)
            sim.pulse(T_us, omega, delta, phase)
            res = sim.run(shots=2000, noise=noise)
            self._draw_results(res, device_spec)
            self.status_var.set(f"完成：{len(positions)} 个原子，噪声={'开' if noise else '关'}")
        except Exception as e:
            messagebox.showerror("运行出错", str(e))
            self.status_var.set("出错，请检查参数")

    def _draw_results(self, res, device_spec):
        self.fig.clear()
        probs = res.probability_dict()
        pop = res.rydberg_population()
        ax1 = self.fig.add_subplot(121)
        labels = sorted(probs.keys())
        vals = [probs[k] for k in labels]
        ax1.bar(range(len(vals)), vals, color="#2196f3")
        ax1.set_xticks(range(len(vals)))
        ax1.set_xticklabels(labels, rotation=90, fontsize=7)
        ax1.set_ylabel("概率")
        ax1.set_title("测量概率")
        ax1.set_ylim(0, 1)
        ax2 = self.fig.add_subplot(122)
        ax2.bar(range(len(pop)), pop, color="#00695c")
        ax2.set_xticks(range(len(pop)))
        ax2.set_xticklabels([f"q{i}" for i in range(len(pop))])
        ax2.set_ylabel("里德堡布居 ⟨n⟩")
        ax2.set_title(f"里德堡布居（阻塞半径 {device_spec.blockade_radius_um():.1f} μm）")
        ax2.set_ylim(0, 1)
        self.fig.tight_layout()
        self.canvas.draw()

    # ================= 页签二：Shor / RSA 分解 =================
    def _build_shor_tab(self, parent):
        top = ttk.Frame(parent, padding=(12, 12))
        top.pack(fill="x")
        ttk.Label(top, text="要分解的数 N:").pack(side="left")
        ttk.Entry(top, textvariable=self.N_var, width=10).pack(side="left", padx=6)
        ttk.Label(top, text="shots:").pack(side="left", padx=(12, 0))
        ttk.Entry(top, textvariable=self.shots_var, width=8).pack(side="left", padx=6)
        ttk.Checkbutton(top, text="显示量子求阶细节", variable=self.show_order_var).pack(side="left", padx=12)
        ttk.Button(top, text="▶ 运行 Shor 分解", command=self.run_shor).pack(side="left", padx=12)

        self.shor_result_label = ttk.Label(parent, textvariable=self.shor_status,
                                           font=("", 14, "bold"), foreground="#4a148c")
        self.shor_result_label.pack(anchor="w", padx=12, pady=8)

        self.shor_fig = Figure(figsize=(7, 4), dpi=100)
        self.shor_canvas = FigureCanvasTkAgg(self.shor_fig, master=parent)
        self.shor_canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=6)
        self._draw_shor_placeholder()

    def _draw_shor_placeholder(self):
        self.shor_fig.clear()
        ax = self.shor_fig.add_subplot(111)
        ax.text(0.5, 0.5, "Shor 算法：量子相位估计找周期 → 连分数 → gcd\n用于分解 RSA 型的合数", ha="center",
                va="center", fontsize=13, color="#888")
        ax.axis("off")
        self.shor_canvas.draw()

    def run_shor(self):
        try:
            N = int(self.N_var.get())
            shots = int(self.shots_var.get())
            if self.show_order_var.get():
                a = next((x for x in range(2, N) if math.gcd(x, N) == 1), 2)
                L = (N - 1).bit_length()
                m = 2 * L
                vals = shor.shor_order_finding(N, a, m=m, shots=shots)
                dist = Counter(vals)
                self._draw_shor_order(dist, N, a)
                r = shor.estimate_order(max(dist, key=dist.get), m, N, a)
                if r:
                    self.shor_status.set(f"量子求阶：a={a}，估计阶 r={r}，验证 a^r mod N = {pow(a, r, N)}")
                else:
                    self.shor_status.set(f"量子求阶：a={a}，测量值 {sorted(dist)}")
            else:
                f = shor.shor_factor(N, shots=shots)
                self.shor_fig.clear()
                ax = self.shor_fig.add_subplot(111)
                ax.axis("off")
                if f:
                    ax.text(0.5, 0.5, f"{N} = {f} × {N // f}", ha="center", va="center",
                            fontsize=28, weight="bold", color="#4a148c")
                    self.shor_status.set(f"分解成功：{N} = {f} × {N // f}")
                else:
                    ax.text(0.5, 0.5, f"{N} 无法分解（可能是质数）", ha="center", va="center",
                            fontsize=20, color="#b71c1c")
                    self.shor_status.set(f"{N} 无法分解")
                self.shor_canvas.draw()
        except Exception as e:
            messagebox.showerror("运行出错", str(e))

    def _draw_shor_order(self, dist, N, a):
        self.shor_fig.clear()
        ax = self.shor_fig.add_subplot(111)
        cs = sorted(dist.keys())
        ax.bar(range(len(cs)), [dist[c] for c in cs], color="#4a148c")
        ax.set_xticks(range(len(cs)))
        ax.set_xticklabels([str(c) for c in cs])
        ax.set_xlabel("计数寄存器测量值 c")
        ax.set_ylabel("次数")
        ax.set_title(f"Shor 量子求阶测量分布（N={N}, a={a}）")
        self.shor_fig.tight_layout()
        self.shor_canvas.draw()


if __name__ == "__main__":
    App().mainloop()

