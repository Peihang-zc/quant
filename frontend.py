"""中性原子量子平台 · 可调参数前端（Streamlit）。

运行：streamlit run frontend.py

左侧栏调节设备/几何/装载/噪声参数，主区调节脉冲参数并运行，
产出概率直方图、里德堡布居、硬件示意图。
"""
import numpy as np
import pandas as pd
import streamlit as st

from quantum_sim.platform import (
    PULSER_ANALOG, BLOQADE_RB70, AnalogSimulator,
    NO_NOISE, REALISTIC_NOISE, NoiseSpec,
)
from quantum_sim.visualization import hardware_schematic


st.set_page_config(page_title="中性原子量子平台", layout="wide")
st.title("⚛️ 中性原子量子平台仿真（工业级 · 对标 Pulser）")
st.caption("可调节物理参数，产出仿真结果")

with st.sidebar:
    st.header("① 设备与阵列")
    device_name = st.selectbox("设备规格", ["Pulser Analog (Rb-60S)", "Bloqade (Rb-70S)"])
    device_spec = PULSER_ANALOG if "60S" in device_name else BLOQADE_RB70

    geometry = st.selectbox("阵列几何", ["一维链", "正方形", "三角晶格"])
    if geometry == "一维链":
        n = st.slider("原子数", 2, 12, 6)
        positions = [(i * 6.0, 0.0) for i in range(n)]
    elif geometry == "正方形":
        r = st.slider("边长", 2, 4, 3)
        positions = [(c * 6.0, row * 6.0) for row in range(r) for c in range(r)]
    else:
        r = st.slider("边长", 2, 4, 3)
        positions = []
        for row in range(r):
            for c in range(r):
                positions.append((c * 6.0 + (row % 2) * 3.0, row * 6.0 * np.sqrt(3) / 2))

    st.header("② 噪声")
    noise_on = st.checkbox("启用噪声", value=False)
    noise_level = st.slider("噪声强度倍数", 0.1, 3.0, 1.0, 0.1) if noise_on else 1.0

    st.info(f"原子数 {len(positions)}，阻塞半径 {device_spec.blockade_radius_um():.1f} μm")

st.header("③ 脉冲参数")
c1, c2, c3, c4 = st.columns(4)
omega_mhz = c1.number_input("Ω (MHz)", 0.1, 5.0, 2.0, 0.1)
delta_mhz = c2.number_input("δ (MHz)", -5.0, 5.0, 0.0, 0.1)
T_us = c3.number_input("脉冲时长 (μs)", 0.05, 5.0, 0.35, 0.05)
phase = c4.number_input("相位 φ (rad)", 0.0, 6.28, 0.0, 0.1)

if st.button("运行仿真", type="primary"):
    omega = 2 * np.pi * omega_mhz
    delta = 2 * np.pi * delta_mhz

    noise = None
    if noise_on:
        n = REALISTIC_NOISE
        noise = NoiseSpec(
            temperature_uk=n.temperature_uk, laser_waist_um=n.laser_waist_um,
            amp_sigma=n.amp_sigma * noise_level, detuning_sigma=n.detuning_sigma * noise_level,
            dephasing_rate=n.dephasing_rate * noise_level,
            relaxation_rate=n.relaxation_rate * noise_level,
            depolarizing_rate=n.depolarizing_rate * noise_level,
            p_false_pos=n.p_false_pos * noise_level, p_false_neg=n.p_false_neg * noise_level,
            state_prep_error=n.state_prep_error * noise_level,
        )

    try:
        sim = AnalogSimulator(positions, device_spec)
        sim.pulse(T_us, omega, delta, phase)
        res = sim.run(shots=2000, noise=noise)
    except Exception as e:
        st.error(f"仿真出错: {e}")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("测量计数直方图")
            if res.counts:
                st.bar_chart(pd.DataFrame({"counts": res.counts}))
        with col_b:
            st.subheader("里德堡布居")
            pop = res.rydberg_population()
            st.bar_chart(pd.DataFrame({"rydberg_population": pop}, index=[f"q{i}" for i in range(len(pop))]))

        st.subheader("精确概率")
        st.bar_chart(pd.DataFrame({"probability": res.probability_dict()}))

        st.subheader("硬件原理图")
        fig, _ = hardware_schematic()
        st.pyplot(fig)
