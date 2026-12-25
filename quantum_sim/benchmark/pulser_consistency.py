"""对标验证 · 与 Pulser 直接用法的一致性校验。

我们的 AnalogSimulator 封装了 Pulser。本模块验证：封装没有引入任何偏差——
同样的寄存器 + 脉冲，直接调用 Pulser 与调用我们的封装，末态必须逐位一致。
"""
import numpy as np


def verify_wrapper_matches_pulser(positions, pulses, device_spec):
    """用两种方式（直接 Pulser / 我们的封装）跑同一序列，返回最大态矢量偏差。

    positions: 原子坐标列表；pulses: [(duration_us, omega_rad_us, delta_rad_us, phase)]；
    device_spec: DeviceSpec。
    返回 float（最大绝对偏差），0 表示完全一致。
    """
    from pulser import Register, Sequence, Pulse
    from pulser.backends import QutipBackendV2

    from ..platform import AnalogSimulator, get_pulser_device

    device = get_pulser_device(device_spec)

    # 直接 Pulser
    reg = Register.from_coordinates(positions, prefix="q")
    seq = Sequence(reg, device)
    seq.declare_channel("rydberg", "rydberg_global")
    for (dur, om, de, ph) in pulses:
        seq.add(Pulse.ConstantPulse(int(round(dur * 1e3)), om, de, ph), "rydberg")
    seq.measure()
    direct = np.asarray(QutipBackendV2(seq).run().final_state.to_qobj().full()).reshape(-1)

    # 我们的封装
    sim = AnalogSimulator(positions, device_spec)
    for (dur, om, de, ph) in pulses:
        sim.pulse(dur, om, de, ph)
    wrapped = sim.run(shots=0).state_vector

    return float(np.max(np.abs(direct - wrapped)))
