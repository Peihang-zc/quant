"""物理底座层 · 噪声模型规格（对标 Pulser NoiseModel 的真实噪声源）。"""
from dataclasses import dataclass


@dataclass
class NoiseSpec:
    """中性原子平台的噪声规格。

    覆盖工业级仿真的主要噪声源（与 Pulser NoiseModel 一一对应）：
    - 多普勒展宽（有限温度 + 激光腰斑）
    - 激光振幅/失谐噪声
    - 退相干、里德堡弛豫
    - 退极化
    - SPAM（态制备与测量误差）
    """

    # 多普勒（有限温度）
    temperature_uk: float = 50.0       # 原子温度 (μK)
    laser_waist_um: float = 100.0      # 激光腰斑 (μm)
    # 激光噪声
    amp_sigma: float = 0.0             # 激光振幅相对噪声（例如 0.02 = 2%）
    detuning_sigma: float = 0.0        # 失谐噪声 (rad/μs)
    # 退相干 / 弛豫
    dephasing_rate: float = 0.0        # 退相干率 (rad/μs)
    relaxation_rate: float = 0.0       # 里德堡弛豫率 (rad/μs)，= 1/寿命
    # 退极化
    depolarizing_rate: float = 0.0     # 退极化率
    # SPAM
    p_false_pos: float = 0.0           # 测量假阳概率
    p_false_neg: float = 0.0           # 测量假阴概率
    state_prep_error: float = 0.0      # 态制备误差

    def to_pulser(self):
        """转成 Pulser NoiseModel。"""
        from pulser.noise_model import NoiseModel
        return NoiseModel(
            temperature=self.temperature_uk,
            laser_waist=self.laser_waist_um,
            amp_sigma=self.amp_sigma,
            detuning_sigma=self.detuning_sigma,
            dephasing_rate=self.dephasing_rate,
            relaxation_rate=self.relaxation_rate,
            depolarizing_rate=self.depolarizing_rate,
            p_false_pos=self.p_false_pos,
            p_false_neg=self.p_false_neg,
            state_prep_error=self.state_prep_error,
        )


# 预置：接近真实实验的噪声水平（供「真实仿真」演示）
REALISTIC_NOISE = NoiseSpec(
    temperature_uk=50.0,
    laser_waist_um=100.0,
    amp_sigma=0.02,           # 2% 激光强度噪声
    detuning_sigma=0.001,     # 失谐噪声
    dephasing_rate=0.005,     # 退相干
    relaxation_rate=0.004,    # 里德堡寿命 ~250 μs
    depolarizing_rate=0.001,
    p_false_pos=0.01,         # 1% SPAM
    p_false_neg=0.01,
    state_prep_error=0.01,
)


# 无噪声
NO_NOISE = NoiseSpec()
