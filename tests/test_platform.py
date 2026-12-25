"""工业级中性原子平台测试：硬件装配层 + 物理底座层 + QEC 层。"""
import unittest

import numpy as np

from quantum_sim.hardware import (
    AtomSpecies, MagnetoOpticalTrap, Rb87,
    OpticalTweezer, TweezerArray,
    StochasticLoading, Rearranger, AtomTransport, Zone,
)
from quantum_sim.platform import DeviceSpec, PULSER_ANALOG, AnalogSimulator
from quantum_sim.qec import SurfaceCode, logical_error_rate


class TestAtomSpecies(unittest.TestCase):
    def test_rb87_params(self):
        self.assertAlmostEqual(Rb87.c6_mhz_um6, 862690.0, places=1)
        # 多普勒温度 ~145 μK（真实量级）
        self.assertAlmostEqual(Rb87.doppler_temperature_uk, 145.5, delta=1.0)
        # 线宽 6.065 MHz
        self.assertAlmostEqual(Rb87.linewidth_mhz, 6.065, places=2)

    def test_mass(self):
        self.assertAlmostEqual(Rb87.mass_kg, 86.909 * 1.660539e-27, places=30)


class TestMOT(unittest.TestCase):
    def test_loading(self):
        mot = MagnetoOpticalTrap(loading_rate=1e8, background_lifetime_s=1.0)
        self.assertAlmostEqual(mot.steady_state_number(), 1e8, delta=1)
        n = mot.number_after(1.0)
        self.assertGreater(n, 0)
        self.assertLess(n, mot.steady_state_number())

    def test_cloud(self):
        cloud = MagnetoOpticalTrap().cloud(1.0)
        self.assertGreater(cloud.atom_number, 0)
        self.assertGreater(cloud.peak_density_per_um3, 0)


class TestTweezerArray(unittest.TestCase):
    def test_geometries(self):
        self.assertEqual(TweezerArray.line(5).n_sites, 5)
        self.assertEqual(TweezerArray.square(3, 4).n_sites, 12)
        self.assertEqual(TweezerArray.triangular(2, 3).n_sites, 6)

    def test_nearest_neighbor(self):
        arr = TweezerArray.line(5, spacing=5.0)
        self.assertAlmostEqual(arr.nearest_neighbor_distance(), 5.0)

    def test_trap_frequency(self):
        tw = OpticalTweezer((0, 0), Rb87, trap_depth_uk=1000, waist_um=1.0)
        # 陷阱频率 ~100 kHz 量级
        self.assertGreater(tw.trap_frequency_khz, 10)
        self.assertLess(tw.trap_frequency_khz, 500)


class TestLoadingRearrangement(unittest.TestCase):
    def test_loading_defect_rate(self):
        loader = StochasticLoading(single_atom_probability=0.5, seed=0)
        arr = TweezerArray.square(4, 4)
        loaded = loader.load(arr)
        self.assertAlmostEqual(loaded.defect_rate, 0.5, delta=0.2)
        self.assertLessEqual(loaded.n_atoms, arr.n_sites)

    def test_rearrangement_fills(self):
        loader = StochasticLoading(single_atom_probability=0.5, seed=1)
        arr = TweezerArray.line(10)
        loaded = loader.load(arr)
        rrr = Rearranger(move_success_prob=1.0, seed=1)
        # 目标区 = 前 5 个位点，其余为储备
        r = rrr.rearrange(loaded, target_sites=list(range(5)))
        self.assertGreaterEqual(r.n_atoms, 0)
        # 无搬运失败时，目标区应尽量填满
        self.assertLessEqual(r.defect_rate(list(range(5))), 0.5)


class TestTransport(unittest.TestCase):
    def test_shuttle(self):
        arr = TweezerArray.line(6)
        z0 = Zone("store", arr.positions[:3], np.ones(3))
        z1 = Zone("entangle", arr.positions[3:], np.zeros(3))
        t = AtomTransport(move_success_prob=1.0, seed=0)
        t.shuttle([z0, z1], 0, 1)
        self.assertEqual(int(z1.occupation.sum()), 3)
        self.assertEqual(int(z0.occupation.sum()), 0)


class TestPlatform(unittest.TestCase):
    def test_blockade_radius(self):
        rb = PULSER_ANALOG.blockade_radius_um()
        self.assertGreater(rb, 5.0)   # 阻塞半径 > 最小间距

    def test_rydberg_blockade_bell(self):
        # 2 原子、间距 5μm、全局 π 脉冲 → |gr>+|rg>，|rr> 被抑制
        sim = AnalogSimulator([(0.0, 0.0), (5.0, 0.0)], PULSER_ANALOG)
        omega = 2 * np.pi * 2.0
        T = np.pi / (np.sqrt(2.0) * omega)
        sim.pulse(T, omega, 0.0)
        res = sim.run(shots=2000)
        p = res.probability_dict()
        self.assertGreater(p["01"] + p["10"], 0.9)   # Bell 态主导
        self.assertLess(p["11"], 0.05)               # |rr> 被阻塞


class TestQEC(unittest.TestCase):
    def test_surface_code_qubits(self):
        self.assertEqual(SurfaceCode(3).n_data_qubits, 9)
        self.assertEqual(SurfaceCode(3).n_physical_qubits, 17)

    def test_logical_error_below_physical(self):
        # 纠错后逻辑错误率应显著低于物理错误率
        ler, _, _ = logical_error_rate(SurfaceCode(3), rounds=3, noise_p=0.001, shots=5000)
        self.assertLess(ler, 0.001)

    def test_threshold_behavior(self):
        # 低噪声下，码距越大逻辑错误率越低
        ler3, _, _ = logical_error_rate(SurfaceCode(3), rounds=3, noise_p=0.002, shots=5000)
        ler7, _, _ = logical_error_rate(SurfaceCode(7), rounds=7, noise_p=0.002, shots=3000)
        self.assertLess(ler7, ler3)


if __name__ == "__main__":
    unittest.main()
