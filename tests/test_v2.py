import tempfile
import unittest
from pathlib import Path
import numpy as np

from ntn.agent import load_any_agent
from ntn.config import Config
from ntn.environment import Environment, make_scenario
from ntn.experiment import rollout, train
from ntn.marl import MADDPGAgent, MAPPOAgent, QMIXAgent, build_mappo_critic_inputs
from ntn.physics import (
    FSOModel,
    compute_building_occlusion,
    relay_fso_capacity,
    rf_spectral_efficiency,
    zeng_rotary_power_w,
)
from ntn.server import ArenaSession, InteractiveSession


def _v2_test_cfg(**overrides):
    data = dict(
        area_m=1500.0, uavs=3, users=60, steps=10, dt_s=1.0,
        uav_altitude_m=250.0, hap_altitude_m=20000.0, move_m=20.0, move_z_m=5.0,
        cloud_min=50.0, cloud_max=300.0, reward_global_weight=0.4,
        overlap_penalty=0.0, smooth_overlap=False, energy_penalty=0.08,
        use_sinr=True, enable_3d=True, enable_relay=True, realistic_channel=True,
        beamwidth_deg=70.0, noise_figure_db=9.0, channel_v2=True,
        carrier_freq_hz=3.5e9, rf_bandwidth_hz=100e6, hap_bandwidth_hz=100e6,
        hap_gain_dbi=10.0, ue_max_bw_hz=2.5e6, sos_bw_weight=2.0,
        user_qos_bps=5.0e6, collision_dist_m=50.0, fso_hap_power_dbm=30.0,
        fso_bandwidth_hz=1.0e9, cloud_thickness_km=0.25, cloud_droplet_cm3=100.0,
        battery_max_kj=28.0, battery_min_kj=2.0, zeng_energy=True,
        relay_pointing_error=True, prolonged_outage_steps=4,
        hidden=(12, 8), batch_size=4, warmup_steps=4, replay_size=40,
        train_every=1, target_every=2, epsilon_decay_steps=16,
    )
    data.update(overrides)
    return Config(**data).validate()


class V2PhysicsAndEnvTests(unittest.TestCase):
    def test_no_double_blockage_in_urban_vs_open(self):
        # User (260, 720) bị Tháp A che ở z=150m nhưng thoáng ở z=390m
        blds = [{'x': 460.0, 'y': 720.0, 'w': 120.0, 'd': 100.0, 'h': 110.0}]
        users = np.array([[260.0, 720.0]])
        node_low = np.array([[540.0, 720.0, 150.0]])
        node_high = np.array([[540.0, 720.0, 390.0]])
        occ_low = compute_building_occlusion(users, node_low, blds)
        occ_high = compute_building_occlusion(users, node_high, blds)
        se_blocked = rf_spectral_efficiency(users, node_low, blocked_mask=occ_low)[0, 0]
        se_clear_geom = rf_spectral_efficiency(users, node_high, blocked_mask=occ_high)[0, 0]
        se_clear_stat = rf_spectral_efficiency(users, node_high, blocked_mask=None)[0, 0]
        self.assertGreater(se_clear_geom, se_blocked)
        # Khi blocked_mask toàn False (không bị tòa nhà che), hình học thuần túy P_LoS=1 lớn hơn hoặc bằng Al-Hourani P_LoS<1
        self.assertGreaterEqual(se_clear_geom, se_clear_stat)

    def test_sinr_natural_separation_and_collision_only_penalty(self):
        c = _v2_test_cfg(users=60, steps=5)
        env = Environment(c)
        sc = make_scenario(c, 30000, preset='disaster')
        env.reset(sc)
        # Đặt 2 UAV ở (700,700) và (780,700): d_ij = 80m >= 50m (không va chạm nhưng trùng búp phủ ~175m)
        m_close = env.measure(np.array([[700.0, 700.0], [780.0, 700.0], [1300.0, 1300.0]]), 0)
        # Đặt 2 UAV tách 350m (> búp phủ 175m)
        m_sep = env.measure(np.array([[500.0, 700.0], [1000.0, 700.0], [1300.0, 1300.0]]), 0)
        # Đặt 2 UAV cách nhau 30m < collision_dist_m (50m)
        m_coll = env.measure(np.array([[700.0, 700.0], [730.0, 700.0], [1300.0, 1300.0]]), 0)
        self.assertEqual(m_close['collision_pairs'], 0)
        self.assertEqual(m_close['overlap_cost'][0], 0.0)
        self.assertEqual(m_coll['collision_pairs'], 1)
        self.assertGreater(m_coll['overlap_cost'][0], 0.0)
        # Không có phạt chồng lấn ở 80m, nhưng SINR khiến tách vùng hiệu quả hơn hoặc ít nhiễu hơn
        self.assertLessEqual(m_close['network_gbps'], m_sep['network_gbps'] + 0.5)

    def test_fso_v2_stratus_norm_and_relay_pointing_error(self):
        c = _v2_test_cfg()
        fso = FSOModel(c)
        pts = np.array([[750.0, 750.0], [400.0, 750.0], [1100.0, 1100.0]])
        clwc = np.array([50.0, 150.0, 300.0])
        caps = fso.capacity(pts, clwc, uav_z=np.array([200.0, 250.0, 350.0]))
        norms = fso.pdf_norm(pts, clwc, uav_z=np.array([200.0, 250.0, 350.0]))
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-3)
        self.assertTrue((caps > 0.0).all() and caps[0] > caps[1] > caps[2])

        for d in (150.0, 450.0, 850.0):
            c_ideal = relay_fso_capacity(d, c.relay_capacity_bps, pointing_error=False)
            c_pe = relay_fso_capacity(d, c.relay_capacity_bps, pointing_error=True)
            self.assertLessEqual(c_pe, c_ideal)
            self.assertGreater(c_pe, 0.0)

    def test_zeng_power_curve_and_battery_depletion(self):
        p_hover = float(zeng_rotary_power_w(0.0, 0.0))
        p_cruise = float(zeng_rotary_power_w(10.0, 0.0))
        p_climb = float(zeng_rotary_power_w(20.0, 5.0))
        self.assertLess(p_cruise, p_hover)
        self.assertLess(p_hover, p_climb)

        c = _v2_test_cfg(steps=8, battery_max_kj=2.6, battery_min_kj=2.0)
        env = Environment(c)
        env.reset(make_scenario(c, 30001))
        for _ in range(6):
            _, _, _, info = env.step(np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        # UAV 0 bay nhanh và leo cao nên cạn pin <= 2.0 kJ trước và dừng hoạt động
        self.assertTrue(bool(env.battery_depleted[0]))
        self.assertEqual(float(info['ruav'][0]), 0.0)

    def test_sos_ofdma_and_user_outage_metrics(self):
        c = _v2_test_cfg(users=80, steps=12, prolonged_outage_steps=3)
        sc = make_scenario(c, 30002, preset='disaster')
        summ, _, frames = rollout(c, sc, policy='greedy_3d')
        self.assertIn('user_qos_pct', summ)
        self.assertIn('user_outage_streak_p95', summ)
        self.assertIn('sos_qos_pct', summ)
        self.assertIn('inference_ms', summ)
        self.assertGreaterEqual(summ['user_outage_streak_p95'], summ['user_outage_streak_mean'])
        self.assertLessEqual(summ['user_outage_streak_p95'], float(c.steps))
        self.assertTrue((np.array(frames[-1]['uav_z']) >= c.uav_alt_min_m).all())

        # Offline Weighted K-Means sanity check
        summ_km, _, _ = rollout(c, sc, policy='offline_kmeans')
        self.assertGreater(summ_km['network_gbps'], 0.0)
        self.assertGreater(summ_km['user_qos_pct'], 0.0)


class V2MARLAlgorithmTests(unittest.TestCase):
    def test_qmix_gradients_finite_difference_and_roundtrip(self):
        c = _v2_test_cfg(steps=5, users=30, batch_size=2, warmup_steps=2, replay_size=20)
        env = Environment(c)
        sc = make_scenario(c, 1234, preset='disaster')
        env.reset(sc)
        agent = QMIXAgent(c, env.central_obs_dim, env.global_state_dim, action_dim=7, embed_dim=8, obs_mode='central')
        rng = np.random.default_rng(7)
        b, k = 2, c.uavs
        states = rng.normal(0.0, 0.4, (b, env.global_state_dim)).astype(np.float32)
        next_states = rng.normal(0.0, 0.4, (b, env.global_state_dim)).astype(np.float32)
        obs = rng.normal(0.0, 0.4, (b, k, env.central_obs_dim)).astype(np.float32)
        next_obs = rng.normal(0.0, 0.4, (b, k, env.central_obs_dim)).astype(np.float32)
        actions = rng.integers(0, 7, (b, k))
        rewards = np.array([0.8, 1.1], dtype=np.float32)
        dones = np.array([False, True], dtype=bool)
        alive = np.ones((b, k), dtype=bool)
        next_alive = np.ones((b, k), dtype=bool)
        loss0, q_grads, mix_grads = agent.loss_and_grads(states, obs, actions, rewards, next_states, next_obs, dones, alive, next_alive)
        self.assertTrue(np.isfinite(loss0))
        eps = 1e-3
        # Spot-check gradient trên agent Q và tất cả subnetwork của mixer
        for p, g in [(agent.agent_q.parameters()[0], q_grads[0]),
                     (agent.agent_q.parameters()[-1], q_grads[-1]),
                     (agent.mixer.hw1.parameters()[0], mix_grads[0][0]),
                     (agent.mixer.hb2.parameters()[-1], mix_grads[3][-1])]:
            ij = (0, 0) if p.ndim == 2 else (0,)
            old = float(p[ij])
            p[ij] = old + eps
            plus = agent.loss_and_grads(states, obs, actions, rewards, next_states, next_obs, dones, alive, next_alive)[0]
            p[ij] = old - eps
            minus = agent.loss_and_grads(states, obs, actions, rewards, next_states, next_obs, dones, alive, next_alive)[0]
            p[ij] = old
            self.assertAlmostEqual(float(g[ij]), (plus - minus) / (2 * eps), delta=0.01)

        with tempfile.TemporaryDirectory() as tmp:
            out = train(c, 'qmix', 3, Path(tmp) / 'qmix', 'numpy', 'cpu', validate_every=3)
            loaded, meta = load_any_agent(out / 'latest')
            self.assertEqual(meta['algorithm'], 'qmix')
            self.assertEqual(meta['obs_mode'], 'central')
            summ, _, frames = rollout(c, make_scenario(c, 20001), 'qmix', loaded)
            self.assertEqual(len(frames), 5)
            self.assertTrue(np.isfinite(summ['network_gbps']))

    def test_maddpg_gradients_finite_difference_and_roundtrip(self):
        c = _v2_test_cfg(steps=5, users=30, batch_size=2, warmup_steps=2, replay_size=20)
        env = Environment(c)
        sc = make_scenario(c, 1234)
        env.reset(sc)
        agent = MADDPGAgent(c, env.central_obs_dim, env.global_state_dim)
        rng = np.random.default_rng(11)
        b, k = 2, c.uavs
        states = rng.normal(0.0, 0.4, (b, env.global_state_dim)).astype(np.float32)
        next_states = rng.normal(0.0, 0.4, (b, env.global_state_dim)).astype(np.float32)
        obs = rng.normal(0.0, 0.4, (b, k, env.central_obs_dim)).astype(np.float32)
        next_obs = rng.normal(0.0, 0.4, (b, k, env.central_obs_dim)).astype(np.float32)
        actions = rng.uniform(-0.8, 0.8, (b, k, 3)).astype(np.float32)
        rewards = np.array([0.7, 1.2], dtype=np.float32)
        dones = np.array([False, True], dtype=bool)
        alive = np.ones((b, k), dtype=bool)
        next_alive = np.ones((b, k), dtype=bool)
        eps = 1e-3
        _, c1_grads, _, c2_grads = agent.critic_loss_and_grads(states, actions, rewards, next_states, next_obs, dones, alive, next_alive, smooth_noise=False)
        for idx_ret, p, g in [(0, agent.critic.parameters()[0], c1_grads[0]),
                              (0, agent.critic.parameters()[-1], c1_grads[-1]),
                              (2, agent.critic2.parameters()[0], c2_grads[0]),
                              (2, agent.critic2.parameters()[-1], c2_grads[-1])]:
            ij = (0, 0) if p.ndim == 2 else (0,)
            old = float(p[ij])
            p[ij] = old + eps
            plus = agent.critic_loss_and_grads(states, actions, rewards, next_states, next_obs, dones, alive, next_alive, smooth_noise=False)[idx_ret]
            p[ij] = old - eps
            minus = agent.critic_loss_and_grads(states, actions, rewards, next_states, next_obs, dones, alive, next_alive, smooth_noise=False)[idx_ret]
            p[ij] = old
            self.assertAlmostEqual(float(g[ij]), (plus - minus) / (2 * eps), delta=0.005)

        _, a_grads = agent.actor_loss_and_grads(states, obs, alive)
        for p, g in [(agent.actor.parameters()[0], a_grads[0]), (agent.actor.parameters()[2], a_grads[2]), (agent.actor.parameters()[-1], a_grads[-1])]:
            ij = (0, 0) if p.ndim == 2 else (0,)
            old = float(p[ij])
            p[ij] = old + eps
            plus = agent.actor_loss_and_grads(states, obs, alive)[0]
            p[ij] = old - eps
            minus = agent.actor_loss_and_grads(states, obs, alive)[0]
            p[ij] = old
            self.assertAlmostEqual(float(g[ij]), (plus - minus) / (2 * eps), delta=0.005)

        with tempfile.TemporaryDirectory() as tmp:
            out = train(c, 'maddpg', 3, Path(tmp) / 'maddpg', 'numpy', 'cpu', validate_every=3)
            loaded, meta = load_any_agent(out / 'latest')
            self.assertEqual(meta['algorithm'], 'maddpg')
            summ, _, frames = rollout(c, make_scenario(c, 20002), 'maddpg', loaded)
            self.assertEqual(len(frames), 5)
            self.assertTrue(np.isfinite(summ['network_gbps']))

    def test_mappo_and_flex_mappo_permutation_and_roundtrip(self):
        c = _v2_test_cfg(steps=5, users=30)
        env = Environment(c)
        sc = make_scenario(c, 555, preset='disaster')
        env.reset(sc)

        # Kiểm tra bất biến hoán vị cho cả actor obs lẫn centralized pooled critic input của Flex-MAPPO
        a_obs = env.central_observation_flex()
        c_in = build_mappo_critic_inputs(a_obs, alive_mask=env.alive_mask, obs_mode='flex_mappo')
        self.assertEqual(c_in.shape, (3, 3 * env.flex_obs_dim))

        perm = [2, 0, 1]
        env_p = Environment(c)
        sc_p = make_scenario(c, 555, preset='disaster')
        sc_p.initial_uavs = sc.initial_uavs[perm].copy()
        env_p.reset(sc_p)
        c_in_p = build_mappo_critic_inputs(env_p.central_observation_flex(), alive_mask=env_p.alive_mask, obs_mode='flex_mappo')
        np.testing.assert_allclose(c_in_p, c_in[perm], atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            out_m = train(c, 'mappo', 3, Path(tmp) / 'mappo', 'numpy', 'cpu', validate_every=3)
            loaded_m, meta_m = load_any_agent(out_m / 'latest')
            self.assertEqual(meta_m['algorithm'], 'mappo')
            summ_m, _, _ = rollout(c, make_scenario(c, 20003), 'mappo', loaded_m)
            self.assertTrue(np.isfinite(summ_m['network_gbps']))

            out_f = train(c, 'flex_mappo', 4, Path(tmp) / 'flex_mappo', 'numpy', 'cpu', validate_every=2)
            loaded_f, meta_f = load_any_agent(out_f / 'best')
            self.assertEqual(meta_f['obs_mode'], 'flex_mappo')
            for nu in (2, 4, 5):
                cn = _v2_test_cfg(uavs=nu, steps=5, users=30)
                summ_f, _, frames_f = rollout(cn, make_scenario(cn, 20004 + nu, preset='islands'), 'flex_mappo', loaded_f)
                self.assertEqual(len(frames_f[-1]['uavs']), nu)
                self.assertTrue(np.isfinite(summ_f['network_gbps']))

    def test_v2_server_sessions_and_saved_models(self):
        root = Path(__file__).resolve().parent.parent
        v2_cfg_path = root / 'configs' / 'v2.json'
        c = Config.load(v2_cfg_path) if v2_cfg_path.exists() else _v2_test_cfg(users=200, steps=120)
        models_dir = root / 'models_v2'
        loaded_models = {}
        for name in ('mappo_3d', 'd3qn_3d', 'qmix_3d', 'maddpg_3d', 'flex_mappo'):
            p = models_dir / name / 'best'
            if (p / 'metadata.json').is_file():
                loaded_models[name] = load_any_agent(p)

        # Kiểm tra phiên Interactive với Offline K-Means+3D, Greedy 3D và toàn bộ model đã train
        sess = InteractiveSession(c, 30000, 12, 'offline_kmeans', loaded_models, preset='disaster', enable_relay=True)
        st1 = sess.step(2)
        self.assertEqual(st1['step'], 2)
        self.assertIn('battery_kj', st1['frames'][-1])
        self.assertIn('user_qos_ok', st1['frames'][-1])
        self.assertIn('user_qos_pct', st1['rows'][-1])

        old_hap_se = sess.env.hap_se.copy()
        sess.apply_event('move_hotspot', x=500.0, y=500.0, fraction=0.45)
        self.assertFalse(np.allclose(sess.env.hap_se[2:], old_hap_se[2:]))

        sess.switch_policy('greedy_3d')
        st2 = sess.step(2)
        self.assertEqual(st2['step'], 4)

        for name in list(loaded_models.keys()):
            sess.switch_policy(name)
            res_n = sess.step(1)
            self.assertGreater(res_n['rows'][-1]['network_gbps'], 0.0)

        # Kiểm tra thả thêm UAV tự chuyển sang flex_mappo
        if 'mappo_3d' in loaded_models and 'flex_mappo' in loaded_models:
            sess_sp = InteractiveSession(c, 30001, 12, 'mappo_3d', loaded_models, preset='disaster', enable_relay=True)
            sess_sp.step(2)
            ev_sp = sess_sp.apply_event('spawn_uav', x=650.0, y=750.0)
            self.assertEqual(ev_sp['uavs'], 4)
            self.assertEqual(ev_sp['policy'], 'flex_mappo')
            st_sp = sess_sp.step(2)
            self.assertEqual(len(st_sp['frames'][-1]['uavs']), 4)

        # Kiểm tra Đấu trường v2.0 (MAPPO 3D vs D3QN 3D hoặc fallback baseline)
        left_pol = 'mappo_3d' if 'mappo_3d' in loaded_models else 'greedy_3d'
        right_pol = 'd3qn_3d' if 'd3qn_3d' in loaded_models else 'fixed'
        arena = ArenaSession(c, 30000, 10, left_pol, right_pol, loaded_models, profile='v2', preset='urban', enable_relay=True)
        pl = arena.start_payload(loaded_models)
        self.assertEqual(pl['profile'], 'v2')
        st_a = arena.step(3)
        self.assertEqual(st_a['step'], 3)
        ev_fa = arena.apply_event('toggle_uav', uav_idx=0)
        self.assertFalse(ev_fa['left']['frame']['alive_mask'][0])
        self.assertFalse(ev_fa['right']['frame']['alive_mask'][0])

    def test_v2_markers_add_move_and_clear(self):
        root = Path(__file__).resolve().parent.parent
        v2_cfg_path = root / 'configs' / 'v2.json'
        c = Config.load(v2_cfg_path) if v2_cfg_path.exists() else _v2_test_cfg(users=200, steps=120)
        mappo_dir = root / 'models_v2' / 'mappo_3d' / 'best'
        loaded = {'mappo_3d': load_any_agent(mappo_dir)} if (mappo_dir / 'metadata.json').is_file() else {}
        pol = 'mappo_3d' if loaded else 'greedy_3d'
        sess = InteractiveSession(c, 30005, 16, pol, loaded, preset='standard', enable_relay=True)

        # Cắm 3 cột mốc trên mặt đất và kiểm tra cụm user bám theo mốc
        ev1 = sess.apply_event('add_marker', x=320.0, y=360.0)
        ev2 = sess.apply_event('add_marker', x=1160.0, y=420.0)
        ev3 = sess.apply_event('add_marker', x=740.0, y=1180.0)
        self.assertEqual(len(ev3['frame']['markers']), 3)
        self.assertFalse(ev3['frame']['markers_moving'])
        self.assertGreater(len(sess._marker_groups[0][0]), 10)

        m0_before = (ev3['frame']['markers'][0]['x'], ev3['frame']['markers'][0]['y'])
        idx0 = sess._marker_groups[0][0]
        cent_before = sess.scenario.users[0, idx0].mean(axis=0).copy()

        # Bật di chuyển cột mốc và cho mô phỏng chạy 4 bước
        ev_mv = sess.apply_event('toggle_markers_move', moving=True, speed=16.0)
        self.assertTrue(ev_mv['frame']['markers_moving'])
        st = sess.step(4)
        self.assertEqual(st['step'], 4)
        f_end = st['frames'][-1]
        m0_after = (f_end['markers'][0]['x'], f_end['markers'][0]['y'])
        self.assertGreater(np.hypot(m0_after[0] - m0_before[0], m0_after[1] - m0_before[1]), 10.0)
        self.assertGreater(len(f_end['markers'][0]['trail']), 2)
        cent_after = sess.scenario.users[4, idx0].mean(axis=0)
        self.assertGreater(np.linalg.norm(cent_after - cent_before), 10.0)
        self.assertGreater(st['rows'][-1]['network_gbps'], 0.0)

        # Dời trực tiếp mốc 1 sang vị trí mới
        ev_reloc = sess.apply_event('move_marker', marker_id=1, x=900.0, y=900.0)
        self.assertAlmostEqual(ev_reloc['frame']['markers'][0]['x'], 900.0, places=1)

        # Xóa toàn bộ cột mốc và kiểm tra step tiếp không lỗi
        ev_clr = sess.apply_event('clear_markers')
        self.assertEqual(ev_clr['frame']['markers'], [])
        self.assertFalse(ev_clr['frame']['markers_moving'])
        st_post = sess.step(2)
        self.assertEqual(st_post['step'], 6)

    def test_v2_dynamic_buildings_and_ray_aabb(self):
        root = Path(__file__).resolve().parent.parent
        v2_cfg_path = root / 'configs' / 'v2.json'
        c = Config.load(v2_cfg_path) if v2_cfg_path.exists() else _v2_test_cfg(users=200, steps=120)
        sess = InteractiveSession(c, 30006, 12, 'greedy_3d', {}, preset='standard', enable_relay=True)
        ux, uy = sess.env.uav_xy[0]
        # Đặt tòa nhà ngay cạnh UAV 1 -> Ray-AABB bắt đầu kiểm tra che khuất trên bản đồ
        ev_b = sess.apply_event('add_building', x=float(np.clip(ux + 70.0, 120.0, c.area_m - 120.0)), y=float(np.clip(uy, 120.0, c.area_m - 120.0)))
        self.assertEqual(len(ev_b['frame']['buildings']), 1)
        self.assertGreaterEqual(int(ev_b['frame']['blocked_links']), 0)
        st = sess.step(2)
        self.assertEqual(len(st['frames'][-1]['buildings']), 1)
        ev_c = sess.apply_event('clear_buildings')
        self.assertEqual(ev_c['frame']['buildings'], [])


if __name__ == '__main__':
    unittest.main()
