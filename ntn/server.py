import json
import os
import threading
import uuid
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import webbrowser
import numpy as np
from .config import Config
from .agent import Agent, load_any_agent
from .environment import Environment, make_scenario, baseline_actions
from .physics import rf_rates, rf_spectral_efficiency
from .experiment import rollout, METRICS, _agent_obs, _offline_kmeans_step


class InteractiveSession:
    """Phiên mô phỏng tương tác từng bước: cho phép cắm cột mốc di chuyển, thả mây, xóa mây và dời cụm user trực tiếp."""

    def __init__(self, cfg, seed, steps, policy, loaded_models, preset='standard', enable_relay=False, auto_schedule=True, uavs=None):
        self.id = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self.last_used = time.time()
        self.cfg = Config(**cfg.to_dict())
        self.cfg.steps = int(steps)
        if uavs is not None:
            self.cfg.uavs = int(uavs)
        self.cfg.enable_relay = bool(enable_relay)
        self.cfg.validate()
        self.seed = int(seed)
        self.preset = str(preset or 'standard')
        self.auto_schedule = bool(auto_schedule)
        self.loaded = loaded_models
        self.policy = policy
        self.agent = loaded_models[policy][0] if policy in loaded_models else None
        self.scenario = make_scenario(self.cfg, self.seed, preset=self.preset)
        self.scheduled_events = list(self.scenario.scheduled_events or [])
        self._fired_sched = set()
        self.env = Environment(self.cfg, self.agent.observe_cloud if self.agent else True)
        self.env.reset(self.scenario)
        self.obs = self._current_obs()
        self.rng = np.random.default_rng(self.seed + 987654)
        self._prev_active_cnt = None
        self.distance = 0.0
        self.events = []
        self.rows = []
        self.frames = []
        self.markers = []
        self._marker_groups = []
        self._next_marker_id = 1
        self.markers_moving = False
        self.marker_speed_m = 14.0
        self._base_buildings = [dict(b) for b in (self.scenario.buildings or [])]
        self._next_bldg_id = len(self._base_buildings) + 1
        # Ghi nhận trạng thái khởi tạo ở bước 0 (trước bước di chuyển đầu tiên)
        self.env.info['distance_m'] = np.zeros(self.cfg.uavs, dtype=np.float64)
        self._record(actions=np.full(self.cfg.uavs, 4, dtype=int), decision_ms=0.0, is_init=True)

    def _build_entry(self, actions, decision_ms):
        info = self.env.info
        t = self.env.t
        row = {
            'step': t,
            **{k: info[k] for k in METRICS},
            'reward_mean': float(info['reward'].mean()),
            'distance_m': float(self.distance),
            'decision_ms': float(decision_ms),
            'inference_ms': float(decision_ms),
            'user_qos_pct': float(info.get('user_qos_pct', 0.0)),
            'sos_qos_pct': float(info.get('sos_qos_pct', 0.0)),
            'min_battery_kj': float(info.get('min_battery_kj', self.cfg.battery_max_kj)),
            'collision_pairs': int(info.get('collision_pairs', 0)),
        }
        frame = {
            't': t,
            'uavs': self.env.uav_xy.tolist(),
            'uav_z': self.env.uav_z.tolist(),
            'uav_radii': info['uav_radii'].tolist(),
            'alive_mask': self.env.alive_mask.tolist(),
            'users': self.scenario.users[t].tolist(),
            'cloud': self.scenario.clouds[t].tolist(),
            'assigned': info['assigned'].tolist(),
            'ruav_gbps': (info['ruav'] / 1e9).tolist(),
            'cfso_gbps': (info['cfso'] / 1e9).tolist(),
            'direct_cfso_gbps': (info.get('direct_cfso', info['cfso']) / 1e9).tolist(),
            'user_qos_ok': info.get('user_qos_ok', np.asarray(info['assigned']) >= 0).tolist(),
            'battery_kj': info.get('battery_kj', np.full(self.cfg.uavs, self.cfg.battery_max_kj)).tolist(),
            'battery_depleted': info.get('battery_depleted', np.zeros(self.cfg.uavs, dtype=bool)).tolist(),
            'relay_links': info.get('relay_links', []),
            'relay_gbps': float(info.get('relay_gbps', 0.0)),
            'sos_total': int(info.get('sos_total', 0)),
            'sos_uav': int(info.get('sos_uav', 0)),
            'sos_cov_pct': float(info.get('sos_cov_pct', 0.0)),
            'blocked_links': int(info.get('blocked_links', 0)),
            'explain': self.env.explain_vectors(),
            'actions': np.asarray(actions).tolist(),
            'markers': [
                {
                    'id': int(m['id']),
                    'label': m['label'],
                    'x': round(float(m['x']), 1),
                    'y': round(float(m['y']), 1),
                    'vx': round(float(m['vx']), 2),
                    'vy': round(float(m['vy']), 2),
                    'radius': float(m['radius']),
                    'trail': list(m['trail']),
                }
                for m in self.markers
            ],
            'markers_moving': bool(self.markers_moving),
            'buildings': [dict(b) for b in (self.scenario.buildings or [])],
            **row,
        }
        return row, frame

    def _recompute_hap_step(self, t_idx):
        c = self.cfg
        users_t = self.scenario.users[t_idx]
        if c.channel_v2:
            self.env.hap_se[t_idx] = rf_spectral_efficiency(
                users_t, self.env.hap, use_sinr=False,
                carrier_freq_hz=c.carrier_freq_hz, rf_bandwidth_hz=c.hap_bandwidth_hz,
                beamwidth_deg=c.beamwidth_deg, noise_figure_db=c.noise_figure_db,
                hap_gain_dbi=c.hap_gain_dbi,
            ).reshape(c.users)
            self.env.hap_rates[t_idx] = (c.hap_bandwidth_hz / c.users) * self.env.hap_se[t_idx]
        else:
            self.env.hap_rates[t_idx] = rf_rates(
                users_t, self.env.hap, c.users,
                realistic_channel=c.realistic_channel,
                beamwidth_deg=c.beamwidth_deg,
                noise_figure_db=c.noise_figure_db,
            ).reshape(c.users)

    def _reassign_marker_clusters(self, t_now):
        c = self.cfg
        k = len(self.markers)
        if k == 0:
            self._marker_groups = []
            return
        n_active = max(k * 8, int(round(c.users * 0.75)))
        n_active = min(c.users, n_active)
        prio = self.scenario.priority_mask
        sos_idx = np.flatnonzero(prio) if prio is not None else np.array([], dtype=int)
        other_idx = np.flatnonzero(~prio) if prio is not None else np.arange(c.users, dtype=int)
        m_rng = np.random.default_rng(self.seed + 7771 + k * 37)
        need_other = max(0, n_active - len(sos_idx))
        chosen_other = other_idx[:need_other] if need_other >= len(other_idx) else m_rng.choice(other_idx, size=need_other, replace=False)

        buckets = [[] for _ in range(k)]
        for j, ui in enumerate(sos_idx):
            buckets[j % k].append(int(ui))
        # Phân đều các user thường theo round-robin để cụm cân đối rõ rệt quanh từng mốc
        for j, ui in enumerate(chosen_other):
            buckets[(j + len(sos_idx)) % k].append(int(ui))

        self._marker_groups = []
        for mi, m in enumerate(self.markers):
            idx_arr = np.asarray(buckets[mi], dtype=int)
            offs = m_rng.normal(0.0, 85.0, size=(len(idx_arr), 2))
            self._marker_groups.append((idx_arr, offs))
            if len(idx_arr):
                self.scenario.users[t_now, idx_arr] = np.clip(
                    np.array([m['x'], m['y']], dtype=np.float64) + offs,
                    20.0, c.area_m - 20.0,
                )
        self._recompute_hap_step(t_now)

    def _advance_markers_to(self, t_next):
        if not self.markers or not (0 <= t_next <= self.cfg.steps):
            return
        c = self.cfg
        lo, hi = 140.0, c.area_m - 140.0
        for mi, m in enumerate(self.markers):
            if self.markers_moving:
                ang = 0.045 * np.sin(t_next * 0.14 + m['id'] * 1.7)
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                nvx = m['vx'] * ca - m['vy'] * sa
                nvy = m['vx'] * sa + m['vy'] * ca
                spd = float(np.hypot(nvx, nvy)) or 1.0
                m['vx'] = nvx / spd * self.marker_speed_m
                m['vy'] = nvy / spd * self.marker_speed_m
                nx = float(m['x'] + m['vx'])
                ny = float(m['y'] + m['vy'])
                if nx < lo:
                    nx = lo + (lo - nx)
                    m['vx'] = abs(m['vx'])
                elif nx > hi:
                    nx = hi - (nx - hi)
                    m['vx'] = -abs(m['vx'])
                if ny < lo:
                    ny = lo + (lo - ny)
                    m['vy'] = abs(m['vy'])
                elif ny > hi:
                    ny = hi - (ny - hi)
                    m['vy'] = -abs(m['vy'])
                m['x'], m['y'] = nx, ny
                m['trail'].append([round(nx, 1), round(ny, 1)])
                if len(m['trail']) > 60:
                    m['trail'] = m['trail'][-60:]
            if mi < len(self._marker_groups):
                idx_arr, offs = self._marker_groups[mi]
                if len(idx_arr):
                    self.scenario.users[t_next, idx_arr] = np.clip(
                        np.array([m['x'], m['y']], dtype=np.float64) + offs,
                        20.0, c.area_m - 20.0,
                    )
        self._recompute_hap_step(t_next)

    def _record(self, actions, decision_ms, is_init=False):
        row, frame = self._build_entry(actions, decision_ms)
        if is_init and self.frames:
            self.rows[0] = row
            self.frames[0] = frame
        else:
            self.rows.append(row)
            self.frames.append(frame)
        return row, frame

    def _current_obs(self):
        if self.agent is None or getattr(self.agent, 'centralized', False):
            return self.env.observation()
        return _agent_obs(self.env, self.agent)

    def switch_policy(self, policy):
        if policy not in ['fixed', 'random', 'greedy', 'greedy_3d', 'offline_kmeans', *self.loaded]:
            raise ValueError('Policy không hợp lệ hoặc chưa có model.')
        self.policy = policy
        self.agent = self.loaded[policy][0] if policy in self.loaded else None
        self.env.observe_cloud = self.agent.observe_cloud if self.agent else True
        self.obs = self._current_obs()
        return self.loaded[policy][1] if self.agent else None

    def step(self, count=1):
        self.last_used = time.time()
        count = max(1, min(int(count), 30))
        new_rows, new_frames = [], []
        done = self.env.t >= self.cfg.steps
        for _ in range(count):
            if self.env.t >= self.cfg.steps:
                done = True
                break
            self._advance_markers_to(self.env.t + 1)
            t0 = time.perf_counter()
            if self.policy == 'offline_kmeans' and self.agent is None:
                eff_now = int(np.sum(self.env.alive_mask & (~self.env.battery_depleted))) if self.cfg.zeng_energy else int(np.sum(self.env.alive_mask))
                _, _, done, info = _offline_kmeans_step(self.env, self.env.t + 1, self.rng, prev_active_count=self._prev_active_cnt)
                self._prev_active_cnt = eff_now
                decision_ms = (time.perf_counter() - t0) * 1000.0
                actions = np.zeros(self.cfg.uavs, dtype=np.int64)
            else:
                if self.agent is None:
                    actions = baseline_actions(self.env, self.policy, self.rng)
                elif getattr(self.agent, 'centralized', False):
                    actions = self.agent.act(self.env.agent_central_obs(self.agent), deterministic=True)
                else:
                    actions = self.agent.act(self.obs)
                decision_ms = (time.perf_counter() - t0) * 1000.0
                _, _, done, info = self.env.step(actions)
            self.obs = self._current_obs()
            self.distance += float(info['distance_m'].sum())
            r, f = self._record(actions, decision_ms)
            if self.auto_schedule and self.scheduled_events:
                for idx_ev, sev in enumerate(self.scheduled_events):
                    if int(sev.get('step', -1)) == self.env.t and idx_ev not in self._fired_sched:
                        self._fired_sched.add(idx_ev)
                        res_ev = self.apply_event(
                            sev['kind'],
                            x=sev.get('x', 0.0), y=sev.get('y', 0.0),
                            radius_m=sev.get('radius_m'), intensity=sev.get('intensity'),
                            fraction=sev.get('fraction', 0.45),
                            uav_idx=sev.get('uav_idx'), alive=sev.get('alive'),
                        )
                        r, f = res_ev['row'], res_ev['frame']
            new_rows.append(r)
            new_frames.append(f)
            if done:
                break
        return {
            'session_id': self.id,
            'policy': self.policy,
            'step': self.env.t,
            'max_steps': self.cfg.steps,
            'done': bool(done),
            'rows': new_rows,
            'frames': new_frames,
            'events': self.events,
        }

    def apply_event(self, kind, x=0.0, y=0.0, radius_m=None, intensity=None, fraction=0.45, uav_idx=None, alive=None, enable_relay=None, moving=None, speed=None, marker_id=None):
        self.last_used = time.time()
        c = self.cfg
        t_now = self.env.t
        ev_extra = {}

        if kind in ('cloud_storm', 'cloud_clear'):
            x = float(np.clip(x, 0.0, c.area_m - 1.0))
            y = float(np.clip(y, 0.0, c.area_m - 1.0))
            rad = float(radius_m if radius_m is not None else (340.0 if kind == 'cloud_storm' else 380.0))
            target_val = float(intensity if intensity is not None else (c.cloud_max if kind == 'cloud_storm' else c.cloud_min))
            g = c.cloud_grid
            cell = c.area_m / g
            centers = (np.arange(g) + 0.5) * cell
            gx, gy = np.meshgrid(centers, centers)
            storm_speed = max(15.0, float(c.cloud_speed_m)) if kind == 'cloud_storm' else float(c.cloud_speed_m)
            for k in range(t_now, c.steps + 1):
                # Đám mây trôi tự nhiên theo gió về hướng -x (bão mây trôi rõ hơn qua đội bay)
                cx = (x - (k - t_now) * storm_speed) % c.area_m
                dx = np.minimum(np.abs(gx - cx), c.area_m - np.abs(gx - cx))
                dy = gy - y
                dist2 = dx * dx + dy * dy
                w = np.exp(-0.5 * dist2 / max(1.0, (rad * 0.55) ** 2))
                if kind == 'cloud_storm':
                    self.scenario.clouds[k] = np.clip(
                        self.scenario.clouds[k] + (target_val - self.scenario.clouds[k]) * w,
                        c.cloud_min, c.cloud_max,
                    )
                else:
                    self.scenario.clouds[k] = np.clip(
                        self.scenario.clouds[k] * (1.0 - w) + target_val * w,
                        c.cloud_min, c.cloud_max,
                    )
            label = 'Tạo bão mây' if kind == 'cloud_storm' else 'Xóa mây'
        elif kind == 'move_hotspot':
            x = float(np.clip(x, 0.0, c.area_m - 1.0))
            y = float(np.clip(y, 0.0, c.area_m - 1.0))
            frac = float(np.clip(fraction, 0.1, 0.8))
            spread = float(radius_m if radius_m is not None else 140.0)
            n_move = max(10, int(round(c.users * frac)))
            # Chọn các user ở xa điểm đích nhất để gom thành điểm nóng rõ rệt
            cur_users = self.scenario.users[t_now]
            dists = np.linalg.norm(cur_users - np.array([x, y]), axis=1)
            idx = np.argsort(dists)[-n_move:]
            ev_rng = np.random.default_rng(self.seed + t_now * 997 + int(x) + int(y))
            new_base = np.clip(ev_rng.normal([x, y], spread, (n_move, 2)), 0.0, c.area_m - 1.0)
            shifts = new_base - cur_users[idx]
            for k in range(t_now, c.steps + 1):
                self.scenario.users[k, idx] = np.clip(self.scenario.users[k, idx] + shifts, 0.0, c.area_m - 1.0)
            # Cập nhật lại HAP baseline rate từ t_now trở đi
            rem_users = self.scenario.users[t_now:].reshape(-1, 2)
            if c.channel_v2:
                self.env.hap_se[t_now:] = rf_spectral_efficiency(
                    rem_users, self.env.hap, use_sinr=False,
                    carrier_freq_hz=c.carrier_freq_hz, rf_bandwidth_hz=c.hap_bandwidth_hz,
                    beamwidth_deg=c.beamwidth_deg, noise_figure_db=c.noise_figure_db,
                    hap_gain_dbi=c.hap_gain_dbi,
                ).reshape(c.steps + 1 - t_now, c.users)
                self.env.hap_rates[t_now:] = (c.hap_bandwidth_hz / c.users) * self.env.hap_se[t_now:]
            else:
                self.env.hap_rates[t_now:] = rf_rates(
                    rem_users, self.env.hap, c.users,
                    realistic_channel=c.realistic_channel,
                    beamwidth_deg=c.beamwidth_deg,
                    noise_figure_db=c.noise_figure_db,
                ).reshape(c.steps + 1 - t_now, c.users)
            label = 'Dời cụm user'
        elif kind == 'toggle_uav':
            if uav_idx is None:
                raise ValueError('Thiếu chỉ số uav_idx.')
            idx = int(uav_idx)
            if not 0 <= idx < c.uavs:
                raise ValueError(f'Chỉ số UAV không hợp lệ: {idx}')
            next_alive = (not bool(self.env.alive_mask[idx])) if alive is None else bool(alive)
            self.env.set_uav_alive(idx, next_alive)
            x = float(self.env.uav_xy[idx, 0])
            y = float(self.env.uav_xy[idx, 1])
            label = f'{"Khôi phục" if next_alive else "Ngắt"} UAV {idx + 1}'
            ev_extra = {'uav_idx': idx, 'alive': next_alive}
        elif kind == 'toggle_relay':
            next_relay = (not bool(c.enable_relay)) if enable_relay is None else bool(enable_relay)
            c.enable_relay = next_relay
            x = 0.5 * c.area_m
            y = 0.5 * c.area_m
            label = 'Bật UAV–UAV Relay' if next_relay else 'Tắt UAV–UAV Relay'
            ev_extra = {'enable_relay': next_relay}
        elif kind == 'spawn_uav':
            if self.agent is not None and getattr(self.agent, 'obs_mode', 'legacy') not in ('flex', 'flex_mappo'):
                flex_key = 'flex_mappo' if 'flex_mappo' in self.loaded else ('ppo_flex' if 'ppo_flex' in self.loaded else None)
                if flex_key is not None:
                    self.policy = flex_key
                    self.agent = self.loaded[flex_key][0]
                    self.env.observe_cloud = self.agent.observe_cloud
                    flex_name = 'Flex-MAPPO' if flex_key == 'flex_mappo' else 'PPO Linh hoạt'
                    sw_note = f' (chuyển {flex_name})'
                else:
                    raise ValueError('Chính sách hiện tại cố định 3 UAV. Hãy chọn Flex-MAPPO hoặc Greedy để thả thêm UAV.')
            else:
                sw_note = ''
            new_idx = self.env.spawn_uav(x, y)
            x = float(self.env.uav_xy[new_idx, 0])
            y = float(self.env.uav_xy[new_idx, 1])
            label = f'Thả UAV cứu viện {new_idx + 1}{sw_note}'
            ev_extra = {'uav_idx': new_idx, 'uavs': int(c.uavs), 'policy': self.policy}
        elif kind == 'add_marker':
            mx = float(np.clip(x, 80.0, c.area_m - 80.0))
            my = float(np.clip(y, 80.0, c.area_m - 80.0))
            rad = float(radius_m if radius_m is not None else 130.0)
            to_ctr_ang = float(np.arctan2(0.5 * c.area_m - my, 0.5 * c.area_m - mx))
            ang = to_ctr_ang + (0.45 if (self._next_marker_id % 2 == 0) else -0.45)
            if len(self.markers) >= 6:
                oldest = self.markers.pop(0)
                mid = oldest['id']
                mlabel = oldest['label']
            else:
                mid = self._next_marker_id
                mlabel = f'M{mid}'
                self._next_marker_id += 1
            m_obj = {
                'id': mid,
                'label': mlabel,
                'x': mx,
                'y': my,
                'vx': float(np.cos(ang) * self.marker_speed_m),
                'vy': float(np.sin(ang) * self.marker_speed_m),
                'radius': rad,
                'trail': [[round(mx, 1), round(my, 1)]],
            }
            self.markers.append(m_obj)
            self._reassign_marker_clusters(t_now)
            x, y = mx, my
            label = f'Cắm cột mốc {mlabel}'
            ev_extra = {'marker_id': mid, 'markers_count': len(self.markers), 'markers_moving': bool(self.markers_moving)}
        elif kind == 'move_marker':
            if marker_id is None:
                raise ValueError('Thiếu marker_id.')
            tid = int(marker_id)
            target_idx = next((idx_m for idx_m, mm in enumerate(self.markers) if mm['id'] == tid), None)
            if target_idx is None:
                raise ValueError(f'Không thấy cột mốc {tid}.')
            mx = float(np.clip(x, 80.0, c.area_m - 80.0))
            my = float(np.clip(y, 80.0, c.area_m - 80.0))
            m_obj = self.markers[target_idx]
            m_obj['x'], m_obj['y'] = mx, my
            m_obj['trail'].append([round(mx, 1), round(my, 1)])
            if len(m_obj['trail']) > 60:
                m_obj['trail'] = m_obj['trail'][-60:]
            if target_idx < len(self._marker_groups):
                idx_arr, offs = self._marker_groups[target_idx]
                if len(idx_arr):
                    self.scenario.users[t_now, idx_arr] = np.clip(
                        np.array([mx, my], dtype=np.float64) + offs,
                        20.0, c.area_m - 20.0,
                    )
            self._recompute_hap_step(t_now)
            x, y = mx, my
            label = f'Dời cột mốc {m_obj["label"]}'
            ev_extra = {'marker_id': tid, 'markers_count': len(self.markers)}
        elif kind == 'toggle_markers_move':
            if speed is not None:
                self.marker_speed_m = float(np.clip(float(speed), 4.0, 24.0))
            next_moving = (not bool(self.markers_moving)) if moving is None else bool(moving)
            if next_moving and not self.markers:
                presets_xy = [
                    (0.24 * c.area_m, 0.28 * c.area_m),
                    (0.76 * c.area_m, 0.30 * c.area_m),
                    (0.50 * c.area_m, 0.76 * c.area_m),
                ]
                for mx, my in presets_xy:
                    mid = self._next_marker_id
                    self._next_marker_id += 1
                    to_ctr_ang = float(np.arctan2(0.5 * c.area_m - my, 0.5 * c.area_m - mx)) + (0.45 if mid % 2 == 0 else -0.45)
                    self.markers.append({
                        'id': mid,
                        'label': f'M{mid}',
                        'x': float(mx),
                        'y': float(my),
                        'vx': float(np.cos(to_ctr_ang) * self.marker_speed_m),
                        'vy': float(np.sin(to_ctr_ang) * self.marker_speed_m),
                        'radius': 130.0,
                        'trail': [[round(float(mx), 1), round(float(my), 1)]],
                    })
                self._reassign_marker_clusters(t_now)
            self.markers_moving = next_moving
            x = self.markers[0]['x'] if self.markers else 0.5 * c.area_m
            y = self.markers[0]['y'] if self.markers else 0.5 * c.area_m
            label = 'Bật di chuyển cột mốc' if next_moving else 'Dừng di chuyển cột mốc'
            ev_extra = {'markers_moving': bool(next_moving), 'markers_count': len(self.markers), 'speed': float(self.marker_speed_m)}
        elif kind == 'clear_markers':
            cur_u = self.scenario.users[t_now].copy()
            for k in range(t_now, c.steps + 1):
                self.scenario.users[k] = cur_u
            rem_users = self.scenario.users[t_now:].reshape(-1, 2)
            if c.channel_v2:
                self.env.hap_se[t_now:] = rf_spectral_efficiency(
                    rem_users, self.env.hap, use_sinr=False,
                    carrier_freq_hz=c.carrier_freq_hz, rf_bandwidth_hz=c.hap_bandwidth_hz,
                    beamwidth_deg=c.beamwidth_deg, noise_figure_db=c.noise_figure_db,
                    hap_gain_dbi=c.hap_gain_dbi,
                ).reshape(c.steps + 1 - t_now, c.users)
                self.env.hap_rates[t_now:] = (c.hap_bandwidth_hz / c.users) * self.env.hap_se[t_now:]
            else:
                self.env.hap_rates[t_now:] = rf_rates(
                    rem_users, self.env.hap, c.users,
                    realistic_channel=c.realistic_channel,
                    beamwidth_deg=c.beamwidth_deg,
                    noise_figure_db=c.noise_figure_db,
                ).reshape(c.steps + 1 - t_now, c.users)
            self.markers = []
            self._marker_groups = []
            self.markers_moving = False
            self._next_marker_id = 1
            x, y = 0.5 * c.area_m, 0.5 * c.area_m
            label = 'Đã xóa toàn bộ cột mốc'
            ev_extra = {'markers_count': 0, 'markers_moving': False}
        elif kind == 'add_building':
            bx = float(np.clip(x, 100.0, c.area_m - 100.0))
            by = float(np.clip(y, 100.0, c.area_m - 100.0))
            if self.scenario.buildings is None:
                self.scenario.buildings = []
            bid = self._next_bldg_id
            self._next_bldg_id += 1
            bh = float(105.0 + ((bid * 17) % 35))
            b_obj = {'x': round(bx, 1), 'y': round(by, 1), 'w': 125.0, 'd': 115.0, 'h': bh, 'label': f'Tòa {bid} · {int(bh)}m'}
            if len(self.scenario.buildings) >= 14:
                rep_idx = len(self._base_buildings) if len(self._base_buildings) < len(self.scenario.buildings) else 0
                self.scenario.buildings.pop(rep_idx)
            self.scenario.buildings.append(b_obj)
            x, y = bx, by
            label = f'Đặt tòa nhà ({int(bh)} m)'
            ev_extra = {'buildings_count': len(self.scenario.buildings)}
        elif kind == 'clear_buildings':
            self.scenario.buildings = [dict(b) for b in self._base_buildings] if self._base_buildings else None
            self._next_bldg_id = len(self._base_buildings) + 1
            x, y = 0.5 * c.area_m, 0.5 * c.area_m
            label = 'Đã xóa tòa nhà tự đặt'
            ev_extra = {'buildings_count': len(self._base_buildings)}
        else:
            raise ValueError(f'Sự kiện không hỗ trợ: {kind}')

        # Đo lại trạng thái vật lý tức thì tại bước hiện tại và cập nhật frame cuối
        prev_energy_kj = self.env.info.get('energy_kj', 0.0)
        prev_dist = self.env.info.get('distance_m', np.zeros(c.uavs, dtype=np.float64))
        self.env.info = self.env.measure(
            self.env.uav_xy, t_now, self.env.uav_z, self.env.alive_mask,
            battery_kj=self.env.battery_kj, prev_outage_streak=self.env.user_outage_streak,
        )
        self.env.info['distance_m'] = prev_dist
        self.env.info['energy_kj'] = prev_energy_kj
        if prev_energy_kj > 0:
            if c.channel_v2:
                self.env.info['ee_mbpj'] = float((self.env.info['network_gbps'] * 1000.0 * c.dt_s) / (prev_energy_kj * 1000.0 + 1e-9))
            else:
                self.env.info['ee_mbpj'] = float((self.env.info['ruav'].sum() / 1e6) / (prev_energy_kj * 1000.0 + 1e-9))
        self.obs = self._current_obs()
        last_actions = list(self.frames[-1]['actions']) if self.frames else []
        if len(last_actions) < c.uavs:
            pad_item = [0.0, 0.0, 0.0] if (last_actions and isinstance(last_actions[0], list) and len(last_actions[0]) == 3) else (
                [0.0, 0.0] if (last_actions and isinstance(last_actions[0], list)) else 4
            )
            last_actions.extend([pad_item] * (c.uavs - len(last_actions)))
        elif len(last_actions) > c.uavs:
            last_actions = last_actions[:c.uavs]
        last_ms = self.frames[-1]['decision_ms'] if self.frames else 0.0
        row, frame = self._build_entry(last_actions, last_ms)
        if self.frames:
            self.rows[-1] = row
            self.frames[-1] = frame
        ev = {'step': t_now, 'kind': kind, 'label': label, 'x': round(float(x), 1), 'y': round(float(y), 1), **ev_extra}
        self.events.append(ev)
        return {
            'session_id': self.id,
            'uavs': int(c.uavs),
            'policy': self.policy,
            'step': t_now,
            'max_steps': c.steps,
            'event': ev,
            'events': self.events,
            'buildings': [dict(b) for b in (self.scenario.buildings or [])],
            'row': row,
            'frame': frame,
        }


class ArenaSession:
    """Đấu trường so sánh song song 2 chính sách trên cùng kịch bản và sự kiện đồng thời."""

    def __init__(self, cfg, seed, steps, policy_left, policy_right, loaded_models, profile='default', preset='standard', enable_relay=False, uavs=None):
        self.id = uuid.uuid4().hex[:12]
        self.profile = profile
        self.preset = str(preset or 'standard')
        self.cfg = Config(**cfg.to_dict())
        self.cfg.steps = int(steps)
        if uavs is not None:
            self.cfg.uavs = int(uavs)
        self.cfg.enable_relay = bool(enable_relay)
        self.cfg.validate()
        self.seed = int(seed)
        self.left = InteractiveSession(self.cfg, self.seed, self.cfg.steps, policy_left, loaded_models,
                                       preset=self.preset, enable_relay=self.cfg.enable_relay, auto_schedule=False, uavs=self.cfg.uavs)
        self.right = InteractiveSession(self.cfg, self.seed, self.cfg.steps, policy_right, loaded_models,
                                        preset=self.preset, enable_relay=self.cfg.enable_relay, auto_schedule=False, uavs=self.cfg.uavs)
        self.scheduled_events = list(self.left.scenario.scheduled_events or [])
        self._fired_sched = set()

    def start_payload(self, loaded_models):
        sc = self.left.scenario
        return {
            'arena_id': self.id,
            'profile': self.profile,
            'preset': self.preset,
            'enable_relay': bool(self.cfg.enable_relay),
            'config': self.cfg.to_dict(),
            'seed': self.seed,
            'step': 0,
            'max_steps': self.cfg.steps,
            'done': False,
            'events': [],
            'priority_mask': sc.priority_mask.tolist() if sc.priority_mask is not None else None,
            'buildings': sc.buildings,
            'landmarks': sc.landmarks,
            'scheduled_events': self.scheduled_events,
            'left': {
                'policy': self.left.policy,
                'rows': self.left.rows,
                'frames': self.left.frames,
                'model': loaded_models[self.left.policy][1] if self.left.agent else None,
            },
            'right': {
                'policy': self.right.policy,
                'rows': self.right.rows,
                'frames': self.right.frames,
                'model': loaded_models[self.right.policy][1] if self.right.agent else None,
            },
        }

    def step(self, count=1):
        count = max(1, min(int(count), 30))
        rows_l, frames_l, rows_r, frames_r = [], [], [], []
        done = self.left.env.t >= self.cfg.steps
        for _ in range(count):
            res_l = self.left.step(1)
            res_r = self.right.step(1)
            if not res_l['rows']:
                done = True
                break
            r_l, f_l = res_l['rows'][-1], res_l['frames'][-1]
            r_r, f_r = res_r['rows'][-1], res_r['frames'][-1]
            cur_t = self.left.env.t
            for idx_ev, sev in enumerate(self.scheduled_events):
                if int(sev.get('step', -1)) == cur_t and idx_ev not in self._fired_sched:
                    self._fired_sched.add(idx_ev)
                    ev_res = self.apply_event(
                        sev['kind'],
                        x=sev.get('x', 0.0), y=sev.get('y', 0.0),
                        radius_m=sev.get('radius_m'), intensity=sev.get('intensity'),
                        fraction=sev.get('fraction', 0.45),
                        uav_idx=sev.get('uav_idx'), alive=sev.get('alive'),
                    )
                    r_l, f_l = ev_res['left']['row'], ev_res['left']['frame']
                    r_r, f_r = ev_res['right']['row'], ev_res['right']['frame']
            rows_l.append(r_l); frames_l.append(f_l)
            rows_r.append(r_r); frames_r.append(f_r)
            done = res_l['done'] or res_r['done']
            if done:
                break
        return {
            'arena_id': self.id,
            'profile': self.profile,
            'step': self.left.env.t,
            'max_steps': self.cfg.steps,
            'done': bool(done),
            'events': self.left.events,
            'left': {'policy': self.left.policy, 'rows': rows_l, 'frames': frames_l},
            'right': {'policy': self.right.policy, 'rows': rows_r, 'frames': frames_r},
        }

    def apply_event(self, kind, x=0.0, y=0.0, radius_m=None, intensity=None, fraction=0.45, uav_idx=None, alive=None, enable_relay=None, moving=None, speed=None, marker_id=None):
        target_alive = alive
        target_relay = enable_relay
        target_moving = moving
        if kind == 'toggle_uav' and target_alive is None:
            if uav_idx is None:
                raise ValueError('Thiếu chỉ số uav_idx.')
            idx = int(uav_idx)
            if not 0 <= idx < self.cfg.uavs:
                raise ValueError(f'Chỉ số UAV không hợp lệ: {idx}')
            target_alive = not bool(self.left.env.alive_mask[idx])
        if kind == 'toggle_relay' and target_relay is None:
            target_relay = not bool(self.left.cfg.enable_relay)
        if kind == 'toggle_markers_move' and target_moving is None:
            target_moving = not bool(self.left.markers_moving)
        if kind == 'spawn_uav':
            if self.cfg.uavs >= 5:
                raise ValueError('Đã đạt tối đa 5 UAV trong đội bay.')
            for side in (self.left, self.right):
                if (side.agent is not None
                        and getattr(side.agent, 'obs_mode', 'legacy') not in ('flex', 'flex_mappo')
                        and 'flex_mappo' not in side.loaded
                        and 'ppo_flex' not in side.loaded):
                    raise ValueError('Chính sách hai bên cần hỗ trợ thả UAV (Flex-MAPPO / PPO Linh hoạt hoặc baseline).')
        res_l = self.left.apply_event(kind, x=x, y=y, radius_m=radius_m, intensity=intensity, fraction=fraction,
                                      uav_idx=uav_idx, alive=target_alive, enable_relay=target_relay,
                                      moving=target_moving, speed=speed, marker_id=marker_id)
        res_r = self.right.apply_event(kind, x=x, y=y, radius_m=radius_m, intensity=intensity, fraction=fraction,
                                       uav_idx=uav_idx, alive=target_alive, enable_relay=target_relay,
                                       moving=target_moving, speed=speed, marker_id=marker_id)
        self.cfg.enable_relay = bool(self.left.cfg.enable_relay)
        self.cfg.uavs = int(self.left.cfg.uavs)
        return {
            'arena_id': self.id,
            'profile': self.profile,
            'uavs': int(self.cfg.uavs),
            'enable_relay': bool(self.cfg.enable_relay),
            'step': res_l['step'],
            'max_steps': res_l['max_steps'],
            'event': res_l['event'],
            'events': res_l['events'],
            'left': {'policy': res_l['policy'], 'row': res_l['row'], 'frame': res_l['frame']},
            'right': {'policy': res_r['policy'], 'row': res_r['row'], 'frame': res_r['frame']},
        }


def serve(root, port, no_browser, model_paths, enhanced_model_paths=None, v2_model_paths=None, host=None):
    bind_host = host or os.environ.get('HOST') or ('0.0.0.0' if os.environ.get('PORT') else '127.0.0.1')
    default_cfg = Config.load(root / 'configs' / 'default.json')
    enh_path = root / 'configs' / 'enhanced.json'
    enhanced_cfg = Config.load(enh_path) if enh_path.exists() else Config(
        **{**default_cfg.to_dict(), 'use_sinr': True, 'smooth_overlap': True, 'overlap_penalty': 1.2,
           'energy_penalty': 0.08, 'enable_3d': True, 'fault_prob': 0.15}
    ).validate()
    v2_path = root / 'configs' / 'v2.json'
    v2_cfg = Config.load(v2_path) if v2_path.exists() else Config(
        **{**enhanced_cfg.to_dict(), 'channel_v2': True, 'zeng_energy': True, 'relay_pointing_error': True}
    ).validate()

    def load_map(paths):
        out = {}
        for label, path in (paths or {}).items():
            if path and (Path(path) / 'metadata.json').exists():
                out[label] = load_any_agent(path)
        return out

    profiles = {
        'default': {'config': default_cfg, 'loaded': load_map(model_paths)},
        'enhanced': {'config': enhanced_cfg, 'loaded': load_map(enhanced_model_paths)},
        'v2': {'config': v2_cfg, 'loaded': load_map(v2_model_paths)},
    }
    sessions = {}
    arenas = {}
    store_lock = threading.Lock()

    def get_profile(name='default'):
        prof = str(name or 'default')
        if prof not in profiles:
            raise ValueError(f'Môi trường không hợp lệ: {prof}')
        return prof, profiles[prof]['config'], profiles[prof]['loaded']

    def check_policy(policy, prof_name='default', uavs=None):
        _, prof_cfg, prof_loaded = get_profile(prof_name)
        target_uavs = int(prof_cfg.uavs if uavs is None else uavs)
        if not 2 <= target_uavs <= 5:
            raise ValueError('Số UAV phải từ 2 đến 5.')
        if policy not in ['fixed', 'random', 'greedy', 'greedy_3d', 'offline_kmeans', *prof_loaded]:
            raise ValueError(f'Policy "{policy}" chưa có model cho chế độ "{prof_name}".')
        agent = prof_loaded[policy][0] if policy in prof_loaded else None
        if agent:
            is_flex = getattr(agent, 'obs_mode', 'legacy') in ('flex', 'flex_mappo')
            if not is_flex and int(agent.cfg.uavs) != target_uavs:
                raise ValueError(f'Chính sách "{policy}" cố định {agent.cfg.uavs} UAV. Hãy chọn "Flex-MAPPO / PPO Linh hoạt (2–5 UAV)" hoặc baseline để chạy {target_uavs} UAV.')
            for key in ['area_m', 'users', 'uav_altitude_m', 'hap_altitude_m', 'radius_m', 'move_m', 'cloud_grid', 'user_grid', 'use_sinr', 'enable_3d', 'realistic_channel', 'beamwidth_deg', 'channel_v2', 'carrier_freq_hz', 'rf_bandwidth_hz']:
                if getattr(agent.cfg, key) != getattr(prof_cfg, key):
                    raise ValueError('Model custom không khớp cấu hình giao diện. Dùng evaluate --config để chạy đúng.')
        return agent, prof_cfg, prof_loaded, target_uavs

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, status=200, kind='application/json; charset=utf-8'):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            length = int(self.headers.get('Content-Length', '0') or 0)
            if length > 1024 * 1024:
                raise ValueError('Payload quá lớn.')
            raw = self.rfile.read(length) if length > 0 else b'{}'
            return json.loads(raw.decode('utf-8') or '{}')

        def do_GET(self):
            route = urlparse(self.path)
            try:
                if route.path == '/healthz':
                    with store_lock:
                        return self.reply({'status': 'ok', 'profiles': list(profiles.keys()), 'sessions': len(sessions)})
                if route.path == '/':
                    return self.reply((root / 'web' / 'index.html').read_bytes(), kind='text/html; charset=utf-8')
                if route.path.startswith('/vendor/'):
                    vendor_dir = (root / 'web' / 'vendor').resolve()
                    target = (vendor_dir / route.path.removeprefix('/vendor/')).resolve()
                    if target.parent == vendor_dir and target.suffix == '.js' and target.is_file():
                        return self.reply(target.read_bytes(), kind='application/javascript; charset=utf-8')
                    return self.reply({'error': 'Không tìm thấy tệp vendor.'}, 404)
                if route.path.startswith('/api/plots/'):
                    eval_v2_dir = (root / 'outputs' / 'eval_v2').resolve()
                    target = (eval_v2_dir / route.path.removeprefix('/api/plots/')).resolve()
                    if target.parent == eval_v2_dir and target.suffix.lower() == '.png' and target.is_file():
                        return self.reply(target.read_bytes(), kind='image/png')
                    return self.reply({'error': 'Không tìm thấy biểu đồ.'}, 404)
                if route.path == '/api/info':
                    return self.reply({
                        'models': {k: v[1] for k, v in profiles['default']['loaded'].items()},
                        'config': profiles['default']['config'].to_dict(),
                        'profiles': {
                            name: {
                                'config': p['config'].to_dict(),
                                'models': {k: v[1] for k, v in p['loaded'].items()},
                            }
                            for name, p in profiles.items()
                        },
                    })
                if route.path == '/api/results':
                    import csv
                    def read_csv_if(path):
                        return list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else []
                    p_def = root / 'outputs' / 'eval_step1_default' / 'summary.csv'
                    if not p_def.exists():
                        p_def = root / 'outputs' / 'evaluation_d3qn_500' / 'summary.csv'
                    if not p_def.exists():
                        p_def = root / 'outputs' / 'example_evaluation' / 'summary.csv'
                    p_enh = root / 'outputs' / 'eval_step1_enhanced' / 'summary.csv'
                    p_flt = root / 'outputs' / 'eval_step1_enhanced' / 'fault_tolerance.csv'
                    p_rly = root / 'outputs' / 'eval_step1_enhanced' / 'relay_ablation.csv'
                    p_fleet = root / 'outputs' / 'eval_step1_enhanced' / 'fleet_scaling.csv'
                    p_presets = root / 'outputs' / 'eval_step1_enhanced' / 'preset_benchmark.csv'
                    ev2 = root / 'outputs' / 'eval_v2'
                    return self.reply({
                        'default': read_csv_if(p_def),
                        'enhanced': read_csv_if(p_enh),
                        'fault': read_csv_if(p_flt),
                        'relay': read_csv_if(p_rly),
                        'fleet': read_csv_if(p_fleet),
                        'presets': read_csv_if(p_presets),
                        'v2': {
                            'presets': read_csv_if(ev2 / 'preset_benchmark_v2.csv'),
                            'stats': read_csv_if(ev2 / 'stats_tests_v2.csv'),
                            'fault': read_csv_if(ev2 / 'fault_tolerance_v2.csv'),
                            'relay': read_csv_if(ev2 / 'relay_ablation_v2.csv'),
                            'fleet': read_csv_if(ev2 / 'fleet_scaling_v2.csv'),
                        },
                    })
                if route.path == '/api/simulate':
                    q = parse_qs(route.query)
                    policy = q.get('policy', ['dqn'])[0]
                    prof_name = q.get('profile', ['default'])[0]
                    preset = q.get('preset', ['standard'])[0]
                    enable_relay = str(q.get('enable_relay', ['0'])[0]).lower() in ('1', 'true', 'yes')
                    seed = int(q.get('seed', ['30000'])[0])
                    steps = int(q.get('steps', ['120'])[0])
                    uavs = int(q['uavs'][0]) if 'uavs' in q else None
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    agent, prof_cfg, prof_loaded, target_uavs = check_policy(policy, prof_name, uavs)
                    current = Config(**prof_cfg.to_dict())
                    current.steps = steps
                    current.uavs = target_uavs
                    current.enable_relay = enable_relay
                    sc = make_scenario(current, seed, preset=preset)
                    summary, rows, frames = rollout(current, sc, policy, agent)
                    return self.reply({
                        'profile': prof_name,
                        'preset': preset,
                        'enable_relay': enable_relay,
                        'config': current.to_dict(),
                        'policy': policy,
                        'priority_mask': sc.priority_mask.tolist() if sc.priority_mask is not None else None,
                        'buildings': sc.buildings,
                        'landmarks': sc.landmarks,
                        'scheduled_events': sc.scheduled_events,
                        'summary': summary,
                        'rows': rows,
                        'frames': frames,
                        'model': prof_loaded[policy][1] if agent else None,
                    })
                return self.reply({'error': 'Không tìm thấy.'}, 404)
            except (ValueError, FileNotFoundError) as exc:
                return self.reply({'error': str(exc)}, 400)

        def do_POST(self):
            route = urlparse(self.path)
            try:
                payload = self.read_json()
                if route.path == '/api/interactive/start':
                    policy = str(payload.get('policy', 'double'))
                    prof_name = str(payload.get('profile', 'default'))
                    preset = str(payload.get('preset', 'standard'))
                    enable_relay = bool(payload.get('enable_relay', False))
                    seed = int(payload.get('seed', 30000))
                    steps = int(payload.get('steps', 120))
                    uavs = int(payload['uavs']) if payload.get('uavs') is not None else None
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    _, prof_cfg, prof_loaded, target_uavs = check_policy(policy, prof_name, uavs)
                    sess = InteractiveSession(prof_cfg, seed, steps, policy, prof_loaded, preset=preset, enable_relay=enable_relay, uavs=target_uavs)
                    sess.profile = prof_name
                    # Giới hạn bộ nhớ tối đa 32 phiên gần nhất (LRU)
                    with store_lock:
                        while len(sessions) >= 32:
                            oldest_sid = min(sessions, key=lambda k: sessions[k].last_used)
                            sessions.pop(oldest_sid, None)
                        sessions[sess.id] = sess
                    sc = sess.scenario
                    return self.reply({
                        'session_id': sess.id,
                        'profile': prof_name,
                        'preset': preset,
                        'enable_relay': bool(sess.cfg.enable_relay),
                        'config': sess.cfg.to_dict(),
                        'policy': sess.policy,
                        'seed': sess.seed,
                        'step': sess.env.t,
                        'max_steps': sess.cfg.steps,
                        'done': False,
                        'priority_mask': sc.priority_mask.tolist() if sc.priority_mask is not None else None,
                        'buildings': sc.buildings,
                        'landmarks': sc.landmarks,
                        'scheduled_events': sess.scheduled_events,
                        'rows': sess.rows,
                        'frames': sess.frames,
                        'events': sess.events,
                        'model': prof_loaded[policy][1] if sess.agent else None,
                    })

                if route.path == '/api/arena/start':
                    prof_name = str(payload.get('profile', 'v2'))
                    preset = str(payload.get('preset', 'standard'))
                    enable_relay = bool(payload.get('enable_relay', prof_name == 'v2'))
                    default_left = 'mappo_3d' if prof_name == 'v2' else 'ppo'
                    policy_left = str(payload.get('policy_left') or default_left)
                    seed = int(payload.get('seed', 30000))
                    steps = int(payload.get('steps', 120))
                    uavs = int(payload['uavs']) if payload.get('uavs') is not None else None
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    _, prof_cfg, prof_loaded, target_uavs = check_policy(policy_left, prof_name, uavs)
                    default_right = 'd3qn_3d' if 'd3qn_3d' in prof_loaded else ('d3qn' if 'd3qn' in prof_loaded else 'double')
                    policy_right = str(payload.get('policy_right') or default_right)
                    check_policy(policy_right, prof_name, target_uavs)
                    if len(arenas) >= 8:
                        arenas.pop(next(iter(arenas)))
                    arena = ArenaSession(prof_cfg, seed, steps, policy_left, policy_right, prof_loaded,
                                         profile=prof_name, preset=preset, enable_relay=enable_relay, uavs=target_uavs)
                    with store_lock:
                        if len(arenas) >= 12:
                            arenas.pop(next(iter(arenas)))
                        arenas[arena.id] = arena
                    return self.reply(arena.start_payload(prof_loaded))

                if route.path in ('/api/arena/step', '/api/arena/event'):
                    aid = str(payload.get('arena_id', ''))
                    with store_lock:
                        if aid not in arenas:
                            raise ValueError('Phiên đấu trường không tồn tại hoặc đã hết hạn. Hãy bấm Khởi tạo lại.')
                        arena = arenas[aid]
                    if route.path == '/api/arena/step':
                        return self.reply(arena.step(int(payload.get('count', 1))))
                    kind = str(payload.get('kind', ''))
                    return self.reply(arena.apply_event(
                        kind,
                        x=float(payload.get('x', 0.0)),
                        y=float(payload.get('y', 0.0)),
                        radius_m=payload.get('radius_m'),
                        intensity=payload.get('intensity'),
                        fraction=payload.get('fraction', 0.45),
                        uav_idx=payload.get('uav_idx'),
                        alive=payload.get('alive'),
                        enable_relay=payload.get('enable_relay'),
                        moving=payload.get('moving'),
                        speed=payload.get('speed'),
                        marker_id=payload.get('marker_id'),
                    ))

                sid = str(payload.get('session_id', ''))
                with store_lock:
                    if sid not in sessions:
                        raise ValueError('Phiên tương tác không tồn tại hoặc đã hết hạn. Hãy bấm Khởi động lại.')
                    sess = sessions[sid]

                with sess._lock:
                    if route.path == '/api/interactive/step':
                        count = int(payload.get('count', 1))
                        return self.reply(sess.step(count))

                    if route.path == '/api/interactive/event':
                        kind = str(payload.get('kind', ''))
                        if kind == 'switch_policy':
                            new_pol = str(payload.get('policy', ''))
                            check_policy(new_pol, getattr(sess, 'profile', 'default'), uavs=sess.cfg.uavs)
                            meta = sess.switch_policy(new_pol)
                            return self.reply({'session_id': sess.id, 'policy': sess.policy, 'model': meta})
                        x = float(payload.get('x', 0.0))
                        y = float(payload.get('y', 0.0))
                        radius_m = payload.get('radius_m')
                        intensity = payload.get('intensity')
                        fraction = payload.get('fraction', 0.45)
                        uav_idx = payload.get('uav_idx')
                        alive = payload.get('alive')
                        return self.reply(sess.apply_event(
                            kind, x=x, y=y, radius_m=radius_m, intensity=intensity,
                            fraction=fraction, uav_idx=uav_idx, alive=alive,
                            enable_relay=payload.get('enable_relay'),
                            moving=payload.get('moving'),
                            speed=payload.get('speed'),
                            marker_id=payload.get('marker_id'),
                        ))

                return self.reply({'error': 'Không tìm thấy endpoint.'}, 404)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self.reply({'error': str(exc)}, 400)

        def log_message(self, fmt, *args):
            pass

    try:
        server = ThreadingHTTPServer((bind_host, port), Handler)
    except OSError as exc:
        raise ValueError(f'Không mở được cổng {port}; thử --port 8766. {exc}') from exc
    url = f'http://{bind_host}:{port}'
    print(f'Mở trình duyệt: {url}\nCtrl+C để dừng.', flush=True)
    if not no_browser and bind_host == '127.0.0.1':
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nĐã dừng demo.')
    finally:
        server.server_close()
