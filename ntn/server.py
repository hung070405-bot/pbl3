import json
import uuid
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import webbrowser
import numpy as np
from .config import Config
from .agent import Agent, load_any_agent
from .environment import Environment, make_scenario, baseline_actions
from .physics import rf_rates
from .experiment import rollout, METRICS


class InteractiveSession:
    """Phiên mô phỏng tương tác từng bước: cho phép thả mây, xóa mây và dời cụm user trực tiếp."""

    def __init__(self, cfg, seed, steps, policy, loaded_models):
        self.id = uuid.uuid4().hex[:12]
        self.cfg = Config(**cfg.to_dict())
        self.cfg.steps = int(steps)
        self.seed = int(seed)
        self.loaded = loaded_models
        self.policy = policy
        self.agent = loaded_models[policy][0] if policy in loaded_models else None
        self.scenario = make_scenario(self.cfg, self.seed)
        self.env = Environment(self.cfg, self.agent.observe_cloud if self.agent else True)
        self.obs = self.env.reset(self.scenario)
        self.rng = np.random.default_rng(self.seed + 987654)
        self.distance = 0.0
        self.events = []
        self.rows = []
        self.frames = []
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
            'actions': np.asarray(actions).tolist(),
            **row,
        }
        return row, frame

    def _record(self, actions, decision_ms, is_init=False):
        row, frame = self._build_entry(actions, decision_ms)
        if is_init and self.frames:
            self.rows[0] = row
            self.frames[0] = frame
        else:
            self.rows.append(row)
            self.frames.append(frame)
        return row, frame

    def switch_policy(self, policy):
        if policy not in ['fixed', 'random', 'greedy', *self.loaded]:
            raise ValueError('Policy không hợp lệ hoặc chưa có model.')
        self.policy = policy
        self.agent = self.loaded[policy][0] if policy in self.loaded else None
        self.env.observe_cloud = self.agent.observe_cloud if self.agent else True
        self.obs = self.env.observation()
        return self.loaded[policy][1] if self.agent else None

    def step(self, count=1):
        count = max(1, min(int(count), 30))
        new_rows, new_frames = [], []
        done = self.env.t >= self.cfg.steps
        for _ in range(count):
            if self.env.t >= self.cfg.steps:
                done = True
                break
            t0 = time.perf_counter()
            if self.agent is None:
                actions = baseline_actions(self.env, self.policy, self.rng)
            elif getattr(self.agent, 'centralized', False):
                actions = self.agent.act(self.env.central_observation(), deterministic=True)
            else:
                actions = self.agent.act(self.obs)
            decision_ms = (time.perf_counter() - t0) * 1000.0
            self.obs, _, done, info = self.env.step(actions)
            self.distance += float(info['distance_m'].sum())
            r, f = self._record(actions, decision_ms)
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

    def apply_event(self, kind, x=0.0, y=0.0, radius_m=None, intensity=None, fraction=0.45, uav_idx=None, alive=None):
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
            for k in range(t_now, c.steps + 1):
                # Đám mây trôi tự nhiên theo gió (cloud_speed_m mỗi bước)
                cx = (x + (k - t_now) * c.cloud_speed_m) % c.area_m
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
            self.env.hap_rates[t_now:] = rf_rates(rem_users, self.env.hap, c.users).reshape(c.steps + 1 - t_now, c.users)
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
        else:
            raise ValueError(f'Sự kiện không hỗ trợ: {kind}')

        # Đo lại trạng thái vật lý tức thì tại bước hiện tại và cập nhật frame cuối
        prev_energy_kj = self.env.info.get('energy_kj', 0.0)
        prev_dist = self.env.info.get('distance_m', np.zeros(c.uavs, dtype=np.float64))
        self.env.info = self.env.measure(self.env.uav_xy, t_now)
        self.env.info['distance_m'] = prev_dist
        self.env.info['energy_kj'] = prev_energy_kj
        if prev_energy_kj > 0:
            self.env.info['ee_mbpj'] = float((self.env.info['ruav'].sum() / 1e6) / (prev_energy_kj * 1000.0 + 1e-9))
        self.obs = self.env.observation()
        last_actions = self.frames[-1]['actions'] if self.frames else [4] * c.uavs
        last_ms = self.frames[-1]['decision_ms'] if self.frames else 0.0
        row, frame = self._build_entry(last_actions, last_ms)
        if self.frames:
            self.rows[-1] = row
            self.frames[-1] = frame
        ev = {'step': t_now, 'kind': kind, 'label': label, 'x': round(float(x), 1), 'y': round(float(y), 1), **ev_extra}
        self.events.append(ev)
        return {
            'session_id': self.id,
            'step': t_now,
            'max_steps': c.steps,
            'event': ev,
            'events': self.events,
            'row': row,
            'frame': frame,
        }


class ArenaSession:
    """Đấu trường so sánh song song 2 chính sách trên cùng kịch bản và sự kiện đồng thời."""

    def __init__(self, cfg, seed, steps, policy_left, policy_right, loaded_models, profile='default'):
        self.id = uuid.uuid4().hex[:12]
        self.profile = profile
        self.cfg = Config(**cfg.to_dict())
        self.cfg.steps = int(steps)
        self.seed = int(seed)
        self.left = InteractiveSession(self.cfg, self.seed, self.cfg.steps, policy_left, loaded_models)
        self.right = InteractiveSession(self.cfg, self.seed, self.cfg.steps, policy_right, loaded_models)

    def start_payload(self, loaded_models):
        return {
            'arena_id': self.id,
            'profile': self.profile,
            'config': self.cfg.to_dict(),
            'seed': self.seed,
            'step': 0,
            'max_steps': self.cfg.steps,
            'done': False,
            'events': [],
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
        res_l = self.left.step(count)
        res_r = self.right.step(count)
        return {
            'arena_id': self.id,
            'profile': self.profile,
            'step': res_l['step'],
            'max_steps': res_l['max_steps'],
            'done': res_l['done'] or res_r['done'],
            'events': self.left.events,
            'left': {'policy': res_l['policy'], 'rows': res_l['rows'], 'frames': res_l['frames']},
            'right': {'policy': res_r['policy'], 'rows': res_r['rows'], 'frames': res_r['frames']},
        }

    def apply_event(self, kind, x=0.0, y=0.0, radius_m=None, intensity=None, fraction=0.45, uav_idx=None, alive=None):
        target_alive = alive
        if kind == 'toggle_uav' and target_alive is None:
            if uav_idx is None:
                raise ValueError('Thiếu chỉ số uav_idx.')
            idx = int(uav_idx)
            if not 0 <= idx < self.cfg.uavs:
                raise ValueError(f'Chỉ số UAV không hợp lệ: {idx}')
            target_alive = not bool(self.left.env.alive_mask[idx])
        res_l = self.left.apply_event(kind, x=x, y=y, radius_m=radius_m, intensity=intensity, fraction=fraction, uav_idx=uav_idx, alive=target_alive)
        res_r = self.right.apply_event(kind, x=x, y=y, radius_m=radius_m, intensity=intensity, fraction=fraction, uav_idx=uav_idx, alive=target_alive)
        return {
            'arena_id': self.id,
            'profile': self.profile,
            'step': res_l['step'],
            'max_steps': res_l['max_steps'],
            'event': res_l['event'],
            'events': res_l['events'],
            'left': {'row': res_l['row'], 'frame': res_l['frame']},
            'right': {'row': res_r['row'], 'frame': res_r['frame']},
        }


def serve(root, port, no_browser, model_paths, enhanced_model_paths=None):
    default_cfg = Config.load(root / 'configs' / 'default.json')
    enh_path = root / 'configs' / 'enhanced.json'
    enhanced_cfg = Config.load(enh_path) if enh_path.exists() else Config(
        **{**default_cfg.to_dict(), 'use_sinr': True, 'smooth_overlap': True, 'overlap_penalty': 1.2,
           'energy_penalty': 0.08, 'enable_3d': True, 'fault_prob': 0.15}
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
    }
    sessions = {}
    arenas = {}

    def get_profile(name='default'):
        prof = str(name or 'default')
        if prof not in profiles:
            raise ValueError(f'Môi trường không hợp lệ: {prof}')
        return prof, profiles[prof]['config'], profiles[prof]['loaded']

    def check_policy(policy, prof_name='default'):
        _, prof_cfg, prof_loaded = get_profile(prof_name)
        if policy not in ['fixed', 'random', 'greedy', *prof_loaded]:
            raise ValueError(f'Policy "{policy}" chưa có model cho chế độ "{prof_name}".')
        agent = prof_loaded[policy][0] if policy in prof_loaded else None
        if agent:
            for key in ['area_m', 'uavs', 'users', 'uav_altitude_m', 'hap_altitude_m', 'radius_m', 'move_m', 'cloud_grid', 'user_grid', 'use_sinr', 'enable_3d']:
                if getattr(agent.cfg, key) != getattr(prof_cfg, key):
                    raise ValueError('Model custom không khớp cấu hình giao diện. Dùng evaluate --config để chạy đúng.')
        return agent, prof_cfg, prof_loaded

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
                if route.path == '/':
                    return self.reply((root / 'web' / 'index.html').read_bytes(), kind='text/html; charset=utf-8')
                if route.path.startswith('/vendor/'):
                    vendor_dir = (root / 'web' / 'vendor').resolve()
                    target = (vendor_dir / route.path.removeprefix('/vendor/')).resolve()
                    if target.parent == vendor_dir and target.suffix == '.js' and target.is_file():
                        return self.reply(target.read_bytes(), kind='application/javascript; charset=utf-8')
                    return self.reply({'error': 'Không tìm thấy tệp vendor.'}, 404)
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
                    return self.reply({
                        'default': read_csv_if(p_def),
                        'enhanced': read_csv_if(p_enh),
                        'fault': read_csv_if(p_flt),
                    })
                if route.path == '/api/simulate':
                    q = parse_qs(route.query)
                    policy = q.get('policy', ['dqn'])[0]
                    prof_name = q.get('profile', ['default'])[0]
                    seed = int(q.get('seed', ['30000'])[0])
                    steps = int(q.get('steps', ['120'])[0])
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    agent, prof_cfg, prof_loaded = check_policy(policy, prof_name)
                    current = Config(**prof_cfg.to_dict())
                    current.steps = steps
                    summary, rows, frames = rollout(current, make_scenario(current, seed), policy, agent)
                    return self.reply({
                        'profile': prof_name,
                        'config': current.to_dict(),
                        'policy': policy,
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
                    seed = int(payload.get('seed', 30000))
                    steps = int(payload.get('steps', 120))
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    _, prof_cfg, prof_loaded = check_policy(policy, prof_name)
                    # Giới hạn bộ nhớ tối đa 16 phiên gần nhất
                    if len(sessions) >= 16:
                        sessions.pop(next(iter(sessions)))
                    sess = InteractiveSession(prof_cfg, seed, steps, policy, prof_loaded)
                    sess.profile = prof_name
                    sessions[sess.id] = sess
                    return self.reply({
                        'session_id': sess.id,
                        'profile': prof_name,
                        'config': sess.cfg.to_dict(),
                        'policy': sess.policy,
                        'seed': sess.seed,
                        'step': sess.env.t,
                        'max_steps': sess.cfg.steps,
                        'done': False,
                        'rows': sess.rows,
                        'frames': sess.frames,
                        'events': sess.events,
                        'model': prof_loaded[policy][1] if sess.agent else None,
                    })

                if route.path == '/api/arena/start':
                    prof_name = str(payload.get('profile', 'enhanced'))
                    policy_left = str(payload.get('policy_left', 'ppo'))
                    policy_right = str(payload.get('policy_right', 'double'))
                    seed = int(payload.get('seed', 30000))
                    steps = int(payload.get('steps', 120))
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    _, prof_cfg, prof_loaded = check_policy(policy_left, prof_name)
                    check_policy(policy_right, prof_name)
                    if len(arenas) >= 8:
                        arenas.pop(next(iter(arenas)))
                    arena = ArenaSession(prof_cfg, seed, steps, policy_left, policy_right, prof_loaded, profile=prof_name)
                    arenas[arena.id] = arena
                    return self.reply(arena.start_payload(prof_loaded))

                if route.path in ('/api/arena/step', '/api/arena/event'):
                    aid = str(payload.get('arena_id', ''))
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
                    ))

                sid = str(payload.get('session_id', ''))
                if sid not in sessions:
                    raise ValueError('Phiên tương tác không tồn tại hoặc đã hết hạn. Hãy bấm Khởi động lại.')
                sess = sessions[sid]

                if route.path == '/api/interactive/step':
                    count = int(payload.get('count', 1))
                    return self.reply(sess.step(count))

                if route.path == '/api/interactive/event':
                    kind = str(payload.get('kind', ''))
                    if kind == 'switch_policy':
                        new_pol = str(payload.get('policy', ''))
                        check_policy(new_pol, getattr(sess, 'profile', 'default'))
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
                    ))

                return self.reply({'error': 'Không tìm thấy endpoint.'}, 404)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self.reply({'error': str(exc)}, 400)

        def log_message(self, fmt, *args):
            pass

    # Chỉ listen trên máy hiện tại, không publish ra internet.
    try:
        server = HTTPServer(('127.0.0.1', port), Handler)
    except OSError as exc:
        raise ValueError(f'Không mở được cổng {port}; thử --port 8766. {exc}') from exc
    url = f'http://127.0.0.1:{port}'
    print(f'Mở trình duyệt: {url}\nCtrl+C để dừng. Mô phỏng chạy tại máy của bạn.', flush=True)
    if not no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nĐã dừng demo.')
    finally:
        server.server_close()
