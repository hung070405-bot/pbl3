import json
import uuid
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import webbrowser
import numpy as np
from .config import Config
from .agent import Agent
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
            'users': self.scenario.users[t].tolist(),
            'cloud': self.scenario.clouds[t].tolist(),
            'assigned': info['assigned'].tolist(),
            'ruav_gbps': (info['ruav'] / 1e9).tolist(),
            'cfso_gbps': (info['cfso'] / 1e9).tolist(),
            'actions': [int(a) for a in actions],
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
            actions = self.agent.act(self.obs) if self.agent else baseline_actions(self.env, self.policy, self.rng)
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

    def apply_event(self, kind, x, y, radius_m=None, intensity=None, fraction=0.45):
        c = self.cfg
        x = float(np.clip(x, 0.0, c.area_m - 1.0))
        y = float(np.clip(y, 0.0, c.area_m - 1.0))
        t_now = self.env.t

        if kind in ('cloud_storm', 'cloud_clear'):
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
        ev = {'step': t_now, 'kind': kind, 'label': label, 'x': round(x, 1), 'y': round(y, 1)}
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


def serve(root, port, no_browser, model_paths):
    cfg = Config.load(root / 'configs' / 'default.json')
    loaded = {}
    for label, path in model_paths.items():
        if path and (Path(path) / 'metadata.json').exists():
            loaded[label] = Agent.load(path)
    sessions = {}

    def check_policy(policy):
        if policy not in ['fixed', 'random', 'greedy', *loaded]:
            raise ValueError('Policy không có model. Hãy huấn luyện hoặc chọn baseline.')
        agent = loaded[policy][0] if policy in loaded else None
        if agent:
            for key in ['area_m', 'uavs', 'users', 'uav_altitude_m', 'hap_altitude_m', 'radius_m', 'move_m', 'cloud_grid', 'user_grid']:
                if getattr(agent.cfg, key) != getattr(cfg, key):
                    raise ValueError('Model custom không khớp cấu hình giao diện. Dùng evaluate --config để chạy đúng.')
        return agent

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
                    return self.reply({'models': {k: v[1] for k, v in loaded.items()}, 'config': cfg.to_dict()})
                if route.path == '/api/results':
                    import csv
                    path = root / 'outputs' / 'evaluation_d3qn_500' / 'summary.csv'
                    if not path.exists():
                        path = root / 'outputs' / 'example_evaluation' / 'summary.csv'
                    return self.reply(list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else [])
                if route.path == '/api/simulate':
                    q = parse_qs(route.query)
                    policy = q.get('policy', ['dqn'])[0]
                    seed = int(q.get('seed', ['30000'])[0])
                    steps = int(q.get('steps', ['120'])[0])
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    agent = check_policy(policy)
                    current = Config(**cfg.to_dict())
                    current.steps = steps
                    summary, rows, frames = rollout(current, make_scenario(current, seed), policy, agent)
                    return self.reply({
                        'config': current.to_dict(),
                        'policy': policy,
                        'summary': summary,
                        'rows': rows,
                        'frames': frames,
                        'model': loaded[policy][1] if agent else None,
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
                    seed = int(payload.get('seed', 30000))
                    steps = int(payload.get('steps', 120))
                    if not 1 <= steps <= 300 or not 0 <= seed <= 2**32 - 1:
                        raise ValueError('steps cần 1-300; seed không âm, tối đa 2^32-1.')
                    check_policy(policy)
                    # Giới hạn bộ nhớ tối đa 16 phiên gần nhất
                    if len(sessions) >= 16:
                        sessions.pop(next(iter(sessions)))
                    sess = InteractiveSession(cfg, seed, steps, policy, loaded)
                    sessions[sess.id] = sess
                    return self.reply({
                        'session_id': sess.id,
                        'config': sess.cfg.to_dict(),
                        'policy': sess.policy,
                        'seed': sess.seed,
                        'step': sess.env.t,
                        'max_steps': sess.cfg.steps,
                        'done': False,
                        'rows': sess.rows,
                        'frames': sess.frames,
                        'events': sess.events,
                        'model': loaded[policy][1] if sess.agent else None,
                    })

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
                        check_policy(new_pol)
                        meta = sess.switch_policy(new_pol)
                        return self.reply({'session_id': sess.id, 'policy': sess.policy, 'model': meta})
                    x = float(payload['x'])
                    y = float(payload['y'])
                    radius_m = payload.get('radius_m')
                    intensity = payload.get('intensity')
                    fraction = payload.get('fraction', 0.45)
                    return self.reply(sess.apply_event(kind, x, y, radius_m=radius_m, intensity=intensity, fraction=fraction))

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
