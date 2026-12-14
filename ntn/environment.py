from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .physics import FSOModel, compute_building_occlusion, relay_fso_capacity, rf_rates, rf_spectral_efficiency, zeng_rotary_power_w


@dataclass
class Scenario:
    seed: int
    users: np.ndarray
    clouds: np.ndarray
    initial_uavs: np.ndarray
    preset: str = 'standard'
    priority_mask: object = None
    buildings: object = None
    landmarks: object = None
    scheduled_events: object = None


def _pick_initial_uavs(rng, cfg, anchors):
    pts = np.array(anchors, dtype=np.float64)
    if cfg.uavs <= len(pts):
        return pts[:cfg.uavs].copy()
    extra = rng.uniform(220.0, cfg.area_m - 220.0, (cfg.uavs - len(pts), 2))
    return np.vstack([pts, extra])


def _simulate_mobile_users(rng, cfg, users0, mobile_mask, drift_xy=None):
    users = np.empty((cfg.steps + 1, cfg.users, 2), dtype=np.float64)
    users[0] = users0
    mobile = np.flatnonzero(mobile_mask)
    speed = np.zeros(len(mobile))
    mean_dir = rng.uniform(0, 2 * np.pi, len(mobile))
    direction = mean_dir.copy()
    for t in range(cfg.steps):
        users[t + 1] = users[t]
        speed = np.maximum(0, 0.5 * speed + 0.5 * 0.67 + np.sqrt(0.75) * rng.normal(0, 1, len(mobile)))
        direction = 0.5 * direction + 0.5 * mean_dir + np.sqrt(0.75) * rng.normal(0, np.pi / 4, len(mobile))
        users[t + 1, mobile] += np.column_stack([speed * np.cos(direction), speed * np.sin(direction)])
        if drift_xy is not None:
            dx_step, dy_step = drift_xy(t, len(mobile))
            users[t + 1, mobile, 0] += dx_step
            users[t + 1, mobile, 1] += dy_step
        users[t + 1] = np.clip(users[t + 1], 0, cfg.area_m - 1)
    return users


def _make_cloud_strip(rng, cfg, cmin=None, cmax=None):
    g = cfg.cloud_grid
    lo = cfg.cloud_min if cmin is None else cmin
    hi = cfg.cloud_max if cmax is None else cmax
    strip = gaussian_filter(rng.uniform(0, 1, (g, 5 * g)), sigma=0.9, mode="wrap")
    strip = lo + (strip - strip.min()) / (strip.max() - strip.min() + 1e-12) * (hi - lo)
    yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    return np.stack([map_coordinates(strip, [yy, xx + t * cfg.cloud_speed_m / (cfg.area_m / g)], order=1, mode="grid-wrap")
                     for t in range(cfg.steps + 1)])


def make_scenario(cfg, seed, preset='standard'):
    preset = str(preset or 'standard')
    if preset == 'standard':
        rng = np.random.default_rng(seed)
        center = rng.uniform(350, cfg.area_m - 350, 2)
        users = np.empty((cfg.steps + 1, cfg.users, 2), dtype=np.float64)
        users[0] = np.clip(rng.normal(center, 300, (cfg.users, 2)), 0, cfg.area_m - 1)
        mobile = rng.choice(cfg.users, int(cfg.mobile_fraction * cfg.users), replace=False)
        speed = np.zeros(len(mobile))
        mean_dir = rng.uniform(0, 2 * np.pi, len(mobile))
        direction = mean_dir.copy()
        for t in range(cfg.steps):
            users[t + 1] = users[t]
            speed = np.maximum(0, 0.5 * speed + 0.5 * 0.67 + np.sqrt(0.75) * rng.normal(0, 1, len(mobile)))
            direction = 0.5 * direction + 0.5 * mean_dir + np.sqrt(0.75) * rng.normal(0, np.pi / 4, len(mobile))
            users[t + 1, mobile] += np.column_stack([speed * np.cos(direction), speed * np.sin(direction)])
            users[t + 1] = np.clip(users[t + 1], 0, cfg.area_m - 1)
        clouds = _make_cloud_strip(rng, cfg)
        initial = rng.uniform(150, cfg.area_m - 150, (cfg.uavs, 2))
        return Scenario(seed, users, clouds, initial)

    rng = np.random.default_rng(seed + {'disaster': 101, 'islands': 202, 'urban': 303}.get(preset, 404))
    n = cfg.users
    prio = np.zeros(n, dtype=bool)
    buildings = None
    landmarks = []
    scheduled_events = []

    if preset == 'disaster':
        # 2 vùng ngập/cô lập (85% dân) + 15% điểm cứu hộ SOS ưu tiên cao
        n_sos = max(2, int(round(0.15 * n)))
        n_w = (n - n_sos) // 2
        n_e = n - n_sos - n_w
        n_s1 = n_sos // 2
        n_s2 = n_sos - n_s1
        pts_w = rng.normal([480.0, 820.0], 165.0, (n_w, 2))
        pts_e = rng.normal([980.0, 620.0], 165.0, (n_e, 2))
        pts_s1 = rng.normal([520.0, 840.0], 85.0, (n_s1, 2))
        pts_s2 = rng.normal([960.0, 640.0], 85.0, (n_s2, 2))
        users0 = np.clip(np.vstack([pts_w, pts_e, pts_s1, pts_s2]), 0, cfg.area_m - 1)
        prio[n_w + n_e:] = True
        mob_mask = np.zeros(n, dtype=bool)
        mob_idx = rng.choice(n, max(1, int(round(cfg.mobile_fraction * n))), replace=False)
        mob_mask[mob_idx] = True
        users = _simulate_mobile_users(rng, cfg, users0, mob_mask)
        clouds = _make_cloud_strip(rng, cfg, cmin=min(cfg.cloud_max, cfg.cloud_min + 0.1 * (cfg.cloud_max - cfg.cloud_min)), cmax=cfg.cloud_max)
        initial = _pick_initial_uavs(rng, cfg, [[420.0, 420.0], [1060.0, 440.0], [740.0, 1080.0], [360.0, 980.0], [1120.0, 960.0]])
        landmarks = [
            {'kind': 'bts_down', 'x': 520.0, 'y': 840.0, 'label': 'BTS 1 HỎNG'},
            {'kind': 'bts_down', 'x': 960.0, 'y': 640.0, 'label': 'BTS 2 HỎNG'},
        ]
        scheduled_events = [
            {'step': min(16, max(2, cfg.steps // 4)), 'kind': 'cloud_storm', 'x': 520.0, 'y': 840.0,
             'radius_m': 380.0, 'intensity': cfg.cloud_max, 'note': 'Bão mây dày ập vào khu cứu hộ Tây'},
            {'step': min(45, max(4, cfg.steps // 2)), 'kind': 'toggle_uav', 'uav_idx': 0,
             'alive': False, 'note': 'Mất UAV 1 giữa bão (2 UAV còn lại tự bù phủ)'},
        ]
    elif preset == 'islands':
        # 3 cụm đảo/bản làng phân tán + 12% điểm SOS chia đều 3 đảo
        centers = [[360.0, 430.0], [1130.0, 460.0], [750.0, 1130.0]]
        n_sos = max(3, int(round(0.12 * n)))
        per_reg = [(n - n_sos) // 3, (n - n_sos) // 3, n - n_sos - 2 * ((n - n_sos) // 3)]
        per_sos = [n_sos // 3, n_sos // 3, n_sos - 2 * (n_sos // 3)]
        reg_chunks, sos_chunks = [], []
        for idx_c, ctr in enumerate(centers):
            reg_chunks.append(rng.normal(ctr, 130.0, (per_reg[idx_c], 2)))
            sos_chunks.append(rng.normal(ctr, 65.0, (per_sos[idx_c], 2)))
        users0 = np.clip(np.vstack(reg_chunks + sos_chunks), 0, cfg.area_m - 1)
        prio[sum(per_reg):] = True
        mob_mask = np.zeros(n, dtype=bool)
        mob_idx = rng.choice(n, max(1, int(round(0.15 * n))), replace=False)
        mob_mask[mob_idx] = True
        users = _simulate_mobile_users(rng, cfg, users0, mob_mask)
        clouds = _make_cloud_strip(rng, cfg)
        initial = rng.uniform(220, cfg.area_m - 220, (cfg.uavs, 2))
        landmarks = [
            {'kind': 'island', 'x': 360.0, 'y': 430.0, 'r': 250.0, 'label': 'Đảo Tây'},
            {'kind': 'island', 'x': 1130.0, 'y': 460.0, 'r': 250.0, 'label': 'Đảo Đông'},
            {'kind': 'island', 'x': 750.0, 'y': 1130.0, 'r': 250.0, 'label': 'Đảo Bắc'},
        ]
        scheduled_events = [
            {'step': min(24, max(3, cfg.steps // 3)), 'kind': 'cloud_storm', 'x': 750.0, 'y': 1130.0,
             'radius_m': 380.0, 'intensity': cfg.cloud_max, 'note': 'Mây biển dày che Đảo Bắc'},
        ]
    elif preset == 'urban':
        # Đô thị có 6 tòa nhà 3D che LoS + đám đông sự kiện/di tản dịch chuyển Đông-Bắc + 12% điểm SOS y tế
        n_sos = max(2, int(round(0.12 * n)))
        pts_reg = rng.normal([540.0, 620.0], 215.0, (n - n_sos, 2))
        pts_sos = rng.normal([620.0, 690.0], 110.0, (n_sos, 2))
        users0 = np.clip(np.vstack([pts_reg, pts_sos]), 0, cfg.area_m - 1)
        prio[n - n_sos:] = True
        mob_mask = np.zeros(n, dtype=bool)
        mob_idx = rng.choice(n, max(1, int(round(0.60 * n))), replace=False)
        mob_mask[mob_idx] = True
        def _crowd_wave(t, m_cnt):
            if 18 <= t <= 84:
                return np.full(m_cnt, 4.4), np.full(m_cnt, 3.1)
            return np.zeros(m_cnt), np.zeros(m_cnt)
        users = _simulate_mobile_users(rng, cfg, users0, mob_mask, drift_xy=_crowd_wave)
        clouds = _make_cloud_strip(rng, cfg)
        initial = _pick_initial_uavs(rng, cfg, [[360.0, 380.0], [1100.0, 420.0], [680.0, 1120.0], [340.0, 1020.0], [1120.0, 1020.0]])
        buildings = [
            {'x': 460.0, 'y': 720.0, 'w': 120.0, 'd': 100.0, 'h': 110.0, 'label': 'Tháp A · 110m'},
            {'x': 650.0, 'y': 540.0, 'w': 130.0, 'd': 110.0, 'h': 95.0, 'label': 'Tháp B · 95m'},
            {'x': 740.0, 'y': 790.0, 'w': 115.0, 'd': 125.0, 'h': 125.0, 'label': 'Tháp C · 125m'},
            {'x': 920.0, 'y': 660.0, 'w': 130.0, 'd': 100.0, 'h': 90.0, 'label': 'Khu D · 90m'},
            {'x': 880.0, 'y': 920.0, 'w': 120.0, 'd': 115.0, 'h': 105.0, 'label': 'Tháp E · 105m'},
            {'x': 560.0, 'y': 940.0, 'w': 110.0, 'd': 95.0, 'h': 80.0, 'label': 'Khu F · 80m'},
        ]
        landmarks = [
            {'kind': 'evac_zone', 'x': 540.0, 'y': 620.0, 'tx': 960.0, 'ty': 910.0, 'label': 'Dòng di chuyển sự kiện'},
        ]
        scheduled_events = [
            {'step': min(26, max(3, cfg.steps // 3)), 'kind': 'cloud_storm', 'x': 740.0, 'y': 790.0,
             'radius_m': 360.0, 'intensity': cfg.cloud_max, 'note': 'Mây dày che khu trung tâm đô thị'},
        ]
    else:
        raise ValueError(f"Kịch bản bối cảnh không hợp lệ: {preset}")

    return Scenario(seed, users, clouds, initial, preset=preset, priority_mask=prio,
                    buildings=buildings, landmarks=landmarks, scheduled_events=scheduled_events)


class Environment:
    ACTIONS = np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
    ACTIONS_3D_XY = np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0],[0,0],[0,0]],dtype=np.float64)
    ACTIONS_3D_Z = np.array([0.0,0.0,0.0,0.0,0.0,1.0,-1.0],dtype=np.float64)
    FLEX_MAX_PEERS = 4
    def __init__(self,cfg,observe_cloud=True):
        self.cfg = cfg.validate()
        self.observe_cloud = observe_cloud
        self.fso = FSOModel(cfg)
        self.obs_dim = 2*cfg.uavs+cfg.user_grid**2+cfg.cloud_grid**2
        self.obs_3d_dim = self.obs_dim+4*cfg.uavs
        self.central_obs_dim = 6+(cfg.uavs-1)*5+2+6+6+cfg.user_grid**2+cfg.cloud_grid**2+cfg.uavs
        self.flex_obs_dim = 6+self.FLEX_MAX_PEERS*5+3+2+6+6+cfg.user_grid**2+cfg.cloud_grid**2
        self.global_state_dim = 7*cfg.uavs+cfg.user_grid**2+cfg.cloud_grid**2+4
        cell_u = cfg.area_m/cfg.user_grid
        centers_u = (np.arange(cfg.user_grid)+0.5)*cell_u
        self._u_gy,self._u_gx = np.meshgrid(centers_u,centers_u,indexing='ij')
        self.hap = np.array([[cfg.area_m/2,cfg.area_m/2,cfg.hap_altitude_m]])
        self.uav_z = np.full(cfg.uavs,cfg.uav_altitude_m,dtype=np.float64)
        self.alive_mask = np.ones(cfg.uavs,dtype=bool)
        self.battery_kj = np.full(cfg.uavs,cfg.battery_max_kj,dtype=np.float64)
        self.battery_depleted = np.zeros(cfg.uavs,dtype=bool)
        self.user_outage_streak = np.zeros(cfg.users,dtype=np.int32)
        self.scenario = None
        self.t = 0

    def reset(self,scenario):
        if scenario.users.shape != (self.cfg.steps+1,self.cfg.users,2):
            raise ValueError("Scenario không khớp cấu hình.")
        c = self.cfg
        self.scenario,self.t = scenario,0
        self.uav_xy = scenario.initial_uavs.copy()
        self.uav_z = np.full(c.uavs,c.uav_altitude_m,dtype=np.float64)
        self.alive_mask = np.ones(c.uavs,dtype=bool)
        self.battery_kj = np.full(c.uavs,c.battery_max_kj,dtype=np.float64)
        self.battery_depleted = np.zeros(c.uavs,dtype=bool)
        self.user_outage_streak = np.zeros(c.users,dtype=np.int32)
        if c.channel_v2:
            self.hap_se = rf_spectral_efficiency(
                scenario.users.reshape(-1,2), self.hap, use_sinr=False,
                carrier_freq_hz=c.carrier_freq_hz, rf_bandwidth_hz=c.hap_bandwidth_hz,
                beamwidth_deg=c.beamwidth_deg, noise_figure_db=c.noise_figure_db,
                hap_gain_dbi=c.hap_gain_dbi,
            ).reshape(c.steps+1, c.users)
            self.hap_rates = (c.hap_bandwidth_hz / c.users) * self.hap_se
        else:
            self.hap_se = None
            self.hap_rates = rf_rates(
                scenario.users.reshape(-1,2), self.hap, c.users,
                realistic_channel=c.realistic_channel,
                beamwidth_deg=c.beamwidth_deg,
                noise_figure_db=c.noise_figure_db,
            ).reshape(c.steps+1, c.users)
        self.info = self.measure(self.uav_xy,0,self.uav_z,self.alive_mask)
        return self.observation()

    def set_uav_alive(self,uav_idx,alive=False):
        idx = int(uav_idx)
        if not 0 <= idx < self.cfg.uavs:
            raise ValueError(f"Chỉ số UAV không hợp lệ: {uav_idx}")
        self.alive_mask[idx] = bool(alive)
        if self.scenario is not None:
            prev_energy = self.info.get('energy_kj',0.0)
            prev_dist = self.info.get('distance_m',np.zeros(self.cfg.uavs,dtype=np.float64))
            self.info = self.measure(self.uav_xy,self.t,self.uav_z,self.alive_mask,battery_kj=self.battery_kj,prev_outage_streak=self.user_outage_streak)
            self.info['distance_m'] = prev_dist
            self.info['energy_kj'] = prev_energy
            if prev_energy > 0:
                if self.cfg.channel_v2:
                    self.info['ee_mbpj'] = float((self.info['network_gbps']*1000.0)/(prev_energy*1000.0+1e-9))
                else:
                    self.info['ee_mbpj'] = float((self.info['ruav'].sum()/1e6)/(prev_energy*1000.0+1e-9))

    def spawn_uav(self,x,y,z=None,max_uavs=5):
        """Bổ sung 1 UAV cứu viện vào đội bay đang hoạt động (tối đa max_uavs)."""
        c = self.cfg
        if c.uavs >= int(max_uavs):
            raise ValueError(f"Đã đạt tối đa {max_uavs} UAV trong đội bay.")
        nx = float(np.clip(x,0.0,c.area_m-1.0))
        ny = float(np.clip(y,0.0,c.area_m-1.0))
        nz_val = c.uav_altitude_m if z is None else float(z)
        nz = float(np.clip(nz_val,c.uav_alt_min_m,c.uav_alt_max_m))
        self.uav_xy = np.vstack([self.uav_xy,[[nx,ny]]])
        self.uav_z = np.append(self.uav_z,nz)
        self.alive_mask = np.append(self.alive_mask,True)
        self.battery_kj = np.append(self.battery_kj,c.battery_max_kj)
        self.battery_depleted = np.append(self.battery_depleted,False)
        c.uavs += 1
        self.obs_dim = 2*c.uavs+c.user_grid**2+c.cloud_grid**2
        self.obs_3d_dim = self.obs_dim+4*c.uavs
        self.central_obs_dim = 6+(c.uavs-1)*5+2+6+6+c.user_grid**2+c.cloud_grid**2+c.uavs
        self.global_state_dim = 7*c.uavs+c.user_grid**2+c.cloud_grid**2+4
        if self.scenario is not None:
            prev_energy = self.info.get('energy_kj',0.0)
            prev_dist = np.append(self.info.get('distance_m',np.zeros(c.uavs-1,dtype=np.float64)),0.0)
            self.info = self.measure(self.uav_xy,self.t,self.uav_z,self.alive_mask,battery_kj=self.battery_kj,prev_outage_streak=self.user_outage_streak)
            self.info['distance_m'] = prev_dist
            self.info['energy_kj'] = prev_energy
            if prev_energy > 0:
                if c.channel_v2:
                    self.info['ee_mbpj'] = float((self.info['network_gbps']*1000.0)/(prev_energy*1000.0+1e-9))
                else:
                    self.info['ee_mbpj'] = float((self.info['ruav'].sum()/1e6)/(prev_energy*1000.0+1e-9))
        return c.uavs - 1

    def cloud_at(self,xy,t):
        cell = self.cfg.area_m/self.cfg.cloud_grid
        ij = np.floor(xy/cell).astype(int).clip(0,self.cfg.cloud_grid-1)
        return self.scenario.clouds[t,ij[:,1],ij[:,0]]

    def move_3d(self,xy,z,actions):
        c = self.cfg
        arr = np.asarray(actions)
        xy = np.asarray(xy,dtype=np.float64)
        z_cur = np.full(c.uavs,c.uav_altitude_m,dtype=np.float64) if z is None else np.asarray(z,dtype=np.float64)
        if arr.ndim == 1 and np.issubdtype(arr.dtype,np.integer):
            max_act = 6 if c.enable_3d else 4
            if arr.shape != (c.uavs,) or (arr<0).any() or (arr>max_act).any():
                raise ValueError(f"Mỗi UAV phải có một action nguyên trong [0,{max_act}].")
            dxy = self.ACTIONS_3D_XY[arr]*c.move_m
            dz = self.ACTIONS_3D_Z[arr]*c.move_z_m if c.enable_3d else np.zeros(c.uavs,dtype=np.float64)
        elif arr.ndim == 2 and arr.shape[0] == c.uavs and arr.shape[1] in (2,3):
            raw = np.clip(arr.astype(np.float64),-1.0,1.0)
            xy_vec = raw[:,:2]
            norms = np.linalg.norm(xy_vec,axis=1,keepdims=True)
            xy_vec = np.where(norms>1.0,xy_vec/np.maximum(norms,1e-12),xy_vec)
            dxy = xy_vec*c.move_m
            dz = raw[:,2]*c.move_z_m if (arr.shape[1]==3 and c.enable_3d) else np.zeros(c.uavs,dtype=np.float64)
        else:
            raise ValueError("Action phải là mảng nguyên (uavs,) trong [0,4] hoặc liên tục (uavs, 2/3).")
        eff_alive = self.alive_mask & (~self.battery_depleted) if c.zeng_energy else self.alive_mask
        dxy = np.where(eff_alive[:,None],dxy,0.0)
        dz = np.where(eff_alive,dz,0.0)
        new_xy = np.clip(xy+dxy,0.0,c.area_m-1.0)
        new_z = np.clip(z_cur+dz,c.uav_alt_min_m,c.uav_alt_max_m)
        return new_xy,new_z

    def move(self,xy,actions):
        return self.move_3d(xy,None,actions)[0]

    def uav_radii(self,z=None):
        c=self.cfg
        if not c.enable_3d:
            return np.full(c.uavs,c.radius_m,dtype=np.float64)
        z_cur=self.uav_z if z is None else np.asarray(z,dtype=np.float64)
        if c.realistic_channel:
            return z_cur*np.tan(np.radians(0.5*c.beamwidth_deg))
        # Bán kính vùng phủ 3D phụ thuộc độ cao: thu hẹp ở 150 m (210 m) để đánh đổi SNR/coverage, mở rộng tới 295 m ở 400 m
        return c.radius_m*np.clip(0.84+0.16*(z_cur-150.0)/100.0,0.84,1.18)

    def measure(self,xy,t,z=None,alive_mask=None,battery_kj=None,prev_outage_streak=None):
        c = self.cfg
        if c.channel_v2:
            return self._measure_v2(xy,t,z=z,alive_mask=alive_mask,battery_kj=battery_kj,prev_outage_streak=prev_outage_streak)
        user_xy = self.scenario.users[t]
        z_cur = self.uav_z if z is None else np.asarray(z,dtype=np.float64)
        alive = self.alive_mask if alive_mask is None else np.asarray(alive_mask,dtype=bool)
        radii = self.uav_radii(z_cur)
        node = np.column_stack([xy,z_cur])
        buildings = getattr(self.scenario, 'buildings', None)
        blocked = compute_building_occlusion(user_xy, node, buildings) if buildings else None
        rates = rf_rates(user_xy,node,c.users,use_sinr=c.use_sinr,interference_factor=c.interference_factor,
                         active_mask=alive,beam_radius_m=radii,blocked_mask=blocked,
                         realistic_channel=c.realistic_channel,beamwidth_deg=c.beamwidth_deg,noise_figure_db=c.noise_figure_db)
        direct_cfso = self.fso.capacity(xy,self.cloud_at(xy,t),uav_z=z_cur if c.enable_3d else None)
        direct_cfso = np.where(alive,direct_cfso,0.0)
        effective_cfso = direct_cfso.copy()
        user_rate = self.hap_rates[t].copy()
        valid = (np.linalg.norm(user_xy[:,None,:]-xy[None,:,:],axis=2)<=radii[None,:])&(rates>user_rate[:,None])&alive[None,:]

        # Chuyển tiếp ngang UAV-UAV Relay khi một UAV bị mây che thiếu backhaul FSO
        relay_links = []
        delta = np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
        if c.enable_relay and int(alive.sum()) >= 2:
            pot_rf = np.zeros(c.uavs,dtype=np.float64)
            for n in range(c.users):
                cands = np.flatnonzero(valid[n])
                if len(cands):
                    best_u = cands[int(np.argmax(rates[n,cands]))]
                    pot_rf[best_u] += rates[n,best_u]
            deficit = np.maximum(0.0,pot_rf-direct_cfso)*alive
            surplus = np.maximum(0.0,direct_cfso-pot_rf)*alive
            for i in np.argsort(-deficit):
                if not alive[i] or deficit[i] <= 0.05e9:
                    continue
                while deficit[i] > 0.05e9:
                    best_j = -1
                    best_avail = 0.0
                    for j in range(c.uavs):
                        if j == i or not alive[j] or surplus[j] <= 0.05e9:
                            continue
                        dist_ij = float(delta[i,j])
                        if dist_ij <= c.relay_range_m and surplus[j] > best_avail:
                            best_avail = float(surplus[j])
                            best_j = j
                    if best_j < 0:
                        break
                    dist_ij = float(delta[i,best_j])
                    if c.realistic_channel:
                        link_cap = relay_fso_capacity(dist_ij, c.relay_capacity_bps)
                    else:
                        link_cap = c.relay_capacity_bps*float(np.clip(1.15-0.55*(dist_ij/max(c.relay_range_m,1.0)),0.35,1.0))
                    transfer = min(float(deficit[i]),float(surplus[best_j]),link_cap)
                    if transfer <= 0.05e9:
                        break
                    effective_cfso[i] += transfer
                    effective_cfso[best_j] -= transfer
                    surplus[best_j] -= transfer
                    deficit[i] -= transfer
                    relay_links.append({'from':int(best_j),'to':int(i),'gbps':round(float(transfer/1e9),3),'dist_m':round(dist_ij,1)})

        capacity = effective_cfso
        remaining = capacity.copy()
        alpha = np.zeros((c.users,c.uavs),dtype=bool)
        assigned = np.full(c.users,-1,dtype=int)
        prio = getattr(self.scenario,'priority_mask',None)
        if prio is not None:
            prio_arr = np.asarray(prio,dtype=bool)
            user_order = np.concatenate([np.flatnonzero(prio_arr),np.flatnonzero(~prio_arr)])
        else:
            prio_arr = None
            user_order = range(c.users)
        # Thứ tự user trong từng nhóm giữ greedy association theo RF tốt nhất còn đủ backhaul.
        for n in user_order:
            candidates = np.flatnonzero(valid[n])
            for i in candidates[np.argsort(rates[n,candidates])[::-1]]:
                if remaining[i]>=rates[n,i]:
                    remaining[i]-=rates[n,i]
                    alpha[n,i]=True
                    assigned[n]=i
                    user_rate[n]=rates[n,i]
                    break
        ruav = (rates*alpha).sum(axis=0)
        pair_sum = radii[:,None]+radii[None,:]
        alive_pairs = alive[:,None]&alive[None,:]&(~np.eye(c.uavs,dtype=bool))
        overlaps = (delta<pair_sum)&alive_pairs
        if c.smooth_overlap:
            pen = np.clip(1.0-delta/np.maximum(pair_sum,1.0),0.0,1.0)*alive_pairs
            overlap_cost = (pen**2+0.3*pen).sum(axis=1)*c.overlap_penalty
        else:
            overlap_cost = overlaps.sum(axis=1)*c.overlap_penalty
        th = c.rate_threshold_bps
        n_alive = max(1,int(alive.sum()))
        r_global = np.sqrt(ruav[alive].sum()*capacity[alive].sum()/(n_alive*th)**2)-float(not np.all(ruav[alive]>th))
        r_local = np.where(alive,np.sqrt((ruav/th)*(capacity/th))-overlap_cost-(ruav<=th),0.0)
        reward = np.where(alive,c.reward_global_weight*r_global+(1-c.reward_global_weight)*r_local,0.0)
        if prio_arr is not None and prio_arr.any():
            sos_total = int(prio_arr.sum())
            sos_uav = int((alpha.any(axis=1)&prio_arr).sum())
            sos_cov_pct = float(100.0*sos_uav/sos_total)
        else:
            sos_total = sos_uav = 0
            sos_cov_pct = 0.0
        return {"reward":reward,"ruav":ruav,"cfso":capacity,"direct_cfso":direct_cfso,"relay_links":relay_links,
                "relay_gbps":float(sum(r['gbps'] for r in relay_links)),
                "sos_total":sos_total,"sos_uav":sos_uav,"sos_cov_pct":sos_cov_pct,
                "blocked_links":int(blocked.sum()) if blocked is not None else 0,
                "alpha":alpha,"assigned":assigned,
                "user_rates":user_rate,"uav_users":int(alpha.sum()),"hap_users":int((assigned<0).sum()),
                "uav_gbps":float(ruav.sum()/1e9),"network_gbps":float(user_rate.sum()/1e9),
                "backhaul_gbps":float(capacity.sum()/1e9),"overlap_pairs":int(overlaps.sum()/2),
                "overlap_cost":overlap_cost,"uav_z":z_cur.copy(),"uav_radii":radii.copy(),"alive_mask":alive.copy(),
                "jain":float(user_rate.sum()**2/(c.users*np.square(user_rate).sum()+1e-12)),
                "threshold_uavs":int((ruav[alive]>th).sum()),
                "energy_kj":0.0,"ee_mbpj":0.0}

    def _measure_v2(self,xy,t,z=None,alive_mask=None,battery_kj=None,prev_outage_streak=None):
        c=self.cfg
        user_xy=self.scenario.users[t]
        z_cur=self.uav_z if z is None else np.asarray(z,dtype=np.float64)
        alive=self.alive_mask if alive_mask is None else np.asarray(alive_mask,dtype=bool)
        batt=self.battery_kj if battery_kj is None else np.asarray(battery_kj,dtype=np.float64)
        eff_alive=alive&(batt>c.battery_min_kj) if c.zeng_energy else alive.copy()
        radii=self.uav_radii(z_cur)
        node=np.column_stack([xy,z_cur])
        buildings=getattr(self.scenario,'buildings',None)
        blocked=compute_building_occlusion(user_xy,node,buildings) if buildings else None

        se_uav=rf_spectral_efficiency(
            user_xy,node,use_sinr=c.use_sinr,interference_factor=c.interference_factor,
            active_mask=eff_alive,blocked_mask=blocked,carrier_freq_hz=c.carrier_freq_hz,
            rf_bandwidth_hz=c.rf_bandwidth_hz,beamwidth_deg=c.beamwidth_deg,
            noise_figure_db=c.noise_figure_db,hap_gain_dbi=c.hap_gain_dbi,
        )
        se_hap=self.hap_se[t]
        direct_cfso=self.fso.capacity(xy,self.cloud_at(xy,t),uav_z=z_cur if c.enable_3d else None)
        direct_cfso=np.where(eff_alive,direct_cfso,0.0)
        effective_cfso=direct_cfso.copy()

        d_horiz=np.linalg.norm(user_xy[:,None,:]-xy[None,:,:],axis=2)
        valid=(d_horiz<=radii[None,:])&(se_uav>se_hap[:,None])&eff_alive[None,:]

        prio=getattr(self.scenario,'priority_mask',None)
        prio_arr=np.asarray(prio,dtype=bool) if prio is not None else np.zeros(c.users,dtype=bool)
        w_u=np.where(prio_arr,c.sos_bw_weight,1.0)
        b_cap=w_u*c.ue_max_bw_hz

        assigned=np.full(c.users,-1,dtype=int)
        for n in range(c.users):
            cands=np.flatnonzero(valid[n])
            if len(cands):
                assigned[n]=int(cands[int(np.argmax(se_uav[n,cands]))])

        req_rates=np.zeros(c.users,dtype=np.float64)
        pot_rf=np.zeros(c.uavs,dtype=np.float64)
        for i in range(c.uavs):
            idx=np.flatnonzero(assigned==i)
            if len(idx):
                w_tot=float(w_u[idx].sum())
                b_alloc=np.minimum(b_cap[idx],c.rf_bandwidth_hz*(w_u[idx]/(w_tot+1e-12)))
                req_i=b_alloc*se_uav[idx,i]
                req_rates[idx]=req_i
                pot_rf[i]=float(req_i.sum())

        relay_links=[]
        delta=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
        if c.enable_relay and int(eff_alive.sum())>=2:
            deficit=np.maximum(0.0,pot_rf-direct_cfso)*eff_alive
            surplus=np.maximum(0.0,direct_cfso-pot_rf)*eff_alive
            for i in np.argsort(-deficit):
                if not eff_alive[i] or deficit[i]<=0.05e9:
                    continue
                while deficit[i]>0.05e9:
                    best_j=-1;best_avail=0.0
                    for j in range(c.uavs):
                        if j==i or not eff_alive[j] or surplus[j]<=0.05e9:
                            continue
                        dist_ij=float(delta[i,j])
                        if dist_ij<=c.relay_range_m and surplus[j]>best_avail:
                            best_avail=float(surplus[j]);best_j=j
                    if best_j<0:
                        break
                    dist_ij=float(delta[i,best_j])
                    link_cap=relay_fso_capacity(dist_ij,c.relay_capacity_bps,pointing_error=c.relay_pointing_error)
                    transfer=min(float(deficit[i]),float(surplus[best_j]),link_cap)
                    if transfer<=0.05e9:
                        break
                    effective_cfso[i]+=transfer
                    effective_cfso[best_j]-=transfer
                    surplus[best_j]-=transfer
                    deficit[i]-=transfer
                    relay_links.append({'from':int(best_j),'to':int(i),'gbps':round(float(transfer/1e9),3),'dist_m':round(dist_ij,1)})

        capacity=effective_cfso
        alpha=np.zeros((c.users,c.uavs),dtype=bool)
        user_rate=np.zeros(c.users,dtype=np.float64)
        hap_est=(c.hap_bandwidth_hz/max(1,c.users))*se_hap
        for i in range(c.uavs):
            idx=np.flatnonzero(assigned==i)
            if not len(idx):
                continue
            cap_i=float(capacity[i])
            req_i=float(req_rates[idx].sum())
            if req_i<=cap_i+1e-9:
                deliv=req_rates[idx].copy()
            else:
                sos_sub=idx[prio_arr[idx]]
                reg_sub=idx[~prio_arr[idx]]
                deliv=np.zeros(len(idx),dtype=np.float64)
                is_sos_sub=prio_arr[idx]
                rem_cap=cap_i
                if len(sos_sub):
                    sos_req=float(req_rates[sos_sub].sum())
                    scale_s=min(1.0,rem_cap/(sos_req+1e-12))
                    deliv[is_sos_sub]=req_rates[sos_sub]*scale_s
                    rem_cap=max(0.0,rem_cap-float(deliv[is_sos_sub].sum()))
                if len(reg_sub) and rem_cap>0.0:
                    reg_req=float(req_rates[reg_sub].sum())
                    scale_r=min(1.0,rem_cap/(reg_req+1e-12))
                    deliv[~is_sos_sub]=req_rates[reg_sub]*scale_r
            # Giữ user ở UAV nếu đạt ít nhất mức fallback danh định của HAP; ngược lại offload sang HAP.
            keep=deliv>=np.minimum(hap_est[idx],c.user_qos_bps*0.25)
            for local_k,u_idx in enumerate(idx):
                if keep[local_k] and deliv[local_k]>0.0:
                    alpha[u_idx,i]=True
                    user_rate[u_idx]=deliv[local_k]
                else:
                    assigned[u_idx]=-1

        hap_idx=np.flatnonzero(assigned<0)
        if len(hap_idx):
            w_h=float(w_u[hap_idx].sum())
            b_hap=np.minimum(b_cap[hap_idx],c.hap_bandwidth_hz*(w_u[hap_idx]/(w_h+1e-12)))
            user_rate[hap_idx]=b_hap*se_hap[hap_idx]

        ruav=(user_rate[:,None]*alpha).sum(axis=0)
        qos_ok=user_rate>=c.user_qos_bps
        streak_in=self.user_outage_streak if prev_outage_streak is None else np.asarray(prev_outage_streak,dtype=np.int32)
        next_streak=np.where(qos_ok,0,streak_in+1)
        prolonged_mask=next_streak>=int(c.prolonged_outage_steps)

        alive_pairs=eff_alive[:,None]&eff_alive[None,:]&(~np.eye(c.uavs,dtype=bool))
        coll_pairs=(delta<c.collision_dist_m)&alive_pairs
        coll_pen=np.clip(1.0-delta/max(c.collision_dist_m,1.0),0.0,1.0)*alive_pairs
        overlap_cost=2.0*(coll_pen**2).sum(axis=1)

        n_alive=max(1,int(eff_alive.sum()))
        w_sum=float(w_u.sum())
        r_global=(
            float((w_u*user_rate).sum()/(n_alive*0.8e9))
            +1.5*float((w_u*qos_ok).sum()/(w_sum+1e-12))
            -0.5*float((w_u*prolonged_mask).sum()/(w_sum+1e-12))
        )
        r_local=np.zeros(c.uavs,dtype=np.float64)
        for i in range(c.uavs):
            if not eff_alive[i]:
                continue
            u_mask_i=(assigned==i)
            r_local[i]=(
                float((w_u[u_mask_i]*user_rate[u_mask_i]).sum()/0.8e9)
                +1.5*float((w_u[u_mask_i]*qos_ok[u_mask_i]).sum()/((w_sum/n_alive)+1e-12))
                -float(overlap_cost[i])
            )
        batt_pen=np.where(c.zeng_energy&alive&(batt<=c.battery_min_kj),3.0,0.0)
        reward=np.where(alive,c.reward_global_weight*r_global+(1.0-c.reward_global_weight)*r_local-batt_pen,0.0)

        if prio_arr.any():
            sos_total=int(prio_arr.sum())
            sos_uav=int((alpha.any(axis=1)&prio_arr).sum())
            sos_cov_pct=float(100.0*sos_uav/sos_total)
            sos_qos_pct=float(100.0*qos_ok[prio_arr].mean())
        else:
            sos_total=sos_uav=0
            sos_cov_pct=0.0
            sos_qos_pct=0.0
        th=c.rate_threshold_bps
        return {
            "reward":reward,"ruav":ruav,"cfso":capacity,"direct_cfso":direct_cfso,"relay_links":relay_links,
            "relay_gbps":float(sum(r['gbps'] for r in relay_links)),
            "sos_total":sos_total,"sos_uav":sos_uav,"sos_cov_pct":sos_cov_pct,"sos_qos_pct":sos_qos_pct,
            "blocked_links":int(blocked.sum()) if blocked is not None else 0,
            "alpha":alpha,"assigned":assigned,"user_rates":user_rate,
            "user_qos_ok":qos_ok,"user_qos_pct":float(100.0*qos_ok.mean()),
            "uav_users":int(alpha.sum()),"hap_users":int((assigned<0).sum()),
            "uav_gbps":float(ruav.sum()/1e9),"network_gbps":float(user_rate.sum()/1e9),
            "backhaul_gbps":float(capacity.sum()/1e9),
            "overlap_pairs":int(coll_pairs.sum()//2),"collision_pairs":int(coll_pairs.sum()//2),
            "overlap_cost":overlap_cost,"uav_z":z_cur.copy(),"uav_radii":radii.copy(),"alive_mask":alive.copy(),
            "eff_alive_mask":eff_alive.copy(),"battery_kj":batt.copy(),
            "battery_depleted":(alive&(batt<=c.battery_min_kj)).copy(),
            "min_battery_kj":float(batt[alive].min()) if alive.any() else 0.0,
            "uav_power_w":np.zeros(c.uavs,dtype=np.float64),
            "jain":float(user_rate.sum()**2/(c.users*np.square(user_rate).sum()+1e-12)),
            "threshold_uavs":int((ruav[eff_alive]>th).sum()) if eff_alive.any() else 0,
            "energy_kj":0.0,"ee_mbpj":0.0,
        }

    def _user_weights(self):
        c=self.cfg
        prio=getattr(self.scenario,'priority_mask',None)
        if not c.channel_v2 or prio is None:
            return None
        return np.where(np.asarray(prio,dtype=bool),c.sos_bw_weight,1.0)

    def observation(self):
        c=self.cfg
        w_u=self._user_weights()
        c_div=c.cloud_max if c.channel_v2 else 7.5
        obs=[]
        for i in range(c.uavs):
            order=[i]+[j for j in range(c.uavs) if j!=i]
            # Như source: user do UAV i hoặc HAP phục vụ có mặt trong heatmap.
            mask=(self.info['assigned']==i)|(self.info['assigned']<0)
            weights=w_u[mask] if w_u is not None else None
            heat,_,_=np.histogram2d(self.scenario.users[self.t,mask,1],self.scenario.users[self.t,mask,0],
                                  bins=c.user_grid,range=[[0,c.area_m],[0,c.area_m]],weights=weights)
            heat/=(float(w_u.sum()) if w_u is not None else c.users)
            cloud = self.scenario.clouds[self.t]/c_div if self.observe_cloud else np.zeros((c.cloud_grid,c.cloud_grid))
            obs.append(np.concatenate([self.uav_xy[order].ravel()/c.area_m,heat.ravel(),cloud.ravel()]))
        return np.asarray(obs,dtype=np.float32)

    def observation_3d(self):
        c=self.cfg
        alt_span=max(1.0,c.uav_alt_max_m-c.uav_alt_min_m)
        z_norm=(self.uav_z-c.uav_alt_min_m)/alt_span
        eff_alive=(self.alive_mask&(~self.battery_depleted)) if c.zeng_energy else self.alive_mask
        alive_f=eff_alive.astype(np.float64)
        th=c.rate_threshold_bps
        ruav_n=np.clip(self.info['ruav']/th,0.0,2.0)-1.0
        cfso_n=np.clip(self.info['cfso']/th,0.0,2.0)-1.0
        w_u=self._user_weights()
        c_div=c.cloud_max if c.channel_v2 else 7.5
        obs=[]
        for i in range(c.uavs):
            order=[i]+[j for j in range(c.uavs) if j!=i]
            mask=(self.info['assigned']==i)|(self.info['assigned']<0)
            weights=w_u[mask] if w_u is not None else None
            heat,_,_=np.histogram2d(self.scenario.users[self.t,mask,1],self.scenario.users[self.t,mask,0],
                                  bins=c.user_grid,range=[[0,c.area_m],[0,c.area_m]],weights=weights)
            heat/=(float(w_u.sum()) if w_u is not None else c.users)
            cloud = self.scenario.clouds[self.t]/c_div if self.observe_cloud else np.zeros((c.cloud_grid,c.cloud_grid))
            obs.append(np.concatenate([self.uav_xy[order].ravel()/c.area_m,z_norm[order],alive_f[order],
                                       ruav_n[order],cfso_n[order],heat.ravel(),cloud.ravel()]))
        return np.asarray(obs,dtype=np.float32)

    def agent_obs(self,agent):
        if getattr(agent,'obs_mode','2d')=='3d' or getattr(agent,'action_dim',5)==7:
            return self.observation_3d()
        return self.observation()

    def _central_obs_build(self, flex=False):
        c=self.cfg
        L=c.area_m
        alt_span=max(1.0,c.uav_alt_max_m-c.uav_alt_min_m)
        z_norm=(self.uav_z-c.uav_alt_min_m)/alt_span
        th=c.rate_threshold_bps
        ruav_n=np.clip(self.info['ruav']/th,0.0,2.0)-1.0
        cfso_n=np.clip(self.info['cfso']/th,0.0,2.0)-1.0
        users_t=self.scenario.users[self.t]
        assigned=self.info['assigned']
        unserved_frac=float((assigned<0).sum())/c.users
        g_c=c.cloud_grid
        cell_c=L/g_c
        if self.observe_cloud:
            c_span=max(1e-6,c.cloud_max-c.cloud_min)
            cloud_norm=(self.scenario.clouds[self.t]-c.cloud_min)/c_span
        else:
            cloud_norm=np.zeros((g_c,g_c),dtype=np.float64)
        cloud_flat=cloud_norm.ravel()
        radii=self.uav_radii(self.uav_z)
        eff_alive=(self.alive_mask&(~self.battery_depleted)) if c.zeng_energy else self.alive_mask
        batt_norm=np.clip(self.battery_kj/max(c.battery_max_kj,1e-6),0.0,1.0)
        w_u=self._user_weights()
        rows=[]
        for i in range(c.uavs):
            xi,yi=float(self.uav_xy[i,0]),float(self.uav_xy[i,1])
            alive_val=float(eff_alive[i])*(float(batt_norm[i]) if c.channel_v2 else 1.0)
            self_feat=np.array([xi/L,yi/L,z_norm[i],alive_val,ruav_n[i],cfso_n[i]],dtype=np.float64)
            peers=[]
            alive_peers=[]
            rep_x=0.0;rep_y=0.0;close_peers=0
            for j in range(c.uavs):
                if j==i:continue
                dx=(self.uav_xy[j,0]-xi)/L
                dy=(self.uav_xy[j,1]-yi)/L
                dist_ij=float(np.hypot(self.uav_xy[j,0]-xi,self.uav_xy[j,1]-yi))
                pair_sum_ij=max(1.0,float(radii[i]+radii[j]))
                d_norm=np.clip(dist_ij/pair_sum_ij,0.0,2.0)-1.0
                peer_row=[dx,dy,d_norm,float(eff_alive[j]),ruav_n[j]]
                peers.extend(peer_row)
                if eff_alive[j]:
                    alive_peers.append((dist_ij,dx,dy,peer_row))
                    safe_d=pair_sum_ij*1.1
                    if dist_ij<safe_d:
                        close_peers+=1
                        mag=1.0-dist_ij/max(safe_d,1.0)
                        if dist_ij>1e-6:
                            rep_x+=mag*(xi-self.uav_xy[j,0])/dist_ij
                            rep_y+=mag*(yi-self.uav_xy[j,1])/dist_ij
                        else:
                            ang=2.0*np.pi*i/max(1,c.uavs)
                            rep_x+=mag*np.cos(ang)
                            rep_y+=mag*np.sin(ang)
            rep_feat=np.clip(np.array([rep_x,rep_y],dtype=np.float64),-2.0,2.0)
            mask_i=(assigned==i)|(assigned<0)
            weights_i=w_u[mask_i] if w_u is not None else None
            heat_i,_,_=np.histogram2d(users_t[mask_i,1],users_t[mask_i,0],bins=c.user_grid,range=[[0,L],[0,L]],weights=weights_i)
            heat_i/=(float(w_u.sum()) if w_u is not None else c.users)
            peer_clear=np.ones_like(heat_i)
            for j in range(c.uavs):
                if j==i or not eff_alive[j]:continue
                d_peer=np.hypot(self._u_gx-self.uav_xy[j,0],self._u_gy-self.uav_xy[j,1])
                peer_clear*=np.clip((d_peer-0.65*radii[j])/max(1.35*radii[j],1.0),0.08,1.0)
            dist_cells=np.hypot(self._u_gx-xi,self._u_gy-yi)
            w=heat_i*peer_clear/(dist_cells/max(float(radii[i]),1.0)+0.5)
            w_sum=float(w.sum())
            if w_sum>1e-12:
                tx=float((w*self._u_gx).sum()/w_sum)
                ty=float((w*self._u_gy).sum()/w_sum)
            else:
                tx,ty=xi,yi
            v_norm=np.hypot(tx-xi,ty-yi)
            ux=(tx-xi)/v_norm if v_norm>1e-6 else 0.0
            uy=(ty-yi)/v_norm if v_norm>1e-6 else 0.0
            local_dens=float((np.hypot(users_t[mask_i,0]-xi,users_t[mask_i,1]-yi)<=radii[i]).sum())/c.users
            user_feat=np.array([(tx-xi)/L,(ty-yi)/L,ux,uy,local_dens,unserved_frac],dtype=np.float64)
            if self.observe_cloud:
                ix=int(np.clip(np.floor(xi/cell_c),0,g_c-1))
                iy=int(np.clip(np.floor(yi/cell_c),0,g_c-1))
                clwc_i=float(cloud_norm[iy,ix])
                cgx=-float(cloud_norm[iy,min(g_c-1,ix+1)]-cloud_norm[iy,max(0,ix-1)])
                cgy=-float(cloud_norm[min(g_c-1,iy+1),ix]-cloud_norm[max(0,iy-1),ix])
            else:
                clwc_i=cgx=cgy=0.0
            dx_h=(0.5*L-xi)/L
            dy_h=(0.5*L-yi)/L
            d_h=np.hypot(0.5*L-xi,0.5*L-yi)/(0.7071*L)
            cloud_hap_feat=np.array([clwc_i,cgx,cgy,dx_h,dy_h,d_h],dtype=np.float64)
            if flex:
                alive_peers.sort(key=lambda item: (item[0], item[1], item[2]))
                slot_vecs=[]
                for k in range(self.FLEX_MAX_PEERS):
                    if k < len(alive_peers):
                        slot_vecs.extend(alive_peers[k][3])
                    else:
                        slot_vecs.extend([0.0,0.0,1.0,0.0,0.0])
                mean_peer_ruav=float(np.mean([p[3][4] for p in alive_peers])) if alive_peers else 0.0
                fleet_summary=np.array([
                    float(eff_alive.sum())/5.0,
                    float(min(self.FLEX_MAX_PEERS,close_peers))/float(self.FLEX_MAX_PEERS),
                    mean_peer_ruav,
                ],dtype=np.float64)
                rows.append(np.concatenate([self_feat,np.asarray(slot_vecs,dtype=np.float64),fleet_summary,
                                            rep_feat,user_feat,cloud_hap_feat,
                                            np.clip(heat_i.ravel()*5.0,0.0,2.0),cloud_flat]))
            else:
                one_hot=np.zeros(c.uavs,dtype=np.float64)
                one_hot[i]=1.0
                rows.append(np.concatenate([self_feat,np.asarray(peers),rep_feat,user_feat,cloud_hap_feat,
                                            np.clip(heat_i.ravel()*5.0,0.0,2.0),cloud_flat,one_hot]))
        return np.asarray(rows,dtype=np.float32)

    def central_observation(self):
        return self._central_obs_build(flex=False)

    def central_observation_flex(self):
        """Quan sát bất biến hoán vị kích thước cố định 179 chiều cho đội bay linh hoạt 2–5 UAV."""
        return self._central_obs_build(flex=True)

    def agent_central_obs(self,agent):
        if getattr(agent,'obs_mode','legacy') in ('flex','flex_mappo'):
            return self.central_observation_flex()
        return self.central_observation()

    def global_state(self):
        """Vector trạng thái toàn cục dùng riêng cho Centralized Critic trong QMIX, MADDPG và MAPPO."""
        c=self.cfg
        L=c.area_m
        alt_span=max(1.0,c.uav_alt_max_m-c.uav_alt_min_m)
        z_norm=(self.uav_z-c.uav_alt_min_m)/alt_span
        eff_alive=(self.alive_mask&(~self.battery_depleted)) if c.zeng_energy else self.alive_mask
        batt_norm=np.clip(self.battery_kj/max(c.battery_max_kj,1e-6),0.0,1.0)
        th=c.rate_threshold_bps
        ruav_n=np.clip(self.info['ruav']/th,0.0,2.0)-1.0
        cfso_n=np.clip(self.info['cfso']/th,0.0,2.0)-1.0
        uav_feats=np.column_stack([
            self.uav_xy[:,0]/L,self.uav_xy[:,1]/L,z_norm,
            eff_alive.astype(np.float64),batt_norm,ruav_n,cfso_n,
        ]).ravel()
        users_t=self.scenario.users[self.t]
        w_u=self._user_weights()
        heat_g,_,_=np.histogram2d(users_t[:,1],users_t[:,0],bins=c.user_grid,range=[[0,L],[0,L]],weights=w_u)
        heat_g/=(float(w_u.sum()) if w_u is not None else c.users)
        if self.observe_cloud:
            c_span=max(1e-6,c.cloud_max-c.cloud_min)
            cloud_norm=(self.scenario.clouds[self.t]-c.cloud_min)/c_span
        else:
            cloud_norm=np.zeros((c.cloud_grid,c.cloud_grid),dtype=np.float64)
        qos_frac=float(self.info.get('user_qos_pct',0.0))/100.0
        sos_frac=float(self.info.get('sos_qos_pct',0.0))/100.0
        unserved_frac=float((self.info['assigned']<0).sum())/c.users
        min_batt=float(batt_norm[self.alive_mask].min()) if self.alive_mask.any() else 0.0
        summary=np.array([qos_frac,sos_frac,unserved_frac,min_batt],dtype=np.float64)
        return np.concatenate([uav_feats,np.clip(heat_g.ravel()*5.0,0.0,2.0),cloud_norm.ravel(),summary]).astype(np.float32)

    def explain_vectors(self):
        """Trích xuất 3 vector thành phần (hút user, đẩy SINR/chồng lấn, né mây) để giải thích quyết định trên UI."""
        obs = self.central_observation()
        p_off = 6 + (self.cfg.uavs - 1) * 5
        # Indices in row: rep_feat=[p_off, p_off+1], user_feat=[p_off+2..p_off+7] (ux,uy at +4,+5), cloud=[p_off+8..p_off+13] (cgx,cgy at +9,+10)
        out = []
        for i in range(self.cfg.uavs):
            if not self.alive_mask[i]:
                out.append({'user': [0.0, 0.0], 'rep': [0.0, 0.0], 'cloud': [0.0, 0.0]})
                continue
            r = obs[i]
            out.append({
                'user': [round(float(r[p_off + 4]), 3), round(float(r[p_off + 5]), 3)],
                'rep': [round(float(r[p_off]), 3), round(float(r[p_off + 1]), 3)],
                'cloud': [round(float(r[p_off + 9]), 3), round(float(r[p_off + 10]), 3)],
            })
        return out

    def step(self,actions):
        c=self.cfg
        if self.t>=c.steps:raise RuntimeError("Episode đã kết thúc; hãy reset.")
        old_xy=self.uav_xy.copy()
        old_z=self.uav_z.copy()
        eff_alive_before=self.alive_mask&(~self.battery_depleted) if c.zeng_energy else self.alive_mask.copy()
        self.uav_xy,self.uav_z=self.move_3d(self.uav_xy,self.uav_z,actions)
        self.t+=1
        dist_xy=np.linalg.norm(self.uav_xy-old_xy,axis=1)
        dist_z=np.abs(self.uav_z-old_z)
        if c.zeng_energy:
            v_xy=dist_xy/c.dt_s
            v_z=(self.uav_z-old_z)/c.dt_s
            power_uav=np.where(eff_alive_before,zeng_rotary_power_w(v_xy,v_z,p_comm_w=5.0),0.0)
            step_uav_kj=power_uav*c.dt_s/1000.0
            self.battery_kj=np.maximum(0.0,self.battery_kj-step_uav_kj)
            self.battery_depleted=self.alive_mask&(self.battery_kj<=c.battery_min_kj)
            step_energy_j=float(power_uav.sum())*c.dt_s
        else:
            speed_frac=np.clip(dist_xy/c.move_m,0.0,1.0)
            climb_frac=np.maximum(0.0,self.uav_z-old_z)/c.move_z_m
            power_uav=np.where(self.alive_mask,120.0+40.0*speed_frac+20.0*climb_frac+3.5,0.0)
            step_energy_j=float(power_uav.sum())*c.dt_s
        self.info=self.measure(self.uav_xy,self.t,self.uav_z,self.alive_mask,battery_kj=self.battery_kj,prev_outage_streak=self.user_outage_streak)
        if c.channel_v2 and 'user_qos_ok' in self.info:
            self.user_outage_streak=np.where(self.info['user_qos_ok'],0,self.user_outage_streak+1)
        self.info['distance_m']=dist_xy
        self.info['uav_power_w']=power_uav
        self.info['energy_kj']=step_energy_j/1000.0
        if c.channel_v2:
            total_mbits=float(self.info['network_gbps']*1000.0*c.dt_s)
        else:
            total_mbits=float(self.info['ruav'].sum()/1e6)
        self.info['ee_mbpj']=float(total_mbits/(step_energy_j+1e-9))
        if c.energy_penalty>0.0:
            if c.zeng_energy:
                e_pen=c.energy_penalty*(power_uav/200.0)
            else:
                speed_frac=np.clip(dist_xy/c.move_m,0.0,1.0)
                e_pen=c.energy_penalty*(speed_frac+0.5*dist_z/c.move_z_m)
            self.info['reward']=np.where(self.alive_mask,self.info['reward']-e_pen,0.0)
        return self.observation(),self.info['reward'].copy(),self.t==c.steps,self.info


def baseline_actions(env,name,rng):
    if name=='fixed':return np.full(env.cfg.uavs,4)
    if name=='random':return rng.integers(0,5,env.cfg.uavs)
    if name=='greedy':
        # Tìm từng action theo user/mây hiện tại, không đọc scenario tương lai.
        actions=np.full(env.cfg.uavs,4)
        for i in range(env.cfg.uavs):
            values=[]
            for a in range(5):
                probe=actions.copy();probe[i]=a
                values.append(env.measure(env.move(env.uav_xy,probe),env.t)['reward'].sum())
            actions[i]=int(np.argmax(values))
        return actions
    if name=='greedy_3d':
        n_act=7 if env.cfg.enable_3d else 5
        actions=np.full(env.cfg.uavs,4)
        eff_alive=env.alive_mask&(~env.battery_depleted) if env.cfg.zeng_energy else env.alive_mask
        for i in range(env.cfg.uavs):
            if not eff_alive[i]:
                continue
            values=[]
            for a in range(n_act):
                probe=actions.copy();probe[i]=a
                px,pz=env.move_3d(env.uav_xy,env.uav_z,probe)
                m=env.measure(px,env.t,pz)
                rew=float(m['reward'].sum())
                if env.cfg.energy_penalty>0.0 and env.cfg.zeng_energy:
                    dxy=np.linalg.norm(px-env.uav_xy,axis=1)/env.cfg.dt_s
                    vz=(pz-env.uav_z)/env.cfg.dt_s
                    pw=np.where(eff_alive,zeng_rotary_power_w(dxy,vz,5.0),0.0)
                    rew-=float(np.sum(env.cfg.energy_penalty*(pw/200.0)))
                values.append(rew)
            actions[i]=int(np.argmax(values))
        return actions
    raise ValueError(f"Baseline không tồn tại: {name}")
