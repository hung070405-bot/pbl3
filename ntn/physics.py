"""RF và FSO: chuyển các công thức trong formular/ sang NumPy, không cần CUDA.

Giữ quy ước N0, phân chia B_RF/N và tích phân gamma [0.01,5] của source.
Đây là mô hình nghiên cứu kế thừa; xem docs/MODEL_ASSUMPTIONS.md về giới hạn.
"""
import numpy as np
from scipy.special import erf, log_ndtr

integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def compute_building_occlusion(users_xy, nodes_xyz, buildings):
    """Kiểm tra tia RF từ user (z=0) tới từng UAV có bị cắt ngang bởi khối nhà 3D hay không."""
    users = np.asarray(users_xy, dtype=np.float64)
    nodes = np.asarray(nodes_xyz, dtype=np.float64)
    blocked = np.zeros((len(users), len(nodes)), dtype=bool)
    if not buildings:
        return blocked
    for j in range(len(nodes)):
        vz = float(nodes[j, 2])
        if vz > 10000.0 or vz <= 0.0:
            continue
        dx = float(nodes[j, 0]) - users[:, 0]
        dy = float(nodes[j, 1]) - users[:, 1]
        for b in buildings:
            bx, by, bw, bd, bh = float(b['x']), float(b['y']), float(b['w']), float(b['d']), float(b['h'])
            xmin, xmax = bx - 0.5 * bw, bx + 0.5 * bw
            ymin, ymax = by - 0.5 * bd, by + 0.5 * bd
            with np.errstate(divide='ignore', invalid='ignore'):
                inv_dx = np.where(np.abs(dx) > 1e-9, 1.0 / np.where(np.abs(dx) > 1e-9, dx, 1.0), 0.0)
                tx_a = (xmin - users[:, 0]) * inv_dx
                tx_b = (xmax - users[:, 0]) * inv_dx
                in_x = (users[:, 0] >= xmin) & (users[:, 0] <= xmax)
                tx0 = np.where(np.abs(dx) > 1e-9, np.minimum(tx_a, tx_b), np.where(in_x, -np.inf, np.inf))
                tx1 = np.where(np.abs(dx) > 1e-9, np.maximum(tx_a, tx_b), np.where(in_x, np.inf, -np.inf))

                inv_dy = np.where(np.abs(dy) > 1e-9, 1.0 / np.where(np.abs(dy) > 1e-9, dy, 1.0), 0.0)
                ty_a = (ymin - users[:, 1]) * inv_dy
                ty_b = (ymax - users[:, 1]) * inv_dy
                in_y = (users[:, 1] >= ymin) & (users[:, 1] <= ymax)
                ty0 = np.where(np.abs(dy) > 1e-9, np.minimum(ty_a, ty_b), np.where(in_y, -np.inf, np.inf))
                ty1 = np.where(np.abs(dy) > 1e-9, np.maximum(ty_a, ty_b), np.where(in_y, np.inf, -np.inf))

            t_enter = np.maximum(0.0, np.maximum(tx0, ty0))
            t_exit = np.minimum(1.0, np.minimum(tx1, ty1))
            hits = (t_enter <= t_exit) & (t_exit > 1e-6) & ((t_enter * vz) < bh)
            blocked[:, j] |= hits
    return blocked


def rf_rates(users_xy, nodes_xyz, n_users, use_sinr=False, interference_factor=1.0, active_mask=None,
             beam_radius_m=None, blocked_mask=None, realistic_channel=False, beamwidth_deg=90.0, noise_figure_db=9.0):
    users = np.column_stack([users_xy, np.zeros(len(users_xy))])
    nodes = np.asarray(nodes_xyz, dtype=np.float64)
    d = np.linalg.norm(users[:, None, :] - nodes[None, :, :], axis=2)
    d = np.maximum(d, 1.0)
    angle = np.degrees(np.arcsin(np.clip(nodes[None, :, 2] / d, 0, 1)))
    p_los = 1 / (1 + 9.61 * np.exp(-0.16 * (angle - 9.61)))
    if blocked_mask is not None:
        p_los = np.where(np.asarray(blocked_mask, dtype=bool), 0.0, p_los)
    loss = 20 * np.log10(4 * np.pi * 2e9 * d / 3e8) + p_los * 1 + (1 - p_los) * 20
    power_dbm = np.where(nodes[:, 2] > 10000, 40.0, 35.0)
    bu_hz = 600e6 / n_users

    if not realistic_channel:
        if not use_sinr and active_mask is None:
            snr = 10 ** ((power_dbm[None, :] + 80.4 - loss) / 10)
            return bu_hz * np.log2(1 + snr)
        rx_mw = 10 ** ((power_dbm[None, :] - loss) / 10)
        if active_mask is not None:
            active = np.asarray(active_mask, dtype=bool)
            if active.shape != (len(nodes),):
                raise ValueError("active_mask không khớp số lượng nút.")
            rx_mw = rx_mw * active[None, :]
        noise_mw = 10 ** (-80.4 / 10)
        if use_sinr:
            uav_mask = (nodes[:, 2] <= 10000)[None, :]
            d_horiz = np.linalg.norm(users[:, None, :2] - nodes[None, :, :2], axis=2)
            if beam_radius_m is None:
                beam_r = np.full(len(nodes), 250.0, dtype=np.float64)
            else:
                beam_r = np.broadcast_to(np.asarray(beam_radius_m, dtype=np.float64), (len(nodes),))
            # Suy hao búp sóng định hướng: trong 85% vùng phủ gây nhiễu mạnh, ngoài vùng phủ giảm xuống búp phụ (~0.005)
            off = np.maximum(0.0, d_horiz - 0.85 * beam_r[None, :]) / np.maximum(0.5 * beam_r[None, :], 1.0)
            beam_gain = 0.005 + 0.995 * np.exp(-3.5 * (off ** 2))
            interf_rx = rx_mw * beam_gain * uav_mask
            total_interf_rx = interf_rx.sum(axis=1, keepdims=True)
            interf = np.where(uav_mask, np.maximum(0.0, total_interf_rx - interf_rx) * interference_factor, 0.0)
            sinr = rx_mw / (noise_mw + interf)
        else:
            sinr = rx_mw / noise_mw
        return bu_hz * np.log2(1 + sinr)

    # Mô hình vật lý chuẩn: nhiễu nhiệt sigma_n^2 = N0 * B_u * F và búp sóng hình nón đối xứng G(psi)
    rx_mw = 10 ** ((power_dbm[None, :] - loss) / 10)
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != (len(nodes),):
            raise ValueError("active_mask không khớp số lượng nút.")
        rx_mw = rx_mw * active[None, :]
    noise_dbm = -174.0 + 10.0 * np.log10(bu_hz) + float(noise_figure_db)
    noise_mw = 10 ** (noise_dbm / 10.0)

    uav_mask = (nodes[:, 2] <= 10000)[None, :]
    d_horiz = np.linalg.norm(users[:, None, :2] - nodes[None, :, :2], axis=2)
    psi_rad = np.arctan2(d_horiz, np.maximum(nodes[None, :, 2], 1.0))
    bw_deg = float(beamwidth_deg)
    half_bw_rad = np.radians(0.5 * bw_deg)
    g_main = 29000.0 / (bw_deg ** 2)
    g_side = 0.01  # -20 dB búp phụ chuẩn 3GPP
    gain = np.where(uav_mask, np.where(psi_rad <= half_bw_rad, g_main, g_side), 1.0)

    rx_eff = rx_mw * gain
    if use_sinr:
        interf_mat = rx_eff * uav_mask
        total_interf = interf_mat.sum(axis=1, keepdims=True)
        interf = np.where(uav_mask, np.maximum(0.0, total_interf - interf_mat) * interference_factor, 0.0)
        sinr = rx_eff / (noise_mw + interf)
    else:
        sinr = rx_eff / noise_mw
    return bu_hz * np.log2(1.0 + sinr)


def rf_spectral_efficiency(users_xy, nodes_xyz, use_sinr=True, interference_factor=1.0, active_mask=None,
                           blocked_mask=None, carrier_freq_hz=3.5e9, rf_bandwidth_hz=100e6,
                           beamwidth_deg=70.0, noise_figure_db=9.0, hap_gain_dbi=10.0):
    """Tính hiệu suất phổ RF (bps/Hz) chuẩn v2.0: 3.5 GHz, không trừ che khuất hai lần, búp nón và SINR."""
    users = np.column_stack([users_xy, np.zeros(len(users_xy))])
    nodes = np.asarray(nodes_xyz, dtype=np.float64)
    d = np.maximum(np.linalg.norm(users[:, None, :] - nodes[None, :, :], axis=2), 1.0)
    angle = np.degrees(np.arcsin(np.clip(nodes[None, :, 2] / d, 0.0, 1.0)))
    uav_mask = (nodes[:, 2] <= 10000.0)[None, :]
    p_los_stat = 1.0 / (1.0 + 9.61 * np.exp(-0.16 * (angle - 9.61)))
    if blocked_mask is not None:
        occ = np.asarray(blocked_mask, dtype=bool)
        # Khi có mô hình tòa nhà 3D (Ray-AABB), liên kết UAV dùng hình học thuần túy để tránh trừ hai lần.
        p_los = np.where(uav_mask, np.where(occ, 0.0, 1.0), p_los_stat)
    else:
        p_los = p_los_stat
    loss = 20.0 * np.log10(4.0 * np.pi * float(carrier_freq_hz) * d / 3e8) + p_los * 1.0 + (1.0 - p_los) * 20.0
    power_dbm = np.where(nodes[:, 2] > 10000.0, 40.0, 35.0)
    rx_mw = 10.0 ** ((power_dbm[None, :] - loss) / 10.0)
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != (len(nodes),):
            raise ValueError("active_mask không khớp số lượng nút.")
        rx_mw = rx_mw * active[None, :]

    noise_dbm = -174.0 + 10.0 * np.log10(float(rf_bandwidth_hz)) + float(noise_figure_db)
    noise_mw = 10.0 ** (noise_dbm / 10.0)

    d_horiz = np.linalg.norm(users[:, None, :2] - nodes[None, :, :2], axis=2)
    psi_rad = np.arctan2(d_horiz, np.maximum(nodes[None, :, 2], 1.0))
    bw_deg = float(beamwidth_deg)
    g_main = 29000.0 / (bw_deg ** 2)
    g_side = 0.01
    g_hap = 10.0 ** (float(hap_gain_dbi) / 10.0)
    gain = np.where(uav_mask, np.where(psi_rad <= np.radians(0.5 * bw_deg), g_main, g_side), g_hap)

    rx_eff = rx_mw * gain
    if use_sinr:
        interf_mat = rx_eff * uav_mask
        total_interf = interf_mat.sum(axis=1, keepdims=True)
        interf = np.where(uav_mask, np.maximum(0.0, total_interf - interf_mat) * float(interference_factor), 0.0)
        sinr = rx_eff / (noise_mw + interf)
    else:
        sinr = rx_eff / noise_mw
    return np.log2(1.0 + sinr)


_RELAY_U_GRID = (np.arange(128, dtype=np.float64) + 0.5) / 128.0


def relay_fso_capacity(dist_m, max_cap_bps=1.8e9, pointing_error=False):
    """Dung lượng liên kết FSO ngang UAV-UAV theo suy hao hình học, Beer-Lambert dưới mây, pointing error và SNR heterodyne."""
    d = max(1.0, float(dist_m))
    dr, dt, theta_rel = 0.08, 0.05, 5e-3
    beta_sub = 1.5 * np.log(10.0) / 1e4  # 1.5 dB/km = 0.3454 km^-1 -> m^-1
    h_atm = float(np.exp(-beta_sub * d))
    p_rel_w = 10 ** ((5.0 - 30.0) / 10.0)  # 5 dBm
    r_op = 0.8
    n_elec = 1e-12
    b_rel = 0.35e9
    if not pointing_error:
        h_geo = min(1.0, (dr / (dt + theta_rel * d)) ** 2)
        snr = (r_op * p_rel_w * h_geo * h_atm) ** 2 / n_elec
        return min(float(max_cap_bps), float(b_rel * np.log2(1.0 + snr)))
    w_z = 0.5 * (dt + theta_rel * d)
    a_r = 0.5 * dr
    nu = np.sqrt(np.pi) * a_r / (np.sqrt(2.0) * w_z)
    erf_nu = float(erf(nu))
    a0 = erf_nu ** 2
    w_zeq = np.sqrt((w_z ** 2) * np.sqrt(np.pi) * erf_nu / (2.0 * nu * np.exp(-(nu ** 2)) + 1e-15))
    sigma_p = float(np.hypot(0.15, 1.5e-3 * d))
    xi = max(w_zeq / (2.0 * sigma_p), 1e-3)
    hp_samples = a0 * (_RELAY_U_GRID ** (1.0 / (xi ** 2)))
    snr = (r_op * p_rel_w * h_atm * hp_samples) ** 2 / n_elec
    return min(float(max_cap_bps), float(np.mean(b_rel * np.log2(1.0 + snr))))


def zeng_rotary_power_w(v_xy, v_z, p_comm_w=5.0):
    """Công suất tiêu thụ UAV cánh quạt 3D theo Zeng, Xu & Zhang (IEEE TWC 2019)."""
    v = np.asarray(v_xy, dtype=np.float64)
    vz = np.asarray(v_z, dtype=np.float64)
    p0, pi, u_tip, v0 = 79.86, 88.63, 120.0, 4.03
    d0, rho, s_rot, a_rot, w_uav = 0.6, 1.225, 0.05, 0.503, 20.0
    p_blade = p0 * (1.0 + 3.0 * (v ** 2) / (u_tip ** 2))
    p_ind = pi * np.sqrt(np.maximum(0.0, np.sqrt(1.0 + (v ** 4) / (4.0 * (v0 ** 4))) - (v ** 2) / (2.0 * (v0 ** 2))))
    p_para = 0.5 * d0 * rho * s_rot * a_rot * (v ** 3)
    p_climb = w_uav * np.maximum(0.0, vz)
    return p_blade + p_ind + p_para + p_climb + float(p_comm_w)


class FSOModel:
    """Tích phân FSO vector hóa. Hằng số quang được tiền tính mỗi cấu hình.

    Tính PDF trong log-space để tránh inf*0. Không tự thay NaN bằng 0.
    Thống nhất độ cao dùng trong hình học và tích phân nhiễu loạn.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.k = 2 * np.pi / 1.55e-6
        self.w0 = 2 * 1.55e-6 / (np.pi * 1e-3)
        self.dh = cfg.hap_altitude_m - cfg.uav_altitude_m
        h = np.linspace(cfg.uav_altitude_m, cfg.hap_altitude_m, 2048)
        c2n = (0.00594 * (21 / 27) ** 2 * (1e-5 * h) ** 10 * np.exp(-h / 1000)
               + 2.7e-16 * np.exp(-h / 1500) + 1e-13 * np.exp(-h / 100))
        self.i_r = integrate(c2n * (h - cfg.uav_altitude_m) ** (5 / 6), h)
        self.i_t = integrate(c2n * ((h - cfg.uav_altitude_m) / self.dh) ** (5 / 3), h)
        z_min = getattr(cfg, 'uav_alt_min_m', 150.0)
        z_max = getattr(cfg, 'uav_alt_max_m', 400.0)
        self._z_grid = np.linspace(z_min, z_max, 26)
        self._ir_grid = np.empty_like(self._z_grid)
        self._it_grid = np.empty_like(self._z_grid)
        for idx, z_val in enumerate(self._z_grid):
            dh_z = cfg.hap_altitude_m - z_val
            hz = np.linspace(z_val, cfg.hap_altitude_m, 2048)
            c2nz = (0.00594 * (21 / 27) ** 2 * (1e-5 * hz) ** 10 * np.exp(-hz / 1000)
                    + 2.7e-16 * np.exp(-hz / 1500) + 1e-13 * np.exp(-hz / 100))
            self._ir_grid[idx] = integrate(c2nz * (hz - z_val) ** (5 / 6), hz)
            self._it_grid[idx] = integrate(c2nz * ((hz - z_val) / dh_z) ** (5 / 3), hz)
        self.gamma = np.linspace(0.01, 5.0, cfg.fso_samples)
        self.log_gamma = np.log(self.gamma)[None, :]
        self.channel_v2 = bool(getattr(cfg, 'channel_v2', False))
        if self.channel_v2:
            self.fso_bw_hz = float(getattr(cfg, 'fso_bandwidth_hz', 1.0e9))
            self.log_b0_sqrt = np.log(10 ** ((float(getattr(cfg, 'fso_hap_power_dbm', 30.0)) - 30.0) / 10.0) / 1e-7)
            self.cloud_thickness_km = float(getattr(cfg, 'cloud_thickness_km', 0.25))
            self.cloud_droplet_cm3 = float(getattr(cfg, 'cloud_droplet_cm3', 100.0))
        else:
            self.fso_bw_hz = 3e9
            self.log_b0_sqrt = np.log(10 ** ((6.0 - 30) / 10) / 1e-7)
            self.cloud_thickness_km = 2.0
            self.cloud_droplet_cm3 = 250.0
        self.realistic_channel = bool(getattr(cfg, 'realistic_channel', False)) or self.channel_v2
        self.u_offsets = np.linspace(-25.0, 12.0, max(256, int(cfg.fso_samples)))

    def _evaluate(self, uav_xy, clwc, uav_z=None):
        xy = np.atleast_2d(uav_xy)
        clwc = np.broadcast_to(np.asarray(clwc, dtype=np.float64), (len(xy),))
        if uav_z is None:
            dh = self.dh
            i_r = self.i_r
            i_t = self.i_t
        else:
            z = np.broadcast_to(np.asarray(uav_z, dtype=np.float64), (len(xy),))
            dh = self.cfg.hap_altitude_m - z
            i_r = np.interp(z, self._z_grid, self._ir_grid)
            i_t = np.interp(z, self._z_grid, self._it_grid)
        horizontal = np.linalg.norm(xy - self.cfg.area_m / 2, axis=1)
        sec = np.sqrt(dh ** 2 + horizontal ** 2) / dh
        length = dh * sec
        sigma_r2 = 2.25 * self.k ** (7 / 6) * sec ** (11 / 6) * i_r
        theta_0 = 1.0 if self.realistic_channel else (1 - length / 500)
        w = self.w0 * np.sqrt(theta_0 ** 2 + (2 * length / (self.k * self.w0 ** 2)) ** 2)
        turbulence = (4.35 * (2 * length / (self.k * w ** 2)) ** (5 / 6)
                      * self.k ** (7 / 6) * dh ** (5 / 6) * sec ** (11 / 6) * i_t)
        wl = w * np.sqrt(1 + turbulence)
        nu = np.sqrt(np.pi) * 0.08 / (2 * np.sqrt(2) * wl)
        erf_nu = erf(nu)
        wl_eq = np.sqrt(wl ** 2 * np.sqrt(np.pi) * erf_nu / (2 * nu * np.exp(-nu ** 2)))
        sx = np.sqrt(0.8 ** 2 + (length * 50e-6) ** 2)
        sy = np.sqrt(1.0 ** 2 + (length * 50e-6) ** 2)
        sigma_mod = ((sx ** 6 + sy ** 6) / 2) ** (1 / 3)
        phi = wl_eq / (2 * sigma_mod)
        phi_x, phi_y = wl_eq / (2 * sx), wl_eq / (2 * sy)
        log_a = 2 * np.log(erf_nu) + 1 / phi ** 2 - 1 / (2 * phi_x ** 2) - 1 / (2 * phi_y ** 2)
        if self.channel_v2:
            v = 1.002 * (np.maximum(clwc, 1e-3) * 1e-3 * self.cloud_droplet_cm3) ** (-0.6473)
            q = np.select([v > 50, v > 6, v > 1, v > 0.5], [1.6, 1.3, 0.16 * v + 0.34, v - 0.5], default=0.0)
            sigma_km = 3.91 / v * (1.55e-6 / 550e-9) ** (-q)
            log_hc = -sigma_km * self.cloud_thickness_km * sec
        else:
            v = 1.002 * (np.maximum(clwc, 1e-6) * 1e-3 * 250) ** (-0.6473)
            q = np.select([v > 50, v > 6, v > 1, v > 0.5], [1.6, 1.3, 0.16 * v + 0.34, v - 0.5], default=0)
            sigma_db = 3.91 / v * (1.55e-6 / 550e-9) ** (-q)
            log_hc = -sigma_db * np.log(10) / 1e4 * 2000 * sec
        alpha = phi ** 2 / 2
        mu = 0.5 * sigma_r2 * (1 + 2 * phi ** 2)
        log_scale = log_a + log_hc + self.log_b0_sqrt
        if self.realistic_channel:
            # Tích phân trên toàn miền gamma in (0, inf) qua phép đổi biến u = ln(gamma)
            u = 2.0 * log_scale[:, None] + self.u_offsets[None, :]
            erfc_arg = (0.5 * u - log_scale[:, None] + mu[:, None]) / np.sqrt(2 * sigma_r2[:, None])
            log_erfc = np.log(2) + log_ndtr(-np.sqrt(2) * erfc_arg)
            log_fu = (np.log(2 * alpha)[:, None] - np.log(4) - (2 * alpha * log_scale)[:, None]
                      + alpha[:, None] * u + log_erfc
                      + (sigma_r2 * alpha * (1 + 2 * alpha))[:, None])
            fu = np.exp(np.clip(log_fu, -700.0, 50.0))
            gamma_u = np.exp(np.clip(u, -700.0, 50.0))
            cap = integrate(self.fso_bw_hz * np.log2(1.0 + gamma_u) * fu, u, axis=1)
            norm = integrate(fu, u, axis=1)
        else:
            erfc_arg = (0.5 * self.log_gamma - log_scale[:, None] + mu[:, None]) / np.sqrt(2 * sigma_r2[:, None])
            log_erfc = np.log(2) + log_ndtr(-np.sqrt(2) * erfc_arg)
            log_pdf = (np.log(2 * alpha)[:, None] - np.log(4) - (2 * alpha * log_scale)[:, None]
                       + (alpha[:, None] - 1) * self.log_gamma + log_erfc
                       + (sigma_r2 * alpha * (1 + 2 * alpha))[:, None])
            pdf = np.exp(log_pdf)
            # dx được suy ra từ gamma thực, sửa dx lệch 0.01 trong vector_FSO.py.
            cap = integrate(3e9 * np.log2(1 + self.gamma)[None, :] * pdf, self.gamma, axis=1)
            norm = integrate(pdf, self.gamma, axis=1)
        if not np.isfinite(cap).all() or (cap < 0).any():
            raise FloatingPointError("FSO không hữu hạn; kiểm tra tham số mô hình.")
        return cap, norm

    def capacity(self, uav_xy, clwc, uav_z=None):
        return self._evaluate(uav_xy, clwc, uav_z=uav_z)[0]

    def pdf_norm(self, uav_xy, clwc, uav_z=None):
        return self._evaluate(uav_xy, clwc, uav_z=uav_z)[1]
