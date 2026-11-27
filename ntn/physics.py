"""RF và FSO: chuyển các công thức trong formular/ sang NumPy, không cần CUDA.

Giữ quy ước N0, phân chia B_RF/N và tích phân gamma [0.01,5] của source.
Đây là mô hình nghiên cứu kế thừa; xem docs/MODEL_ASSUMPTIONS.md về giới hạn.
"""
import numpy as np
from scipy.special import erf, log_ndtr

integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def rf_rates(users_xy, nodes_xyz, n_users, use_sinr=False, interference_factor=1.0, active_mask=None, beam_radius_m=None):
    users = np.column_stack([users_xy, np.zeros(len(users_xy))])
    nodes = np.asarray(nodes_xyz, dtype=np.float64)
    d = np.linalg.norm(users[:, None, :] - nodes[None, :, :], axis=2)
    d = np.maximum(d, 1.0)
    angle = np.degrees(np.arcsin(np.clip(nodes[None, :, 2] / d, 0, 1)))
    p_los = 1 / (1 + 9.61 * np.exp(-0.16 * (angle - 9.61)))
    loss = 20 * np.log10(4 * np.pi * 2e9 * d / 3e8) + p_los * 1 + (1 - p_los) * 20
    power_dbm = np.where(nodes[:, 2] > 10000, 40.0, 35.0)
    if not use_sinr and active_mask is None:
        snr = 10 ** ((power_dbm[None, :] + 80.4 - loss) / 10)
        return (600e6 / n_users) * np.log2(1 + snr)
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
    return (600e6 / n_users) * np.log2(1 + sinr)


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
        self.log_b0_sqrt = np.log(10 ** ((6.0 - 30) / 10) / 1e-7)

    def capacity(self, uav_xy, clwc, uav_z=None):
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
        w = self.w0 * np.sqrt((1 - length / 500) ** 2 + (2 * length / (self.k * self.w0 ** 2)) ** 2)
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
        v = 1.002 * (np.maximum(clwc, 1e-6) * 1e-3 * 250) ** (-0.6473)
        q = np.select([v > 50, v > 6, v > 1, v > 0.5], [1.6,1.3,0.16*v+0.34,v-0.5], default=0)
        sigma_db = 3.91 / v * (1.55e-6 / 550e-9) ** (-q)
        log_hc = -sigma_db * np.log(10) / 1e4 * 2000 * sec
        alpha = phi ** 2 / 2
        mu = 0.5 * sigma_r2 * (1 + 2 * phi ** 2)
        log_scale = log_a + log_hc + self.log_b0_sqrt
        erfc_arg = (0.5 * self.log_gamma - log_scale[:,None] + mu[:,None]) / np.sqrt(2 * sigma_r2[:,None])
        log_erfc = np.log(2) + log_ndtr(-np.sqrt(2) * erfc_arg)
        log_pdf = (np.log(2*alpha)[:,None] - np.log(4) - (2*alpha*log_scale)[:,None]
                   + (alpha[:,None]-1)*self.log_gamma + log_erfc
                   + (sigma_r2*alpha*(1+2*alpha))[:,None])
        pdf = np.exp(log_pdf)
        # dx được suy ra từ gamma thực, sửa dx lệch 0.01 trong vector_FSO.py.
        cap = integrate(3e9 * np.log2(1 + self.gamma)[None,:] * pdf, self.gamma, axis=1)
        if not np.isfinite(cap).all() or (cap < 0).any():
            raise FloatingPointError("FSO không hữu hạn; kiểm tra tham số mô hình.")
        return cap
