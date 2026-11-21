"""RF và FSO: chuyển các công thức trong formular/ sang NumPy, không cần CUDA.

Giữ quy ước N0, phân chia B_RF/N và tích phân gamma [0.01,5] của source.
Đây là mô hình nghiên cứu kế thừa; xem docs/MODEL_ASSUMPTIONS.md về giới hạn.
"""
import numpy as np
from scipy.special import erf, log_ndtr

integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def rf_rates(users_xy, nodes_xyz, n_users):
    users = np.column_stack([users_xy, np.zeros(len(users_xy))])
    nodes = np.asarray(nodes_xyz, dtype=np.float64)
    d = np.linalg.norm(users[:, None, :] - nodes[None, :, :], axis=2)
    d = np.maximum(d, 1.0)
    angle = np.degrees(np.arcsin(np.clip(nodes[None, :, 2] / d, 0, 1)))
    p_los = 1 / (1 + 9.61 * np.exp(-0.16 * (angle - 9.61)))
    loss = 20 * np.log10(4 * np.pi * 2e9 * d / 3e8) + p_los * 1 + (1 - p_los) * 20
    power_dbm = np.where(nodes[:, 2] > 10000, 40.0, 35.0)
    snr = 10 ** ((power_dbm[None, :] + 80.4 - loss) / 10)
    return (600e6 / n_users) * np.log2(1 + snr)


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
        self.gamma = np.linspace(0.01, 5.0, cfg.fso_samples)
        self.log_gamma = np.log(self.gamma)[None, :]
        self.log_b0_sqrt = np.log(10 ** ((6.0 - 30) / 10) / 1e-7)

    def capacity(self, uav_xy, clwc):
        xy = np.atleast_2d(uav_xy)
        clwc = np.broadcast_to(np.asarray(clwc, dtype=np.float64), (len(xy),))
        horizontal = np.linalg.norm(xy - self.cfg.area_m / 2, axis=1)
        sec = np.sqrt(self.dh ** 2 + horizontal ** 2) / self.dh
        length = self.dh * sec
        sigma_r2 = 2.25 * self.k ** (7 / 6) * sec ** (11 / 6) * self.i_r
        w = self.w0 * np.sqrt((1 - length / 500) ** 2 + (2 * length / (self.k * self.w0 ** 2)) ** 2)
        turbulence = (4.35 * (2 * length / (self.k * w ** 2)) ** (5 / 6)
                      * self.k ** (7 / 6) * self.dh ** (5 / 6) * sec ** (11 / 6) * self.i_t)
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
