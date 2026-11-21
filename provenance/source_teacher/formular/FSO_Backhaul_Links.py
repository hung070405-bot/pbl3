import numpy as np
from scipy.integrate import quad
from scipy.special import erf, erfc
import matplotlib.pyplot as plt
from parameters import *
# Tham số từ bài báo, với đơn vị được chuẩn hóa
PARAMS = {
    'M': M,                    # Số lượng UAV
    'N': N,                  # Số lượng người dùng
    'coverage_area_km': 1.5,   # Khu vực phủ sóng (km)
    'cloud_width_km': 7.5,     # Chiều rộng mây (km)
    'cloud_height_km': 1.5,    # Chiều cao mây (km)
    'cell_size_m': 250,        # Kích thước ô lưới (m)
    'P_FSO_dBm': P_FSO,           # Công suất FSO (dBm)
    'B_FSO_GHz': B_FSO,           # Băng thông FSO (GHz)
    'min_Lc': min_Lc,            # CLWC tối thiểu (mg/m³)
    'max_Lc': max_Lc,            # CLWC tối đa (mg/m³)
    'Nc': Nc,                # Mật độ hạt mây (particles/cm³)
    'theta': theta,            # Góc phát tán chùm tia (rad)
    'theta_jt': theta_jt,        # Jitter chùm tia (rad)
    'mu_x': muy_x,                # Độ lệch trung bình trục x
    'mu_y': muy_y,                # Độ lệch trung bình trục y
    'C2n_i': C2n_i,           # Hằng số nhiễu loạn (m⁻²/³)
    'v_wind': v_wind,             # Tốc độ gió (m/s)
    'lamda': lamda,         # Bước sóng FSO (1.55 µm)
    'Dr': 5/100,               # Đường kính thu (8 cm)
    'H_atm': 20000,           # Độ cao tầng khí quyển (m)
    'H_OGS': H_OGS,             # Độ cao trạm mặt đất (m)
    'sigma_n': sigma_n,
}




def compute_zenith_angle(x_h, y_h, z_h, x_uav, y_uav, z_uav):
    dx = x_uav - x_h
    dy = y_uav - y_h
    dz = z_uav - z_h
    distance = np.sqrt(dx**2 + dy**2 + dz**2)
    if distance < 1e-6:
        raise ValueError("Distance between HAP and UAV cannot be zero")
    cos_zenith = abs(dz) / distance
    zenith_rad = np.arccos(cos_zenith)
    return np.degrees(zenith_rad)

def q_hat(V):
    if V > 50:
        return 1.6
    elif 6 < V <= 50:
        return 1.3
    elif 1 < V <= 6:
        return 0.16 * V + 0.34
    elif 0.5 < V <= 1:
        return V - 0.5
    else:
        return 0

def cloud_attenuation(Lc, Nc, H_cl, zenith_deg):
    Lc_g_m3 = Lc * 1e-3
    xi_rad = np.radians(zenith_deg)
    if np.abs(np.cos(xi_rad)) < 1e-6:
        raise ValueError("Zenith angle causes division by zero")
    sec_xi = 1 / np.cos(xi_rad)
    V = 1.002 * ((Lc_g_m3 * Nc) ** (-0.6473))
    q = q_hat(V)
    # print(q)
    sigma_db = (3.91 / V) * (PARAMS['lamda'] / 550e-9) ** (-q)
    sigma = sigma_db * (np.log(10)/1e4)

    h_c = np.exp(-sigma * H_cl * sec_xi)
    return h_c

def C2n(h):
    ele_1 = 0.00594 * ((PARAMS['v_wind'] / 27) ** 2) * ((1e-5 * h) ** 10) * np.exp(-h / 1000)
    ele_2 = 2.7e-16 * np.exp(-h / 1500)
    ele_3 = PARAMS['C2n_i'] * np.exp(-h / 100)
    return ele_1 + ele_2 + ele_3


def integrand(h):
    return C2n(h) * ((h - H_OGS) ** (5 / 6))

integral_result, error = quad(integrand, 250, 20000)
def sigma_R_squared(zenith_deg, H_OGS, H_atm):
    k = 2 * np.pi / PARAMS['lamda']
    zenith_rad = np.radians(zenith_deg)
    sec_factor = (1 / np.cos(zenith_rad)) ** (11 / 6)

    # def integrand(h):
    #     return C2n(h) * ((h - H_OGS) ** (5 / 6))
    #
    # integral_result, error = quad(integrand, H_OGS, H_atm)
    if error > 1e-6:
        print(f"Warning: Integration error = {error:.4e}")
    return 2.25 * (k ** (7 / 6)) * sec_factor * integral_result

def compute_sigma_mod(mu_x, mu_y, sigma_x, sigma_y):
    numerator = (3 * mu_x**2 * sigma_x**4) + (3 * mu_y**2 * sigma_y**4) + (sigma_x**6) + (sigma_y**6)
    return (numerator / 2) ** (1/3)

def compute_G(mu_x, mu_y, sigma_x, sigma_y, sigma_mod, wL_eq):
    phi_mod = wL_eq / (2 * sigma_mod)
    # print(f"phi_mod = {phi_mod}")
    phi_x = wL_eq / (2 * sigma_x)
    # print(f"phi_x = {phi_x}")
    phi_y = wL_eq / (2 * sigma_y)
    # print(f"phi_y = {phi_y}")
    # print(f"phi_mod = {phi_mod}")
    # print(f"phi_x {phi_x}")
    # print(f"phi_y {phi_y}")

    term1 = 1 / (phi_mod**2)
    term2 = 1 / (2 * phi_x**2)
    term3 = 1 / (2 * phi_y**2)
    term4 = (mu_x**2) / (2 * sigma_x**2 * phi_x**2)
    term5 = (mu_y**2) / (2 * sigma_y**2 * phi_y**2)

    G = np.exp(term1 - term2 - term3 - term4 - term5)
    return G, phi_mod

delta_H = H_atm - H_OGS
# Tích phân theo công thức
def integrand(h):
    return C2n(h) * ((h - H_OGS) / delta_H) ** (5/3)

integral, _ = quad(integrand, H_OGS, H_atm)

def compute_T(L, lambd, W, zenith_deg, H_OGS=0, H_atm=20000):
    k = 2 * np.pi / lambd
    delta_H = H_atm - H_OGS
    sec_xi = 1 / np.cos(np.radians(zenith_deg))

    # Hệ số trước tích phân
    coef = 4.35 * ((2 * L) / (k * W**2))**(5/6) * k**(7/6) * delta_H**(5/6) * sec_xi**(11/6)



    return coef * integral

def A_mod_phi_mod(zenith_deg, L, theta, theta_jt, Dr, mu_x, mu_y):
    k = 2 * np.pi / PARAMS['lamda']
    theta = 10e-6
    w0 = 2 * PARAMS['lamda'] / (np.pi * theta)
    print(f"w0 {w0}")
    d = L
    print(f"d {d}")
    F0 = 5000  # Phase front radius (infty for collimated beam)
    # Theta_0 = 1 - d / F0
    Theta_0 = 1

    print(f"theta_0 {Theta_0}")
    Lambda_0    = (2*d)/(k * w0**2)
    W = w0 * np.sqrt((Theta_0 ** 2 + Lambda_0 ** 2))
    print(f"W {W}")
    T = compute_T(d, PARAMS['lamda'], W, zenith_deg, 250)
    wl = W*np.sqrt(1+T)

    nu = (np.sqrt(np.pi) * Dr / 2) / (np.sqrt(2) * wl)

    w_leq_num = np.sqrt(np.pi) * erf(nu)
    w_leq_den = 2 * nu * np.exp(-nu**2)
    if w_leq_den < 1e-6:
        raise ValueError("w_leq_den too small")
    w_leq = np.sqrt((wl**2) * (w_leq_num / w_leq_den))

    # UAV Hovering
    sigma_h_x = 0.8  # Hovering Jitter standard deviation (x-axis) ~ m
    sigma_h_y = 1  # Hovering Jitter standard deviation (y-axis) ~ m

    # sigma_s = L * theta_jt
    sigma_s = L * 0.3e-6

    sigma_x = np.sqrt(sigma_h_x ** 2 + sigma_s ** 2)  # Total jitter standard deviation (x-axis) ~ m
    # print(f"sigma_x {sigma_x}")
    sigma_y = np.sqrt(sigma_h_y ** 2 + sigma_s ** 2)  # Total jitter standard deviation (y-axis) ~ m
    # print(f"sigma_y {sigma_y}")
    sigma_mod = compute_sigma_mod(mu_x, mu_y, sigma_x, sigma_y)
    # print(f"sigma_mod = {sigma_mod}")
    G, phi_mod = compute_G(mu_x, mu_y, sigma_x, sigma_y, sigma_mod, w_leq)

    A0 = (erf(nu))**2
    A_mod = A0 * G
    return A_mod, phi_mod

def compute_B0(P_fso_dBm, sigma_n):
    P_fso_W = 10 ** ((P_fso_dBm - 30) / 10)
    return (P_fso_W / sigma_n)**2  # sigma_n là W/Hz

def f_gamma_it_full(gamma_it, x_h, y_h, z_h, x_uav, y_uav, z_uav, Lc, H_cl):
    zenith_deg = compute_zenith_angle(x_h, y_h, z_h, x_uav, y_uav, z_uav)
    # print(f"Zenith angle = {zenith_deg:.4f} degrees")
    h_c = cloud_attenuation(Lc, PARAMS['Nc'], H_cl, zenith_deg)
    # print(f"h_c = {h_c:.4e}")

    L = (z_h - PARAMS['H_OGS']) / np.cos(np.radians(zenith_deg))
    # print(f"Slant path length L = {L:.4f} m")
    # print(f"zenith_deg = {zenith_deg:.4e}")
    # print(f"theta = {PARAMS['theta']:.4e}")
    # print(f"theta_jt = {PARAMS['theta_jt']:.4e}")
    A_mod, phi_mod = A_mod_phi_mod(
        zenith_deg, L, PARAMS['theta'], PARAMS['theta_jt'], PARAMS['Dr'],
        PARAMS['mu_x'], PARAMS['mu_y']
    )
    # print(f"A_mod = {A_mod:.4e}, phi_mod = {phi_mod:.4f}")

    B0 = compute_B0(PARAMS['P_FSO_dBm'], PARAMS['sigma_n'])
    # print(f"B0 = {B0:.4e}")

    sigma_R2 = sigma_R_squared(zenith_deg, PARAMS['H_OGS'], PARAMS['H_atm'])
    sigma_R = np.sqrt(sigma_R2)
    # print(f"sigma_R^2 = {sigma_R2:.4e}, sigma_R = {sigma_R:.4e}")

    muy_it = 0.5 * sigma_R2 * (1+2*(phi_mod**2))
    # print(f"muy_it = {muy_it:.4e}")

    alpha = phi_mod**2 / 2
    denom = 4 * (A_mod * h_c * np.sqrt(B0)) ** (2*alpha)
    # print(f"denom {denom}")
    power_term = gamma_it ** (alpha - 1)

    log_arg = np.sqrt(gamma_it) / (A_mod * h_c * np.sqrt(B0))
    if log_arg <= 0:
        raise ValueError(f"log_arg must be positive, got {log_arg:.4e}")

    erfc_arg = (np.log(log_arg) + muy_it) / (np.sqrt(2) * sigma_R)
    erfc_val = erfc(erfc_arg)
    # print(f"log_arg = {log_arg:.4e}, erfc_arg = {erfc_arg:.4f}, erfc_val = {erfc_val:.4e}")

    exp_val = np.exp(0.5*sigma_R2*2*alpha*(1+2*alpha))
    # print(f"exp_val = {exp_val:.4e}")

    f_gamma = (2*alpha / denom) * power_term * erfc_val * exp_val
    print(f"==> f_gamma_it = {f_gamma:.4e}")
    print("====================================")
    print(f">>> Zenith angle (deg)           = {zenith_deg:.4f}")
    print(f">>> h_c (cloud attenuation)      = {h_c:.4e}")
    print(f">>> A_mod                        = {A_mod:.4e}")
    print(f">>> phi_mod                      = {phi_mod:.4f}")
    print(f">>> B0                           = {B0:.4e}")
    print(f">>> sigma_R                      = {sigma_R:.4e}")
    print(f">>> mu_y                         = {muy_it:.4f}")
    print(f">>> log_arg                      = {log_arg:.4e}")
    print(f">>> erfc_arg                     = {erfc_arg:.4f}")
    print(f">>> erfc_val                     = {erfc_val:.4e}")
    print(f">>> exp_val                      = {exp_val:.4e}")
    print(f">>> f_gamma_it (PDF value)       = {f_gamma:.4e}")

    return f_gamma
def compute_avg_fso_capacity(x_h, y_h, z_h, x_uav, y_uav, z_uav, Lc, H_cl ):
    B_Hz = PARAMS['B_FSO_GHz'] * 1e9

    def integrand(gamma_it):
        try:
            f_gamma = f_gamma_it_full(gamma_it, x_h, y_h, z_h, x_uav, y_uav, z_uav, Lc, H_cl)
            return B_Hz * np.log2(1 + gamma_it) * f_gamma
        except:
            return 0  # xử lý các trường hợp ngoại lệ

    # Tích phân từ 0 đến ∞ (hoặc chọn giới hạn lớn như 20)
    result, _ = quad(integrand, 0, 5, limit=200)
    return result  # đơn vị: bit/s



x_h, y_h, z_h = 1000, 1050, 500000
x_uav, y_uav, z_uav = 100, 100, 250
Lc = 0.5  # mg/m³
H_cl = 2000
import time
start = time.time()
print(compute_avg_fso_capacity(x_h, y_h, z_h, x_uav, y_uav, z_uav, Lc, H_cl ))
end = time.time()
print(end - start)