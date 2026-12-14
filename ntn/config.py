from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class Config:
    area_m: float = 1500.0
    uavs: int = 3
    users: int = 200
    steps: int = 120
    uav_altitude_m: float = 250.0
    hap_altitude_m: float = 20000.0
    radius_m: float = 250.0
    move_m: float = 20.0
    mobile_fraction: float = 0.2
    cloud_speed_m: float = 10.0
    cloud_min: float = 0.5
    cloud_max: float = 7.5
    cloud_grid: int = 10
    user_grid: int = 6
    rate_threshold_bps: float = 0.6e9
    reward_global_weight: float = 0.3
    overlap_penalty: float = 0.5
    gamma: float = 0.99
    learning_rate: float = 0.0003
    batch_size: int = 64
    replay_size: int = 30000
    train_every: int = 4
    target_every: int = 200
    warmup_steps: int = 256
    hidden: tuple = (128, 64)
    epsilon_min: float = 0.05
    epsilon_decay_steps: int = 15000
    fso_samples: int = 200
    seed: int = 42
    use_sinr: bool = False
    interference_factor: float = 1.0
    smooth_overlap: bool = False
    energy_penalty: float = 0.0
    enable_3d: bool = False
    uav_alt_min_m: float = 150.0
    uav_alt_max_m: float = 400.0
    move_z_m: float = 15.0
    fault_prob: float = 0.0
    enable_relay: bool = False
    relay_range_m: float = 950.0
    relay_capacity_bps: float = 1.8e9
    realistic_channel: bool = False
    beamwidth_deg: float = 90.0
    noise_figure_db: float = 9.0
    channel_v2: bool = False
    dt_s: float = 1.0
    carrier_freq_hz: float = 3.5e9
    rf_bandwidth_hz: float = 100e6
    hap_bandwidth_hz: float = 100e6
    hap_gain_dbi: float = 10.0
    ue_max_bw_hz: float = 2.5e6
    sos_bw_weight: float = 2.0
    user_qos_bps: float = 5.0e6
    collision_dist_m: float = 50.0
    fso_hap_power_dbm: float = 30.0
    fso_bandwidth_hz: float = 1.0e9
    cloud_thickness_km: float = 0.25
    cloud_droplet_cm3: float = 100.0
    battery_max_kj: float = 28.0
    battery_min_kj: float = 2.0
    zeng_energy: bool = False
    relay_pointing_error: bool = False
    prolonged_outage_steps: int = 10

    def validate(self):
        if int(self.uavs) != self.uavs or not 2 <= int(self.uavs) <= 5:
            raise ValueError("Số UAV phải là số nguyên trong [2, 5].")
        if not 10 <= self.users <= 1000 or not 1 <= self.steps <= 2000:
            raise ValueError("users cần trong [10,1000], steps trong [1,2000].")
        if not 0 <= self.mobile_fraction <= 1 or not 0 < self.cloud_min <= self.cloud_max:
            raise ValueError("Tỉ lệ di động / khoảng CLWC không hợp lệ.")
        if self.hap_altitude_m <= self.uav_altitude_m or self.move_m <= 0:
            raise ValueError("Độ cao hoặc bước di chuyển không hợp lệ.")
        if not (0 < self.uav_alt_min_m <= self.uav_altitude_m <= self.uav_alt_max_m < self.hap_altitude_m):
            raise ValueError("Khoảng độ cao UAV 3D không hợp lệ.")
        if self.move_z_m <= 0 or self.interference_factor < 0 or self.energy_penalty < 0 or not 0 <= self.fault_prob <= 1:
            raise ValueError("Tham số môi trường nâng cấp (move_z_m / interference / energy_penalty / fault_prob) không hợp lệ.")
        if self.relay_range_m <= 0 or self.relay_capacity_bps <= 0:
            raise ValueError("Tham số UAV-UAV Relay không hợp lệ.")
        if not 0 < self.beamwidth_deg < 180 or self.noise_figure_db < 0:
            raise ValueError("Tham số kênh truyền vật lý (beamwidth_deg / noise_figure_db) không hợp lệ.")
        if (self.dt_s <= 0 or self.carrier_freq_hz <= 0 or self.rf_bandwidth_hz <= 0
                or self.hap_bandwidth_hz <= 0 or self.ue_max_bw_hz <= 0 or self.sos_bw_weight < 1.0
                or self.user_qos_bps <= 0 or self.collision_dist_m <= 0 or self.fso_bandwidth_hz <= 0
                or self.cloud_thickness_km <= 0 or self.cloud_droplet_cm3 <= 0
                or self.battery_min_kj < 0 or self.battery_max_kj <= self.battery_min_kj
                or int(self.prolonged_outage_steps) < 1):
            raise ValueError("Tham số v2.0 (dt_s / RF / FSO / QoS / pin) không hợp lệ.")
        if min(self.cloud_grid,self.user_grid,self.batch_size,self.train_every,self.target_every,self.fso_samples) < 1:
            raise ValueError("Kích thước lưới và tham số huấn luyện phải dương.")
        if self.replay_size < self.batch_size or self.fso_samples < 2:
            raise ValueError("Replay size phải >= batch size; FSO samples phải >= 2.")
        if not self.hidden or any(int(x)!=x or x<1 for x in self.hidden):
            raise ValueError("hidden phải chứa kích thước lớp nguyên dương.")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon_min <= 1 or self.epsilon_decay_steps < 1:
            raise ValueError("Gamma/epsilon/lịch epsilon không hợp lệ.")
        if self.seed < 0 or self.learning_rate <= 0 or self.rate_threshold_bps <= 0:
            raise ValueError("Seed, learning rate hoặc threshold không hợp lệ.")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path=None):
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        return cls(**data).validate()

