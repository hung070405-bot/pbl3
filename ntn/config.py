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

    def validate(self):
        if self.uavs != 3:
            raise ValueError("Bản thực nghiệm này cố định 3 UAV để so sánh đúng reward gốc.")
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

