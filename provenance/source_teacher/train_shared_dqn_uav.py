import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import os
from formular.vector_FSO import *
from formular.RF_Link import *

# Thiết lập thiết bị
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tham số mô phỏng
area_size = 1500
num_cells = 12
cell_size = 120  # Kích thước ô 120 m
num_users = 200
num_uav = 3
H_OGS = 250
H_atm = 20000
radius = 250
num_steps = 300
STEP = 20

# Tham số DQN
state_size_vector = 2 + 2 * (num_uav - 1) + 2 + 1  # 9 với num_uav=3
state_size = state_size_vector + 2 * 12 * 12  # 9 + 288 = 297 (dùng tensor 4D)
action_size = 5
batch_size = 64
gamma = 0.99
epsilon_start = 1.0
epsilon_min = 0.1
epsilon_decay = 0.99
learning_rate = 0.001
target_update = 5

# Mạng DQN với CNN
class QNetwork(nn.Module):
    def __init__(self, state_size_vector, heatmap_size=(12, 12), num_uav=3, action_size=5):
        super(QNetwork, self).__init__()

        # Phần CNN cho heatmap [batch_size, 2, 12, 12]
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # 12x12 -> 6x6 -> 3x3
        self.conv_output_size = 32 * 3 * 3  # 288

        # Phần fully connected cho vector
        self.fc_input_size = state_size_vector  # 9
        self.fc1_vector = nn.Linear(self.fc_input_size, 64)

        # Kết hợp đầu ra CNN và vector
        self.fc1 = nn.Linear(self.conv_output_size + 64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        batch_size = x.size(0)

        # Tách vector (9 chiều) từ các kênh đầu tiên và heatmap từ các kênh còn lại
        vector = x[:, :self.fc_input_size, 0, 0]  # [batch_size, 9]
        heatmap = x[:, self.fc_input_size:, :, :]  # [batch_size, 2, 12, 12]

        # CNN cho heatmap
        x_heatmap = F.relu(self.conv1(heatmap))
        x_heatmap = self.pool(x_heatmap)  # [batch_size, 16, 6, 6]
        x_heatmap = F.relu(self.conv2(x_heatmap))
        x_heatmap = self.pool(x_heatmap)  # [batch_size, 32, 3, 3]
        x_heatmap = x_heatmap.view(batch_size, -1)  # [batch_size, 32*3*3 = 288]

        # Fully connected cho vector
        x_vector = F.relu(self.fc1_vector(vector))  # [batch_size, 64]

        # Kết hợp hai nhánh
        x = torch.cat((x_heatmap, x_vector), dim=1)  # [batch_size, 288 + 64]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# Hàm tạo heatmap người dùng
def build_user_heatmap(user_positions_t, area_size=1500, num_cells=12):
    cell_size = area_size // num_cells
    heatmap = np.zeros((num_cells, num_cells))
    for x, y in user_positions_t:
        col = int(x // cell_size)
        row = int(y // cell_size)
        if 0 <= row < num_cells and 0 <= col < num_cells:
            heatmap[row, col] += 1
    heatmap = heatmap / np.max(heatmap) if np.max(heatmap) > 0 else heatmap
    return heatmap  # Trả về ma trận 12x12

# Hàm tạo heatmap đám mây
def get_clwc_map(t, cloud_map):
    shift = int(8 * t)
    max_shift = cloud_map.shape[1] - 1440
    shift = min(shift, max_shift)
    region = cloud_map[:, shift:shift + 1440]

    clwc = np.zeros((num_cells, num_cells))
    for i in range(num_cells):
        for j in range(num_cells):
            cell = region[i * cell_size:(i + 1) * cell_size, j * cell_size:(j + 1) * cell_size]
            clwc[i, j] = np.mean(cell) if cell.size > 0 else 0
    clwc = clwc / np.max(clwc) if np.max(clwc) > 0 else clwc
    return region, clwc  # Trả về ma trận 12x12

# Hàm tạo không gian trạng thái
def build_observation(i, uav_pos, user_pos, clwc_map):
    uav_xy = uav_pos[i][:2] / area_size  # 2 chiều
    other_uavs_xy = np.concatenate([uav_pos[j][:2] / area_size for j in range(num_uav) if j != i])  # 2*(num_uav-1) chiều
    mean_user = np.mean(user_pos, axis=0) / area_size  # 2 chiều
    dist_to_boundary = np.min([uav_pos[i][0], area_size - uav_pos[i][0], uav_pos[i][1], area_size - uav_pos[i][1]]) / area_size  # 1 chiều
    user_heat = build_user_heatmap(user_pos)  # 12x12
    clwc_heat = clwc_map  # 12x12

    # Kiểm tra kích thước heatmap
    if user_heat.shape != (12, 12) or clwc_heat.shape != (12, 12):
        raise ValueError(f"Heatmap shape mismatch: user_heat {user_heat.shape}, clwc_heat {clwc_heat.shape}")

    # Tạo vector và heatmap
    vector = np.concatenate([uav_xy, other_uavs_xy, mean_user, [dist_to_boundary]])  # [9]
    heatmap = np.stack([user_heat, clwc_heat], axis=0)  # [2, 12, 12]

    # Reshape vector thành [1, 9, 1, 1] và pad để khớp [1, 9, 12, 12], sau đó thêm heatmap
    vector_tensor = np.pad(np.reshape(vector, (1, 9, 1, 1)), ((0, 0), (0, 0), (0, 11), (0, 11)), mode='constant')  # [1, 9, 12, 12]
    obs = np.concatenate([vector_tensor, heatmap[np.newaxis, :, :, :]], axis=1)  # [1, 11, 12, 12]

    return torch.tensor(obs, dtype=torch.float32).to(device)

# Hàm di chuyển UAV
def move_uavs(uav_pos, actions):
    moved = uav_pos.copy().astype(np.float32)
    for i, a in enumerate(actions):
        if a == 0:
            moved[i][0] += STEP
        elif a == 1:
            moved[i][0] -= STEP
        elif a == 2:
            moved[i][1] += STEP
        elif a == 3:
            moved[i][1] -= STEP
        moved[i][0] = np.clip(moved[i][0], 0, area_size - 1)
        moved[i][1] = np.clip(moved[i][1], 0, area_size - 1)
        moved[i][2] = H_OGS
    return moved

def user_association_and_reward_torch(uav_pos, user_pos_np, clwc_map_t, HAP_position, actions, t, device="cuda"):
    num_users = user_pos_np.shape[0]
    num_uav = uav_pos.shape[0]

    if user_pos_np.shape[1] == 2:
        user_pos_np = np.hstack([user_pos_np, np.zeros((num_users, 1))])

    user_pos = torch.tensor(user_pos_np, dtype=torch.float32, device=device)
    uav_pos_torch = torch.tensor(uav_pos, dtype=torch.float32, device=device)
    HAP_pos_torch = torch.tensor(HAP_position, dtype=torch.float32, device=device)

    # Constants
    c1, c2 = 5.56e-10, 1.67e-9
    p = 2.0
    Rthres = 1.8e8
    w = 0.5

    # --- CLWC
    clwc_map_torch = torch.tensor(clwc_map_t, dtype=torch.float32, device=device).reshape(num_cells, num_cells)
    x_idx = (uav_pos_torch[:, 0] / cell_size).long().clamp(0, num_cells - 1)
    y_idx = (uav_pos_torch[:, 1] / cell_size).long().clamp(0, num_cells - 1)
    Lc = clwc_map_torch[y_idx, x_idx]

    # --- FSO Capacity
    cfso_caps = compute_avg_fso_capacity_torch(
        x_h=HAP_pos_torch[0].expand(num_uav),
        y_h=HAP_pos_torch[1].expand(num_uav),
        z_h=HAP_pos_torch[2].expand(num_uav),
        x_uav=uav_pos_torch[:, 0],
        y_uav=uav_pos_torch[:, 1],
        z_uav=uav_pos_torch[:, 2],
        Lc=Lc,
        H_cl=torch.full((num_uav,), 2000.0, device=device)
    )
    cfso_remaining = cfso_caps.clone()

    # --- Tính toán khoảng cách, coverage và rates
    dists = torch.norm(user_pos[:, :2].unsqueeze(1) - uav_pos_torch[:, :2].unsqueeze(0), dim=2)
    in_range = dists <= radius
    all_uav_rates = cal_R_UAV_batch(user_pos, uav_pos_torch)
    hap_rates = cal_R_HAP_batch(user_pos, HAP_pos_torch)
    better_than_HAP = all_uav_rates > hap_rates.unsqueeze(1)
    valid = in_range & better_than_HAP

    # --- Khởi tạo gán
    alpha = torch.zeros((num_users, num_uav), dtype=torch.float32, device=device)
    beta = torch.ones(num_users, dtype=torch.float32, device=device)
    RUAV = torch.zeros(num_uav, dtype=torch.float32, device=device)

    # --- Gán từng user theo greedy
    for n in range(num_users):
        candidates = torch.where(valid[n])[0]
        if len(candidates) == 0:
            continue

        rates = all_uav_rates[n, candidates]
        sorted_rates, sorted_idx = torch.sort(rates, descending=True)
        for idx in sorted_idx:
            uav_idx = candidates[idx]
            rate = sorted_rates[idx]
            if cfso_remaining[uav_idx] >= rate:
                alpha[n, uav_idx] = 1
                beta[n] = 0
                RUAV[uav_idx] += rate
                cfso_remaining[uav_idx] -= rate
                break

    CFSO = cfso_caps.clone()

    if t == 200:
        print(f"RUAV {RUAV}")
        print(f"CFSO {CFSO}")

    # --- Overlap penalty
    nc = torch.zeros(num_uav, device=device)
    for i in range(num_uav):
        for j in range(i + 1, num_uav):
            dist = torch.norm(uav_pos_torch[i, :2] - uav_pos_torch[j, :2])
            if dist <= 2 * radius:
                nc[i] += 1
                nc[j] += 1

    # --- Boundary penalty
    boundary_penalty = torch.zeros(num_uav, device=device)
    margin = 200
    for i in range(num_uav):
        x, y = uav_pos_torch[i, 0], uav_pos_torch[i, 1]
        dist_to_boundary = torch.min(torch.tensor([x, area_size - x, y, area_size - y], device=device))
        dists_i = torch.norm(user_pos[:, :2] - uav_pos_torch[i, :2], dim=1)
        users_in_range = torch.sum(dists_i <= radius).item()
        if dist_to_boundary < margin:
            penalty_factor = 100.0 if dist_to_boundary < 100 else 50.0
            if users_in_range < 5:
                boundary_penalty[i] = -penalty_factor * (margin - dist_to_boundary) / margin
            elif users_in_range < 10:
                boundary_penalty[i] = -0.5 * penalty_factor * (margin - dist_to_boundary) / margin
            else:
                boundary_penalty[i] = -0.1 * penalty_factor * (margin - dist_to_boundary) / margin

    # --- Stay penalty
    stay_penalty = torch.tensor([
        -10.0 if (a == 4 and
                  torch.min(torch.tensor([uav_pos_torch[i, 0], area_size - uav_pos_torch[i, 0],
                                         uav_pos_torch[i, 1], area_size - uav_pos_torch[i, 1]], device=device)) < margin and
                  torch.sum(torch.norm(user_pos[:, :2] - uav_pos_torch[i, :2], dim=1) <= radius).item() < 5)
        else -0.1
        for i, a in enumerate(actions)
    ], dtype=torch.float32, device=device)

    # --- Reward tính toán
    sqrt_sum = torch.sum(torch.sqrt(RUAV * CFSO.clamp(min=1e-9)))
    r_global = c1 * sqrt_sum - (0 if torch.all(RUAV >= Rthres) else 1)
    sqrt_term = torch.sqrt(RUAV * CFSO.clamp(min=1e-9))
    r_local = torch.where(
        RUAV >= Rthres,
        c2 * sqrt_term - nc * p - boundary_penalty,
        c2 * sqrt_term - nc * p - 1 - boundary_penalty
    )
    r_total = w * r_global + (1 - w) * r_local + stay_penalty
    rewards = r_total.tolist()

    return rewards, alpha.cpu().numpy(), beta.cpu().numpy(), RUAV.cpu().numpy()


# Hàm mô phỏng di động người dùng
def simulate_user_mobility():
    alpha = 0.85
    mean_speed = 1
    std_speed = 0.2
    mean_direction = np.pi / 4
    std_direction = np.pi / 8
    num_mobile = int(0.2 * num_users)

    positions = np.zeros((num_users, num_steps, 2), dtype=np.float32)
    speeds = np.zeros((num_users, num_steps))
    directions = np.zeros((num_users, num_steps))
    mean_positions = np.random.uniform(300, 1200, size=(num_users, 2))

    for n in range(num_users):
        positions[n, 0] = np.clip(np.random.normal(loc=mean_positions[n], scale=300), 0, 1499)
        if n < num_mobile:
            speeds[n, 0] = np.random.normal(loc=mean_speed, scale=std_speed)
            directions[n, 0] = np.random.normal(loc=mean_direction, scale=std_direction)

    for t in range(1, num_steps):
        for n in range(num_mobile):
            sr = np.random.normal(0, std_speed)
            dr = np.random.normal(0, std_direction)
            speeds[n, t] = alpha * speeds[n, t-1] + (1-alpha) * mean_speed + np.sqrt(1-alpha**2) * sr
            directions[n, t] = alpha * directions[n, t-1] + (1-alpha) * mean_direction + np.sqrt(1-alpha**2) * dr
            dx = speeds[n, t] * np.cos(directions[n, t])
            dy = speeds[n, t] * np.sin(directions[n, t])
            positions[n, t] = np.clip(positions[n, t-1] + [dx, dy], 0, 1499)
        for n in range(num_mobile, num_users):
            positions[n, t] = positions[n, 0]

    return positions
