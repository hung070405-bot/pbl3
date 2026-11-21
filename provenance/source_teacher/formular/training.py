
import os

from formular.vector_FSO import *

from formular.RF_Link import *

device = torch.device("cuda")
import torch.nn as nn
import torch.nn.functional as F

import torch
# Tham số mô phỏng
area_size = 1500
num_cells = 12
cell_size = 120
num_users = 200
num_uav = 3
H_OGS = 250
H_atm = 20000
radius = 250
num_steps = 300
STEP = 20

# DQN params
action_size = 5
batch_size = 64
gamma = 0.99
epsilon_start = 1.0
epsilon_min = 0.05
epsilon_decay = (epsilon_start - epsilon_min) / (3000 * 300 * 0.75)
learning_rate = 0.001


class Actor_UAV(nn.Module):

    def __init__(self, n_observations, n_actions):
        # Define the architecture of the DQN
        super(Actor_UAV, self).__init__()
        self.layer1 = nn.Linear(n_observations, 256)
        self.layer2 = nn.Linear(256, 128)
        self.layer3 = nn.Linear(128, 64)
        self.layer4 = nn.Linear(64, n_actions)


    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = F.relu(self.layer3(x))
        return self.layer4(x)

class Actor_HAP(nn.Module):
    def __init__(self, obs_dim, n_uav, P_total):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.out = nn.Linear(64, n_uav)
        self.P_total = P_total

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        weights = torch.softmax(self.out(x), dim=-1)
        P_alloc = self.P_total * weights

        return P_alloc

class Critic_CTDE(nn.Module):
    def __init__(self, state_dim, uav_action_dim, hap_action_dim):
        super().__init__()

        input_dim = state_dim + uav_action_dim + hap_action_dim

        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.q = nn.Linear(64, 1)

    def forward(self, state, uav_actions, hap_action):
        x = torch.cat([state, uav_actions, hap_action], dim=1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        return self.q(x)



#user
import numpy as np


def simulate_user_mobility(n_users, n_steps, center=750, distribution="normal", n_hotspot=1):
    """
    Simulate user mobility over multiple steps, with only 20% of users moving.
    Movement is continuous based on speed and direction, similar to update_pos_GU in version 1.

    Args:
        n_users (int): Number of users.
        n_steps (int): Number of time steps.
        center (float): Half of the area size (default=750 for area_size=1500).
        distribution (str): User distribution type ("normal" or "uniform").
        n_hotspot (int): Number of hotspots for normal distribution.

    Returns:
        positions: np.ndarray of shape (n_users, n_steps, 2)
    """
    # Initialize arrays
    positions = np.zeros((n_users, n_steps, 2))
    n_mobile = int(0.2 * n_users)  # 20% of users move
    mobile_indices = np.random.choice(n_users, n_mobile, replace=False)
    static_indices = [i for i in range(n_users) if i not in mobile_indices]

    # Parameters for movement (from update_pos_GU)
    alpha = 0.5
    s_avr = 0.67  # Average speed in m/s
    delta_t = 1.0  # Time step duration

    # Initialize speed and direction for mobile users
    speeds = np.zeros(n_users)
    directions = np.random.uniform(0, 360, n_users)  # Current direction
    d_avr = directions.copy()  # Average direction

    # Generate initial positions (same as pos_GU_gen in version 1)
    if distribution == "normal":
        if n_hotspot > 1:
            spot_centers = []
            for _ in range(n_hotspot):
                mean = np.random.uniform(300, center * 2 - 300, 2)
                spot_centers.append(mean)

            spot_users = [0]
            while any(np.array(spot_users) <= 0):
                nums = np.random.normal(n_users // n_hotspot, 20, size=n_hotspot)
                spot_users = [int(num) for num in nums]
                spot_users[-1] = n_users - sum(spot_users[:-1])

            idx = 0
            for i in range(n_hotspot):
                count = spot_users[i]
                group = np.arange(idx, idx + count)
                init_pos = np.random.normal(spot_centers[i], 200, (count, 2))
                positions[group, 0, :] = init_pos
                idx += count
        else:
            mean = np.random.uniform(300, center * 2 - 300, 2)
            positions[:, 0, :] = np.random.normal(mean, 300, (n_users, 2))
    elif distribution == "uniform":
        positions[:, 0, :] = np.random.uniform(0, center * 2, (n_users, 2))

    # Clip initial positions to boundaries
    positions[:, 0, :] = np.clip(positions[:, 0, :], 0, center * 2)

    # Copy initial positions for static users across all steps
    positions[static_indices, :, :] = positions[static_indices, 0, :][:, None, :]

    # Update positions for mobile users
    for t in range(1, n_steps):
        positions[:, t, :] = positions[:, t - 1, :].copy()  # Copy previous positions
        for i in mobile_indices:
            # Update speed and direction
            s_x = np.random.normal(0, 1)
            d_x = np.random.normal(0, 45)
            speeds[i] = alpha * speeds[i] + (1 - alpha) * s_avr + np.sqrt(1 - alpha ** 2) * s_x
            directions[i] = alpha * directions[i] + (1 - alpha) * d_avr[i] + np.sqrt(1 - alpha ** 2) * d_x

            # Calculate new position
            x_i = positions[i, t - 1, 0] + speeds[i] * np.cos(np.radians(directions[i])) * delta_t
            y_i = positions[i, t - 1, 1] + speeds[i] * np.sin(np.radians(directions[i])) * delta_t

            # Handle boundaries by changing average direction (d_avr)
            if x_i > center * 2 and y_i > center * 2:
                d_avr[i] = 225
                x_i = center * 2
                y_i = center * 2
            elif x_i > center * 2 and y_i < 0:
                d_avr[i] = 135
                x_i = center * 2
                y_i = 0
            elif x_i < 0 and y_i < 0:
                d_avr[i] = 45
                x_i = 0
                y_i = 0
            elif x_i < 0 and y_i > center * 2:
                d_avr[i] = 315
                x_i = 0
                y_i = center * 2
            elif x_i > center * 2:
                x_i = center * 2
                d_avr[i] = 180
            elif x_i < 0:
                x_i = 0
                d_avr[i] = 0
            elif y_i > center * 2:
                y_i = center * 2
                d_avr[i] = 270
            elif y_i < 0:
                y_i = 0
                d_avr[i] = 90

            positions[i, t, :] = [x_i, y_i]

    return positions

def build_user_heatmap(user_positions_t, area_size=1500, cell_size=250):
    num_cells = area_size // cell_size
    heatmap = np.zeros((num_cells, num_cells))
    for x, y in user_positions_t:
        col = int(x // cell_size)
        row = int(y // cell_size)
        if col == num_cells:
            col -= 1
        if row == num_cells:
            row -= 1
        if 0 <= row < num_cells and 0 <= col < num_cells:
            heatmap[row, col] += 1

    heatmap = heatmap / np.max(heatmap) if np.max(heatmap) > 0 else heatmap
    return heatmap
#cloud
import torch
import torch.nn.functional as F

import torch

MIN_POINTS = 4

def get_full_cloud_torch(cloud_size = 6, clwc_range = [0.5, 7.5], device='cpu'):
    n_cloud = 5
    full_cloud = torch.ones((cloud_size, cloud_size * n_cloud), device=device) * MIN_POINTS

    centers = torch.rand(n_cloud, device=device) * cloud_size

    for i, center in enumerate(centers):
        # 225 điểm mây quanh mỗi tâm
        points = torch.randn((225, 2), device=device) * 1.5 + center

        points[:, 1] += i * cloud_size

        # Clip các điểm ra ngoài vùng [0, width]
        points[:, 0] = torch.clamp(points[:, 0], 0, cloud_size - 1)
        points[:, 1] = torch.clamp(points[:, 1], 0, cloud_size * n_cloud - 1)

        # Chuyển về int index để cập nhật full_cloud
        x = points[:, 0].long()
        y = points[:, 1].long()

        full_cloud.index_put_((x, y), torch.ones_like(x, dtype=full_cloud.dtype), accumulate=True)

    full_cloud = clwc_range[1] * MIN_POINTS / full_cloud
    # Giả sử cloud_map là tensor có shape (H, W)
    cloud_map = full_cloud.unsqueeze(0).unsqueeze(0)  # thêm batch & channel -> (1, 1, H, W)

    # Interpolate
    upscaled_cloud = F.interpolate(cloud_map, size=(1500, 7500), mode='nearest')


    return upscaled_cloud

def get_clwc_map(t, cloud_map):
    num_cells = 10         # 10x10 cell
    cell_size = 150        # mỗi cell là 150x150
    region_size = num_cells * cell_size  # 1500

    shift = int(10 * t)
    width = cloud_map.shape[1]

    if shift + region_size <= width:
        # Trường hợp đủ dài, cắt bình thường
        region = cloud_map[:, shift : shift + region_size]
    else:
        # Wrap-around: phần đầu + phần cuối
        end_part = cloud_map[:, shift:]
        start_part = cloud_map[:, :region_size - (width - shift)]
        region = np.concatenate([end_part, start_part], axis=1)

    # Chia thành ô 10x10 và tính trung bình
    clwc = np.zeros((num_cells, num_cells))
    for i in range(num_cells):
        for j in range(num_cells):
            cell = region[i * cell_size:(i + 1) * cell_size,
                          j * cell_size:(j + 1) * cell_size]
            clwc[i, j] = np.mean(cell) if cell.size > 0 else 0

    clwc = clwc / 7.5
    return region, clwc



def build_observations_vector(uav_pos, user_pos, clwc_map, alpha, beta, area_size=1500, num_cells=12):
    obs_list = []

    uav_xy_norm = uav_pos[:, :2] / area_size

    for i in range(num_uav):
        other_idx = [j for j in range(num_uav) if j != i]
        vector = np.concatenate([uav_xy_norm[i], uav_xy_norm[other_idx].flatten()])

        served_mask = (alpha[:, i] == 1) | (beta == 1)
        served_users_xy = user_pos[served_mask]
        user_heat = build_user_heatmap(served_users_xy, area_size=area_size)
        obs_vector = np.concatenate([vector, user_heat.flatten(), clwc_map.flatten()])
        obs_list.append(obs_vector)

    obs_batch = np.stack(obs_list, axis=0).astype(np.float32)
    return torch.tensor(obs_batch, device=device)


# Di chuyển UAV
def move_uavs(uav_pos, actions):
    moved = uav_pos.copy().astype(np.float32)
    for i, a in enumerate(actions):
        if a == 0: moved[i][0] += STEP
        elif a == 1: moved[i][0] -= STEP
        elif a == 2: moved[i][1] += STEP
        elif a == 3: moved[i][1] -= STEP
        elif a == 4: pass
        moved[i][0] = np.clip(moved[i][0], 0, area_size - 1)
        moved[i][1] = np.clip(moved[i][1], 0, area_size - 1)
        # moved[i][2] = H_OGS
    return moved



# def user_association_and_reward_opti(uav_pos, user_pos_np, clwc_map_t, HAP_position, actions, t, device="cuda"):
#     import torch, numpy as np, time
#     from torch import sqrt

#     with torch.no_grad():
#         t0 = time.time()

#         num_users = user_pos_np.shape[0]
#         num_uav = uav_pos.shape[0]

#         if user_pos_np.shape[1] == 2:
#             user_pos_np = np.hstack([user_pos_np, np.zeros((num_users, 1))])

#         HAP_pos_torch = torch.tensor(HAP_position, dtype=torch.float32, device=device)
#         if not isinstance(user_pos_np, torch.Tensor):
#             user_pos = torch.tensor(user_pos_np, dtype=torch.float32, device=device)
#         else:
#             user_pos = user_pos_np.detach().to(torch.float32).to(device)

#         if not isinstance(uav_pos, torch.Tensor):
#             uav_pos_torch = torch.tensor(uav_pos, dtype=torch.float32, device=device)
#         else:
#             uav_pos_torch = uav_pos.detach().to(torch.float32).to(device)

#         if not isinstance(clwc_map_t, torch.Tensor):
#             clwc_map_torch = torch.tensor(clwc_map_t, dtype=torch.float32, device=device)
#         else:
#             clwc_map_torch = clwc_map_t.detach().to(torch.float32).to(device)

#         Rthres = torch.tensor(0.6e9, device=device)
#         w, p = 0.3, 0.5

#         x_idx = uav_pos_torch[:, 0].long().clamp(0, clwc_map_torch.shape[1] - 1)
#         y_idx = uav_pos_torch[:, 1].long().clamp(0, clwc_map_torch.shape[0] - 1)
#         Lc = clwc_map_torch[y_idx, x_idx]

#         CFSO = compute_avg_fso_capacity_torch(
#             x_h=HAP_pos_torch[0], y_h=HAP_pos_torch[1], z_h=HAP_pos_torch[2],
#             x_uav=uav_pos_torch[:, 0], y_uav=uav_pos_torch[:, 1], z_uav=uav_pos_torch[:, 2],
#             Lc=Lc, H_cl=torch.tensor(2000.0, device=device), PARAMS=PARAMS, device=device
#         )

#         cfso_remaining = CFSO.clone().cpu().numpy()

#         dists = torch.norm(user_pos[:, :2].unsqueeze(1) - uav_pos_torch[:, :2], dim=2)
#         in_range = dists <= radius
#         all_uav_rates = cal_R_UAV_batch(user_pos, uav_pos_torch)
#         hap_rates = cal_R_HAP_batch(user_pos, HAP_pos_torch)
#         better_than_HAP = all_uav_rates > hap_rates.unsqueeze(1)
#         valid = in_range & better_than_HAP
#         valid = valid.clone().cpu().numpy()
#         all_uav_rates_2 = all_uav_rates.clone().cpu().numpy()

#         alpha = np.zeros((num_users, num_uav), dtype=np.float32)
#         beta = np.ones(num_users, dtype=np.float32)
#         RUAV = np.zeros(num_uav, dtype=np.float32)

#         for n in range(num_users):
#             candidates = np.where(valid[n])[0]
#             if candidates.size == 0:
#                 continue
#             rates = all_uav_rates_2[n, candidates]
#             sorted_idx = np.argsort(rates)[::-1]

#             for idx in sorted_idx:
#                 uav_idx = candidates[idx]
#                 rate = rates[idx]
#                 if cfso_remaining[uav_idx] >= rate:
#                     alpha[n, uav_idx] = 1
#                     beta[n] = 0
#                     RUAV[uav_idx] += rate
#                     cfso_remaining[uav_idx] -= rate
#                     break

#         RUAV = torch.from_numpy(RUAV).to(device)
#         delta = uav_pos_torch[:, :2].unsqueeze(1) - uav_pos_torch[:, :2].unsqueeze(0)
#         dists_uav = torch.norm(delta, dim=2)
#         overlaps = (dists_uav < 2 * radius) & (~torch.eye(num_uav, device=device, dtype=torch.bool))
#         nc = overlaps.sum(dim=1)
#         total_rate = torch.sum(RUAV)
#         total_capac = torch.sum(CFSO)
#         thres = 3 * Rthres
#         sqrt_sum = torch.sqrt((total_rate * total_capac / thres ** 2))
#         r_global = sqrt_sum - (0.0 if torch.all(RUAV > Rthres) else 1.0)

#         sqrt_term = torch.sqrt((RUAV / Rthres) * (CFSO / Rthres))
#         r_local = torch.where(RUAV > Rthres, sqrt_term - nc * p, sqrt_term - nc * p - 1)

#         r_total = w * r_global + (1 - w) * r_local
#         rewards = r_total.tolist()
#         print(f"RUAV {RUAV}, CFSO {CFSO}")
#         return rewards, alpha, beta, RUAV.cpu().numpy()



def perform_user_association(uav_pos, user_pos_np, clwc_map_t, HAP_position, device="cuda"):
    """
    Perform user association based on valid UAV range and capacity.
    
    Args:
        uav_pos: UAV positions (numpy or tensor)
        user_pos_np: User positions (numpy array)
        clwc_map_t: Cloud map (numpy or tensor)
        HAP_position: HAP position (numpy or list)
        device: Device to use (cuda/cpu)
    
    Returns:
        alpha: User-UAV association matrix (num_users, num_uav)
        beta: HAP association indicator (num_users,)
        RUAV: Total rate per UAV (num_uav,)
        CFSO: FSO capacity per UAV (num_uav,)
        uav_pos_torch: UAV positions as tensor
    """
    import torch, numpy as np

    with torch.no_grad():
        num_users = user_pos_np.shape[0]
        num_uav = uav_pos.shape[0]

        if user_pos_np.shape[1] == 2:
            user_pos_np = np.hstack([user_pos_np, np.zeros((num_users, 1))])

        HAP_pos_torch = torch.tensor(HAP_position, dtype=torch.float32, device=device)
        if not isinstance(user_pos_np, torch.Tensor):
            user_pos = torch.tensor(user_pos_np, dtype=torch.float32, device=device)
        else:
            user_pos = user_pos_np.detach().to(torch.float32).to(device)

        if not isinstance(uav_pos, torch.Tensor):
            uav_pos_torch = torch.tensor(uav_pos, dtype=torch.float32, device=device)
        else:
            uav_pos_torch = uav_pos.detach().to(torch.float32).to(device)

        if not isinstance(clwc_map_t, torch.Tensor):
            clwc_map_torch = torch.tensor(clwc_map_t, dtype=torch.float32, device=device)
        else:
            clwc_map_torch = clwc_map_t.detach().to(torch.float32).to(device)

        # Calculate FSO capacity
        x_idx = uav_pos_torch[:, 0].long().clamp(0, clwc_map_torch.shape[1] - 1)
        y_idx = uav_pos_torch[:, 1].long().clamp(0, clwc_map_torch.shape[0] - 1)
        Lc = clwc_map_torch[y_idx, x_idx]

        CFSO = compute_avg_fso_capacity_torch(
            x_h=HAP_pos_torch[0], y_h=HAP_pos_torch[1], z_h=HAP_pos_torch[2],
            x_uav=uav_pos_torch[:, 0], y_uav=uav_pos_torch[:, 1], z_uav=uav_pos_torch[:, 2],
            Lc=Lc, H_cl=torch.tensor(2000.0, device=device), PARAMS=PARAMS, device=device
        )

        cfso_remaining = CFSO.clone().cpu().numpy()

        # Calculate distances and check validity
        dists = torch.norm(user_pos[:, :2].unsqueeze(1) - uav_pos_torch[:, :2], dim=2)
        in_range = dists <= radius
        all_uav_rates = cal_R_UAV_batch(user_pos, uav_pos_torch)
        hap_rates = cal_R_HAP_batch(user_pos, HAP_pos_torch)
        better_than_HAP = all_uav_rates > hap_rates.unsqueeze(1)
        valid = in_range & better_than_HAP
        valid = valid.clone().cpu().numpy()
        all_uav_rates_2 = all_uav_rates.clone().cpu().numpy()

        # Perform user association
        alpha = np.zeros((num_users, num_uav), dtype=np.float32)
        beta = np.ones(num_users, dtype=np.float32)
        RUAV = np.zeros(num_uav, dtype=np.float32)

        for n in range(num_users):
            candidates = np.where(valid[n])[0]
            if candidates.size == 0:
                continue
            rates = all_uav_rates_2[n, candidates]
            sorted_idx = np.argsort(rates)[::-1]

            for idx in sorted_idx:
                uav_idx = candidates[idx]
                rate = rates[idx]
                if cfso_remaining[uav_idx] >= rate:
                    alpha[n, uav_idx] = 1
                    beta[n] = 0
                    RUAV[uav_idx] += rate
                    cfso_remaining[uav_idx] -= rate
                    break

        return alpha, beta, RUAV, CFSO, uav_pos_torch


def calculate_rewards(RUAV, CFSO, uav_pos_torch, radius, Rthres=0.6e9, w=0.3, p=0.5, device="cuda"):
    """
    Calculate rewards based on user association results.
    
    Args:
        RUAV: Total rate per UAV (numpy array or tensor)
        CFSO: FSO capacity per UAV (tensor)
        uav_pos_torch: UAV positions as tensor
        radius: UAV communication radius
        Rthres: Rate threshold
        w: Global reward weight
        p: Overlap penalty
        device: Device to use (cuda/cpu)
    
    Returns:
        rewards: List of rewards for each UAV
    """
    import torch

    with torch.no_grad():
        num_uav = CFSO.shape[0]
        
        if not isinstance(RUAV, torch.Tensor):
            RUAV = torch.from_numpy(RUAV).to(device)
        if not isinstance(Rthres, torch.Tensor):
            Rthres = torch.tensor(Rthres, device=device)
        
        # Calculate UAV overlaps
        delta = uav_pos_torch[:, :2].unsqueeze(1) - uav_pos_torch[:, :2].unsqueeze(0)
        dists_uav = torch.norm(delta, dim=2)
        overlaps = (dists_uav < 2 * radius) & (~torch.eye(num_uav, device=device, dtype=torch.bool))
        nc = overlaps.sum(dim=1)
        
        # Calculate global reward
        total_rate = torch.sum(RUAV)
        total_capac = torch.sum(CFSO)
        thres = 3 * Rthres
        sqrt_sum = torch.sqrt((total_rate * total_capac / thres ** 2))
        r_global = sqrt_sum - (0.0 if torch.all(RUAV > Rthres) else 1.0)

        # Calculate local rewards
        sqrt_term = torch.sqrt((RUAV / Rthres) * (CFSO / Rthres))
        r_local = torch.where(RUAV > Rthres, sqrt_term - nc * p, sqrt_term - nc * p - 1)

        # Calculate total rewards
        r_total = w * r_global + (1 - w) * r_local
        rewards = r_total.tolist()
        
        return rewards


def user_association_and_reward_opti(uav_pos, user_pos_np, clwc_map_t, HAP_position, actions, t, device="cuda"):
    """
    Perform both user association and reward calculation.
    
    Args:
        uav_pos: UAV positions
        user_pos_np: User positions
        clwc_map_t: Cloud map
        HAP_position: HAP position
        actions: Actions taken (not used in this function)
        t: Time step (not used in this function)
        device: Device to use (cuda/cpu)
    
    Returns:
        rewards: List of rewards for each UAV
        alpha: User-UAV association matrix
        beta: HAP association indicator
        RUAV: Total rate per UAV
    """
    # Perform user association
    alpha, beta, RUAV, CFSO, uav_pos_torch = perform_user_association(
        uav_pos, user_pos_np, clwc_map_t, HAP_position, device=device
    )
    
    # Calculate rewards
    rewards = calculate_rewards(RUAV, CFSO, uav_pos_torch, radius, device=device)
    
    print(f"RUAV {RUAV}, CFSO {CFSO}")
    return rewards, alpha, beta, RUAV

