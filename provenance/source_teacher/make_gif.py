import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
import os
from formular.training import *
from tqdm import trange
from sklearn.cluster import KMeans

# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"

import time
import os
import torch
import pickle

def get_full_cloud_torch(cloud_size = 6, clwc_range = [0.5, 7.5], device='cpu'):
    n_cloud = 8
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
    upscaled_cloud = F.interpolate(cloud_map, size=(1500, 12000), mode='nearest')


    return upscaled_cloud

n_test_steps = 900
#khởi tạo môi trường
cloud_map = get_full_cloud_torch().squeeze().cpu().numpy()
user_positions = simulate_user_mobility(200, n_test_steps)
uav_pos = np.zeros((num_uav, 3), dtype=np.float32)
num_cells_x = 10  # 1500 / 150 ≈ 10
num_cells_y = 8   # 1500 / 187.5 ≈ 8
cell_size_x = area_size / num_cells_x  # 150
cell_size_y = area_size / num_cells_y  # 187.5
for i in range(num_uav):
    uav_pos[i, 0] = 0
    uav_pos[i, 1] = 0
    uav_pos[i, 2] = H_OGS
HAP_position = np.array([area_size / 2, area_size / 2, H_atm], dtype=np.float32)
import formular.testing_multi_true as multi_true_test
#multi_true
RUAV_multi_true, CFSO_multi_true, uav_traj, alpha_all, beta_all = multi_true_test.evaluate_trained_policy(
    QNetwork=QNetwork,
    action_size=action_size,
    device=device,
    num_uav=num_uav,
    num_steps=n_test_steps,
    uav_pos_init=uav_pos,
    user_positions=user_positions,
    cloud_map=cloud_map,
    HAP_position=HAP_position,
    episode_to_load=2500,
    save_dir="./save/good/multi_true_cloud"
)


import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

# ==== Tham số ==== #
frame_size = 1500
scroll_per_step = 10
radius = 250
colors = ['blue', 'green', 'red']
unserved_color = 'orange'
save_path = "cloud_uav_user.gif"
uav_traj = np.array(uav_traj)
# ==== Shape ==== #
n_users = user_positions.shape[0]
n_steps = user_positions.shape[1]
num_uav = uav_traj.shape[1]

# ==== Khởi tạo hình ==== #
# ==== Khởi tạo hình ==== #
fig, ax = plt.subplots(figsize=(6, 6))

# Hiển thị ảnh mây ban đầu (frame 0)
x_start = 0
x_end = 1500
initial_cloud = cloud_map[:, x_start:x_end]
im = ax.imshow(initial_cloud, cmap=cm.Greys, origin='lower', extent=[x_start, x_end, 0, 1500],
               vmin=0, vmax=8, alpha=0.8, zorder=0)

# Scatter user và UAV
sc_users = ax.scatter([], [], s=6, zorder=3)
sc_uavs = ax.scatter([], [], s=50, marker='^', zorder=4)

# Thiết lập trục
ax.set_xlim(0, 1500)
ax.set_ylim(0, 1500)
ax.set_title("Cloud + UAV + Users")
ax.grid(True)

# Vòng tròn phủ sóng
coverage_circles = [Circle((0, 0), radius, fill=False, linestyle='--', edgecolor=c, zorder=2) for c in colors]
for c in coverage_circles:
    ax.add_patch(c)

# ==== Hàm update mỗi frame ==== #
def update(frame):
    ax.set_title(f"Step {frame}")
    x_start = 10 * frame
    x_end = x_start + 1500

    # --- Mây --- #
    cloud_slice = cloud_map[:, x_start:x_end]  # (1500, 1500)
    im.set_data(cloud_slice)

    # --- UAV --- #
    uav_pos = uav_traj[frame][:, :2]
    sc_uavs.set_offsets(uav_pos)

    # Cập nhật vòng tròn phủ sóng
    for i in range(num_uav):
        coverage_circles[i].center = uav_pos[i]

    # --- Người dùng --- #
    alpha = alpha_all[frame]       # (n_users, num_uav)
    beta = beta_all[frame]         # (n_users,)
    user_pos = user_positions[:, frame, :2]

    user_colors = []
    for u in range(n_users):
        if beta[u] == 1:
            user_colors.append(unserved_color)
        else:
            assigned = np.argmax(alpha[u])
            user_colors.append(colors[assigned])
    sc_users.set_offsets(user_pos)
    sc_users.set_color(user_colors)

    return im, sc_users, sc_uavs, *coverage_circles

# ==== Tạo animation ==== #
n_frames = len(uav_traj)  # hoặc số bước bạn muốn
anim = FuncAnimation(fig, update, frames=600, interval=100, blit=False)

# ==== Lưu GIF ==== #
anim.save(save_path, writer=PillowWriter(fps=15))
print(f"Saved to {save_path}")