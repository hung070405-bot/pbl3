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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import os
import torch
import pickle


def train():
    Q_nets = [QNetwork(142, action_size).to(device) for _ in range(num_uav)]
    target_Q_nets = [QNetwork(142, action_size).to(device) for _ in range(num_uav)]

    for i in range(num_uav):
        target_Q_nets[i].load_state_dict(Q_nets[i].state_dict())
        for param in target_Q_nets[i].parameters():
            param.requires_grad = False

    optimizers = [optim.Adam(Q_nets[i].parameters(), lr=0.001, amsgrad=True) for i in range(num_uav)]
    replay_buffers = [deque(maxlen=1000000) for _ in range(num_uav)]

    HAP_position = np.array([area_size / 2, area_size / 2, H_atm], dtype=np.float32)
    steps_done = 0
    episode_return = []
    for episode in trange(3000):

        cloud_map = get_full_cloud_torch()
        cloud_map = cloud_map.squeeze().cpu().numpy()
        positions = simulate_user_mobility(200,300)
        # print(f"khoi tao moi truowng {time.time() - s}")
        uav_pos = np.zeros((num_uav, 3), dtype=np.float32)
        for i in range(num_uav):
            uav_pos[i, 0] = np.random.randint(0, area_size)
            uav_pos[i, 1] = np.random.randint(0, area_size)
            uav_pos[i, 2] = H_OGS

        total_rewards = np.zeros(num_uav)
        total_loss = np.zeros(num_uav)
        loss_counts = np.zeros(num_uav)
        for t in range(num_steps):
            steps_done += 1
            # Get cloud + user position
            region_t, clwc_map_t = get_clwc_map(t, cloud_map)
            user_pos_t = positions[:, t, :]
            # Init alpha, beta
            if t == 0:
                actions = []
                _, alpha, beta, _ = user_association_and_reward_opti(
                        uav_pos, user_pos_t, region_t, HAP_position, actions, t, device
                    )

            obs_time = time.time()
            # Build observation
            obs = build_observations_vector(uav_pos, user_pos_t, clwc_map_t, alpha, beta)
            # Select actions
            actions = []
            epsilon = max(epsilon_min, epsilon_start - epsilon_decay * steps_done)
            for i in range(num_uav):
                if random.random() < epsilon:
                    actions.append(random.randint(0, action_size - 1))
                else:
                    with torch.no_grad():
                        q_values = Q_nets[i](obs[i].unsqueeze(0))
                        actions.append(q_values.argmax(1).item())
            # print(f"actions {time.time() - action_time}")
            # Move UAVs
            uav_pos = move_uavs(uav_pos, actions)
            # Compute reward
            rewards, alpha, beta, reward_local = user_association_and_reward_opti(
                uav_pos, user_pos_t, region_t, HAP_position, actions, t, device
            )

            next_obs = build_observations_vector(uav_pos, user_pos_t, clwc_map_t, alpha, beta)
            stor_time = time.time()
            # Store in buffer
            for i in range(num_uav):
                done = 1.0 if t == num_steps - 1 else 0.0
                replay_buffers[i].append((obs[i].detach(), actions[i], rewards[i], next_obs[i].detach(), done))

            total_rewards += np.array(rewards)

            # Train
            for i in range(num_uav):
                if len(replay_buffers[i]) >= batch_size:
                    minibatch = random.sample(replay_buffers[i], batch_size)

                    states = torch.stack([s[0] for s in minibatch]).to(device)
                    actions_batch = torch.tensor([s[1] for s in minibatch], dtype=torch.long, device=device).unsqueeze(1)
                    rewards_batch = torch.tensor([s[2] for s in minibatch], dtype=torch.float32, device=device)
                    next_states = torch.stack([s[3] for s in minibatch]).to(device)
                    dones_batch = torch.tensor([s[4] for s in minibatch], dtype=torch.float32, device=device)
                    with torch.no_grad():
                        next_q = target_Q_nets[i](next_states)
                        max_next_q_values = next_q.max(1).values
                        y = rewards_batch + (1 - dones_batch) * gamma * max_next_q_values

                    Q_values = Q_nets[i](states).gather(1, actions_batch).squeeze()
                    loss = nn.SmoothL1Loss()(Q_values, y)

                    optimizers[i].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_value_(Q_nets[i].parameters(), clip_value=1.0)
                    optimizers[i].step()

                    total_loss[i] += loss.item()
                    loss_counts[i] += 1


            # Soft update (định kỳ nếu muốn nhanh hơn)
            for i in range(num_uav):
                tau = 0.005
                for target_param, param in zip(target_Q_nets[i].parameters(), Q_nets[i].parameters()):
                    target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

        episode_return.append(total_rewards)

        if episode % 2500 == 0:
            save_dir = "save"
            os.makedirs(save_dir, exist_ok=True)

            # Lưu Q-networks và target networks
            for i in range(num_uav):
                torch.save(Q_nets[i].state_dict(), os.path.join(save_dir, f"q_net_{i}.pt"))
                torch.save(target_Q_nets[i].state_dict(), os.path.join(save_dir, f"target_q_net_{i}.pt"))
                torch.save(optimizers[i].state_dict(), os.path.join(save_dir, f"optimizer_{i}.pt"))

            # Lưu replay buffer, episode_return, epsilon, episode hiện tại
            with open(os.path.join(save_dir, "replay_buffers.pkl"), "wb") as f:
                pickle.dump(replay_buffers, f)

            with open(os.path.join(save_dir, "episode_return.pkl"), "wb") as f:
                pickle.dump(episode_return, f)

            with open(os.path.join(save_dir, "training_state.pkl"), "wb") as f:
                pickle.dump({
                    "epsilon": epsilon,
                    "episode": episode
                }, f)

            print(f"Model and training state saved at episode {episode}")


    print("✅ Models saved successfully.")


if __name__ == '__main__':
    train()