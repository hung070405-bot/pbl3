"""Các thuật toán MARL chuẩn CTDE thuần NumPy CPU: QMIX, MADDPG và MAPPO (cố định & linh hoạt 2-5 UAV)."""
import json
from pathlib import Path
import numpy as np
from .ppo import _TanhMLP, _orthogonal_init


class _ReLUMLP:
    """MLP với kích hoạt ReLU (hỗ trợ cả đầu ra tuyến tính hoặc Dueling) và bộ tối ưu Adam."""

    def __init__(self, dims, seed=0, lr=3e-4, out_gain=0.1, dueling=False):
        self.dims = list(dims)
        self.lr = float(lr)
        self.dueling = bool(dueling)
        self.step_count = 0
        rng = np.random.default_rng(seed)
        if not self.dueling:
            self.weights = [_orthogonal_init(rng, (a, b), gain=out_gain if i == len(dims) - 2 else np.sqrt(2.0))
                            for i, (a, b) in enumerate(zip(dims[:-1], dims[1:]))]
            self.biases = [np.zeros(b, dtype=np.float32) for b in dims[1:]]
        else:
            feat_dims = dims[:-1]
            self.weights = [_orthogonal_init(rng, (a, b), gain=np.sqrt(2.0))
                            for a, b in zip(feat_dims[:-1], feat_dims[1:])]
            self.biases = [np.zeros(b, dtype=np.float32) for b in feat_dims[1:]]
            h_dim, a_dim = feat_dims[-1], dims[-1]
            self.w_val = _orthogonal_init(rng, (h_dim, 1), gain=out_gain)
            self.b_val = np.zeros(1, dtype=np.float32)
            self.w_adv = _orthogonal_init(rng, (h_dim, a_dim), gain=out_gain)
            self.b_adv = np.zeros(a_dim, dtype=np.float32)
        self.m = [np.zeros_like(p, dtype=np.float32) for p in self.parameters()]
        self.v = [np.zeros_like(p, dtype=np.float32) for p in self.parameters()]

    def parameters(self):
        params = [p for pair in zip(self.weights, self.biases) for p in pair]
        if self.dueling:
            params.extend([self.w_val, self.b_val, self.w_adv, self.b_adv])
        return params

    def forward(self, x):
        cur = np.asarray(x, dtype=np.float32)
        if cur.ndim == 1:
            cur = cur[None, :]
        if not self.dueling:
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                cur = cur @ w + b
                if i < len(self.weights) - 1:
                    cur = np.maximum(cur, 0.0)
            return cur
        for w, b in zip(self.weights, self.biases):
            cur = np.maximum(cur @ w + b, 0.0)
        v = cur @ self.w_val + self.b_val
        adv = cur @ self.w_adv + self.b_adv
        return v + adv - adv.mean(axis=-1, keepdims=True)

    def forward_cache(self, x):
        cur = np.asarray(x, dtype=np.float32)
        if cur.ndim == 1:
            cur = cur[None, :]
        acts = [cur]
        zs = []
        if not self.dueling:
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                z = cur @ w + b
                zs.append(z)
                cur = np.maximum(z, 0.0) if i < len(self.weights) - 1 else z
                acts.append(cur)
            return acts, zs
        for w, b in zip(self.weights, self.biases):
            z = cur @ w + b
            zs.append(z)
            cur = np.maximum(z, 0.0)
            acts.append(cur)
        v = cur @ self.w_val + self.b_val
        adv = cur @ self.w_adv + self.b_adv
        q = v + adv - adv.mean(axis=-1, keepdims=True)
        acts.append(q)
        return acts, zs

    def backward(self, acts, zs, delta_out):
        delta = np.asarray(delta_out, dtype=np.float32)
        if not self.dueling:
            grads = []
            for i in range(len(self.weights) - 1, -1, -1):
                grads[0:0] = [acts[i].T @ delta, delta.sum(axis=0)]
                if i > 0:
                    delta = (delta @ self.weights[i].T) * (zs[i - 1] > 0.0)
            return grads
        h = acts[-2]
        delta_v = delta.sum(axis=1, keepdims=True)
        delta_adv = delta - (1.0 / delta.shape[1]) * delta_v
        grad_w_val = h.T @ delta_v
        grad_b_val = delta_v.sum(axis=0)
        grad_w_adv = h.T @ delta_adv
        grad_b_adv = delta_adv.sum(axis=0)
        delta_h = (delta_v @ self.w_val.T + delta_adv @ self.w_adv.T) * (zs[-1] > 0.0)
        feat_grads = []
        for i in range(len(self.weights) - 1, -1, -1):
            feat_grads[0:0] = [acts[i].T @ delta_h, delta_h.sum(axis=0)]
            if i > 0:
                delta_h = (delta_h @ self.weights[i].T) * (zs[i - 1] > 0.0)
        return feat_grads + [grad_w_val, grad_b_val, grad_w_adv, grad_b_adv]

    def apply_grads(self, grads, max_norm=10.0):
        norm = np.sqrt(sum(float(np.square(g).sum()) for g in grads))
        scale = min(1.0, float(max_norm) / (norm + 1e-12))
        self.step_count += 1
        b1_corr = 1.0 - 0.9 ** self.step_count
        b2_corr = 1.0 - 0.999 ** self.step_count
        for i, (p, g) in enumerate(zip(self.parameters(), grads)):
            gs = (g * scale).astype(np.float32)
            self.m[i] = 0.9 * self.m[i] + 0.1 * gs
            self.v[i] = 0.999 * self.v[i] + 0.001 * gs * gs
            p -= self.lr * (self.m[i] / b1_corr) / (np.sqrt(self.v[i] / b2_corr) + 1e-8)

    def get_weights(self):
        return [p.copy() for p in self.parameters()]

    def set_weights(self, params):
        own = self.parameters()
        if len(params) != len(own):
            raise ValueError(f"Số lượng tham số không khớp: {len(params)} vs {len(own)}")
        for p, q in zip(own, params):
            if p.shape != q.shape:
                raise ValueError(f"Sai kích thước tham số: {p.shape} vs {q.shape}")
            p[:] = q


class _JointReplayBuffer:
    """Bộ đệm kinh nghiệm chung đa tác tử cho QMIX và MADDPG."""

    def __init__(self, size, state_dim, obs_dim, uavs, continuous=False, act_dim=3):
        self.size = int(size)
        self.uavs = int(uavs)
        self.continuous = bool(continuous)
        self.count = 0
        self.cursor = 0
        self.states = np.empty((self.size, state_dim), dtype=np.float32)
        self.next_states = np.empty((self.size, state_dim), dtype=np.float32)
        self.obs = np.empty((self.size, uavs, obs_dim), dtype=np.float32)
        self.next_obs = np.empty((self.size, uavs, obs_dim), dtype=np.float32)
        if self.continuous:
            self.actions = np.empty((self.size, uavs, act_dim), dtype=np.float32)
        else:
            self.actions = np.empty((self.size, uavs), dtype=np.int64)
        self.rewards = np.empty(self.size, dtype=np.float32)
        self.dones = np.empty(self.size, dtype=bool)
        self.alive = np.empty((self.size, uavs), dtype=bool)
        self.next_alive = np.empty((self.size, uavs), dtype=bool)

    def add(self, state, obs, actions, reward, next_state, next_obs, done, alive, next_alive):
        i = self.cursor
        self.states[i] = state
        self.obs[i] = obs
        self.actions[i] = actions
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.next_obs[i] = next_obs
        self.dones[i] = done
        self.alive[i] = alive
        self.next_alive[i] = next_alive
        self.cursor = (i + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size, rng):
        idx = rng.choice(self.count, int(batch_size), replace=False)
        return (self.states[idx], self.obs[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.next_obs[idx], self.dones[idx],
                self.alive[idx], self.next_alive[idx])


class _QMIXMixer:
    """Mạng trộn đơn điệu QMIX có dư VDN (Rashid et al., 2018) bảo toàn gradient dQ_tot/dQ_i >= 1/K."""

    def __init__(self, state_dim, n_agents, embed_dim=16, lr=5e-4, seed=0):
        self.state_dim = int(state_dim)
        self.n_agents = int(n_agents)
        self.embed_dim = int(embed_dim)
        self.lr = float(lr)
        self.hw1 = _ReLUMLP([self.state_dim, self.n_agents * self.embed_dim], seed=seed + 1, lr=lr, out_gain=0.2)
        self.hb1 = _ReLUMLP([self.state_dim, self.embed_dim], seed=seed + 2, lr=lr, out_gain=0.1)
        self.hw2 = _ReLUMLP([self.state_dim, 32, self.embed_dim], seed=seed + 3, lr=lr, out_gain=0.2)
        self.hb2 = _ReLUMLP([self.state_dim, 32, 1], seed=seed + 4, lr=lr, out_gain=0.1)

    def forward_cache(self, states, q_chosen):
        b = len(states)
        k, e = self.n_agents, self.embed_dim
        a_w1, z_w1 = self.hw1.forward_cache(states)
        a_b1, z_b1 = self.hb1.forward_cache(states)
        a_w2, z_w2 = self.hw2.forward_cache(states)
        a_b2, z_b2 = self.hb2.forward_cache(states)

        w1_raw = a_w1[-1]
        w2_raw = a_w2[-1]
        w1 = np.abs(w1_raw).reshape(b, k, e)
        b1 = a_b1[-1]
        w2 = np.abs(w2_raw).reshape(b, e, 1)
        b2 = a_b2[-1][:, 0]

        h_pre = np.einsum('bk,bke->be', q_chosen, w1) + b1
        h = np.where(h_pre > 0.0, h_pre, np.exp(np.clip(h_pre, -20.0, 0.0)) - 1.0)
        mix_val = np.einsum('be,be->b', h, w2[:, :, 0]) + b2
        inv_k = np.float32(1.0 / float(k))
        q_tot = inv_k * np.sum(q_chosen, axis=1) + np.float32(0.5) * mix_val
        cache = (states, q_chosen, a_w1, z_w1, a_b1, z_b1, a_w2, z_w2, a_b2, z_b2, w1_raw, w2_raw, w1, w2, h_pre, h)
        return q_tot, cache

    def forward(self, states, q_chosen):
        return self.forward_cache(states, q_chosen)[0]

    def backward(self, cache, d_qtot):
        states, q_chosen, a_w1, z_w1, a_b1, z_b1, a_w2, z_w2, a_b2, z_b2, w1_raw, w2_raw, w1, w2, h_pre, h = cache
        b = len(states)
        k, e = self.n_agents, self.embed_dim
        dq = np.asarray(d_qtot, dtype=np.float32)
        dq_mix = np.float32(0.5) * dq
        inv_k = np.float32(1.0 / float(k))

        d_b2 = dq_mix[:, None]
        d_w2_abs = dq_mix[:, None] * h
        d_h = dq_mix[:, None] * w2[:, :, 0]
        d_elu = np.where(h_pre > 0.0, 1.0, h + 1.0).astype(np.float32)
        d_hpre = d_h * d_elu

        d_b1 = d_hpre
        d_w1_abs = q_chosen[:, :, None] * d_hpre[:, None, :]
        d_qchosen = np.einsum('be,bke->bk', d_hpre, w1) + inv_k * dq[:, None]

        d_w1_raw = (d_w1_abs.reshape(b, k * e)) * np.where(w1_raw >= 0.0, 1.0, -1.0).astype(np.float32)
        d_w2_raw = d_w2_abs * np.where(w2_raw >= 0.0, 1.0, -1.0).astype(np.float32)

        grads_list = (
            self.hw1.backward(a_w1, z_w1, d_w1_raw),
            self.hb1.backward(a_b1, z_b1, d_b1),
            self.hw2.backward(a_w2, z_w2, d_w2_raw),
            self.hb2.backward(a_b2, z_b2, d_b2),
        )
        return d_qchosen.astype(np.float32), grads_list

    def apply_grads(self, grads_list, max_norm=10.0):
        for net, grads in zip((self.hw1, self.hb1, self.hw2, self.hb2), grads_list):
            net.apply_grads(grads, max_norm=max_norm)

    def get_weights(self):
        return [net.get_weights() for net in (self.hw1, self.hb1, self.hw2, self.hb2)]

    def set_weights(self, nested):
        for net, w in zip((self.hw1, self.hb1, self.hw2, self.hb2), nested):
            net.set_weights(w)


class QMIXAgent:
    """QMIX CTDE (Rashid et al., 2018): Mạng Q chia sẻ + Monotonic Mixer."""

    def __init__(self, cfg, obs_dim, state_dim, observe_cloud=True, backend='numpy', device='cpu',
                 action_dim=7, embed_dim=16, obs_mode=None):
        self.cfg = cfg
        self.algorithm = 'qmix'
        self.centralized = False
        if obs_mode is not None:
            self.obs_mode = str(obs_mode)
        elif getattr(cfg, 'channel_v2', False):
            self.obs_mode = 'central'
        else:
            self.obs_mode = '3d' if getattr(cfg, 'enable_3d', False) else '2d'
        self.observe_cloud = bool(observe_cloud)
        self.backend = backend
        self.device = device
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        self.need_eye = (self.obs_mode != 'central')
        hidden = list(cfg.hidden) if cfg.hidden else [128, 64]
        self.q_in_dim = self.obs_dim + (cfg.uavs if self.need_eye else 0)
        self.q_dims = [self.q_in_dim, *hidden, self.action_dim]

        self.agent_q = _ReLUMLP(self.q_dims, seed=cfg.seed, lr=cfg.learning_rate, out_gain=0.1, dueling=True)
        self.target_q = _ReLUMLP(self.q_dims, seed=cfg.seed, lr=cfg.learning_rate, out_gain=0.1, dueling=True)
        self.mixer = _QMIXMixer(self.state_dim, cfg.uavs, embed_dim=self.embed_dim, lr=cfg.learning_rate * 1.5, seed=cfg.seed)
        self.target_mixer = _QMIXMixer(self.state_dim, cfg.uavs, embed_dim=self.embed_dim, lr=cfg.learning_rate * 1.5, seed=cfg.seed)
        self.sync()

        self.buffer = _JointReplayBuffer(cfg.replay_size, self.state_dim, self.obs_dim, cfg.uavs, continuous=False)
        self.rng = np.random.default_rng(cfg.seed + 123)
        self.steps = 0
        self.updates = 0

    def sync(self):
        self.target_q.set_weights(self.agent_q.get_weights())
        self.target_mixer.set_weights(self.mixer.get_weights())

    def _augment_obs(self, obs_batch):
        arr = np.asarray(obs_batch, dtype=np.float32)
        if not self.need_eye:
            return arr
        eye = np.eye(self.cfg.uavs, dtype=np.float32)
        if arr.ndim == 2:
            return np.concatenate([arr, eye], axis=1)
        b = arr.shape[0]
        eye_b = np.broadcast_to(eye[None, :, :], (b, self.cfg.uavs, self.cfg.uavs))
        return np.concatenate([arr, eye_b], axis=2)

    def act(self, obs, epsilon=0.0):
        aug = self._augment_obs(obs)
        q_vals = self.agent_q.forward(aug)
        actions = []
        for i in range(self.cfg.uavs):
            if self.rng.random() < epsilon:
                actions.append(int(self.rng.integers(0, self.action_dim)))
            else:
                actions.append(int(np.argmax(q_vals[i])))
        return np.asarray(actions, dtype=np.int64)

    def loss_and_grads(self, states, obs, actions, rewards, next_states, next_obs, dones, alive, next_alive):
        b, k = len(states), self.cfg.uavs
        aug_obs = self._augment_obs(obs).reshape(b * k, self.q_in_dim)
        acts, zs = self.agent_q.forward_cache(aug_obs)
        q_all = acts[-1].reshape(b, k, self.action_dim)
        act_flat = actions.reshape(-1)
        q_chosen = q_all.reshape(b * k, self.action_dim)[np.arange(b * k), act_flat].reshape(b, k)
        q_chosen_masked = q_chosen * alive.astype(np.float32)

        q_tot, mix_cache = self.mixer.forward_cache(states, q_chosen_masked)

        aug_next = self._augment_obs(next_obs).reshape(b * k, self.q_in_dim)
        next_online_a = np.argmax(self.agent_q.forward(aug_next), axis=1)
        next_target_q = self.target_q.forward(aug_next)[np.arange(b * k), next_online_a].reshape(b, k)
        next_q_masked = next_target_q * next_alive.astype(np.float32)
        next_q_tot = self.target_mixer.forward(next_states, next_q_masked)

        targets = rewards + (1.0 - dones.astype(np.float32)) * float(self.cfg.gamma) * next_q_tot
        err = q_tot - targets
        abs_e = np.abs(err)
        loss = float(np.mean(np.where(abs_e <= 1.0, 0.5 * err * err, abs_e - 0.5)))
        d_qtot = np.clip(err, -1.0, 1.0).astype(np.float32) / float(b)

        d_qchosen_masked, mixer_grads = self.mixer.backward(mix_cache, d_qtot)
        d_qchosen = d_qchosen_masked * alive.astype(np.float32)
        d_qall = np.zeros((b * k, self.action_dim), dtype=np.float32)
        d_qall[np.arange(b * k), act_flat] = d_qchosen.reshape(-1)
        q_grads = self.agent_q.backward(acts, zs, d_qall)
        return loss, q_grads, mixer_grads

    def learn(self, state, obs, actions, team_reward, next_state, next_obs, done, alive, next_alive):
        self.buffer.add(state, obs, actions, team_reward, next_state, next_obs, done, alive, next_alive)
        self.steps += 1
        c = self.cfg
        if self.steps < max(c.warmup_steps, c.batch_size) or self.steps % c.train_every:
            return None
        if self.buffer.count < c.batch_size:
            return None
        batch = self.buffer.sample(c.batch_size, self.rng)
        loss, q_grads, mixer_grads = self.loss_and_grads(*batch)
        self.agent_q.apply_grads(q_grads, max_norm=10.0)
        self.mixer.apply_grads(mixer_grads, max_norm=10.0)
        self.updates += 1
        if self.updates % c.target_every == 0:
            self.sync()
        return loss

    def save(self, folder, metadata):
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for j, arr in enumerate(self.agent_q.get_weights()):
            arrays[f'q_p_{j}'] = arr
        for idx, sub in enumerate(self.mixer.get_weights()):
            for j, arr in enumerate(sub):
                arrays[f'mix_{idx}_p_{j}'] = arr
        np.savez_compressed(p / 'weights.npz', **arrays)
        meta = {
            **metadata,
            'format_version': 3,
            'algorithm': 'qmix',
            'centralized': False,
            'obs_mode': self.obs_mode,
            'observe_cloud': self.observe_cloud,
            'config': self.cfg.to_dict(),
            'obs_dim': self.obs_dim,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'embed_dim': self.embed_dim,
            'q_dims': self.q_dims,
            'mixer_counts': [len(sub) for sub in self.mixer.get_weights()],
            'environment_steps': self.steps,
            'gradient_updates': self.updates,
            'backend': self.backend,
            'device': self.device,
        }
        (p / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, folder, backend='numpy', device='cpu'):
        from .config import Config
        p = Path(folder)
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
        cfg = Config(**meta['config']).validate()
        agent = cls(cfg, meta['obs_dim'], meta['state_dim'], meta['observe_cloud'], backend, device,
                    action_dim=meta['action_dim'], embed_dim=meta.get('embed_dim', 16), obs_mode=meta.get('obs_mode'))
        with np.load(p / 'weights.npz', allow_pickle=False) as w:
            q_params = [w[f'q_p_{j}'] for j in range(len(agent.agent_q.get_weights()))]
            mix_params = [[w[f'mix_{idx}_p_{j}'] for j in range(cnt)] for idx, cnt in enumerate(meta['mixer_counts'])]
        agent.agent_q.set_weights(q_params)
        agent.mixer.set_weights(mix_params)
        agent.sync()
        agent.steps = meta['environment_steps']
        agent.updates = meta['gradient_updates']
        return agent, meta


class MADDPGAgent:
    """MADDPG CTDE (Lowe et al., 2017) với Twin Critics (MATD3) & Delayed Policy Update."""

    def __init__(self, cfg, actor_obs_dim, state_dim, observe_cloud=True, backend='numpy', device='cpu',
                 actor_lr=4e-4, critic_lr=1e-3, tau=0.01):
        self.cfg = cfg
        self.algorithm = 'maddpg'
        self.centralized = True
        self.obs_mode = 'legacy'
        self.observe_cloud = bool(observe_cloud)
        self.backend = backend
        self.device = device
        self.central_obs_dim = int(actor_obs_dim)
        self.state_dim = int(state_dim)
        self.per_uav_dim = 3 if getattr(cfg, 'enable_3d', False) else 2
        self.action_dim = self.per_uav_dim
        self.tau = float(tau)
        hidden = list(cfg.hidden) if cfg.hidden else [128, 64]

        self.actor_dims = [self.central_obs_dim, *hidden, self.per_uav_dim]
        self.critic_dims = [self.state_dim + cfg.uavs * self.per_uav_dim, *hidden, 1]

        self.actor = _TanhMLP(self.actor_dims, seed=cfg.seed, lr=actor_lr, out_gain=0.1)
        self.target_actor = _TanhMLP(self.actor_dims, seed=cfg.seed, lr=actor_lr, out_gain=0.1)
        self.critic = _TanhMLP(self.critic_dims, seed=cfg.seed + 19, lr=critic_lr, out_gain=0.1)
        self.target_critic = _TanhMLP(self.critic_dims, seed=cfg.seed + 19, lr=critic_lr, out_gain=0.1)
        self.critic2 = _TanhMLP(self.critic_dims, seed=cfg.seed + 31, lr=critic_lr, out_gain=0.1)
        self.target_critic2 = _TanhMLP(self.critic_dims, seed=cfg.seed + 31, lr=critic_lr, out_gain=0.1)
        self.sync_hard()

        self.buffer = _JointReplayBuffer(cfg.replay_size, self.state_dim, self.central_obs_dim,
                                         cfg.uavs, continuous=True, act_dim=self.per_uav_dim)
        self.rng = np.random.default_rng(cfg.seed + 123)
        self.steps = 0
        self.updates = 0

    def sync_hard(self):
        self.target_actor.set_weights(self.actor.get_weights())
        self.target_critic.set_weights(self.critic.get_weights())
        self.target_critic2.set_weights(self.critic2.get_weights())

    def sync_soft(self):
        t = self.tau
        self.target_actor.set_weights([(1.0 - t) * tp + t * p for tp, p in zip(self.target_actor.get_weights(), self.actor.get_weights())])
        self.target_critic.set_weights([(1.0 - t) * tp + t * p for tp, p in zip(self.target_critic.get_weights(), self.critic.get_weights())])
        self.target_critic2.set_weights([(1.0 - t) * tp + t * p for tp, p in zip(self.target_critic2.get_weights(), self.critic2.get_weights())])

    def act(self, central_obs_batch, deterministic=True, noise_std=0.0):
        mu = np.tanh(self.actor.forward(central_obs_batch))
        if not deterministic and noise_std > 0.0:
            mu = mu + float(noise_std) * self.rng.standard_normal(mu.shape, dtype=np.float32)
        return np.clip(mu, -1.0, 1.0).astype(np.float32)

    def critic_loss_and_grads(self, states, actions, rewards, next_states, next_obs, dones, alive, next_alive, smooth_noise=False):
        b, k, d_a = len(states), self.cfg.uavs, self.per_uav_dim
        act_masked = (actions * alive[:, :, None].astype(np.float32)).reshape(b, k * d_a)
        c_in = np.concatenate([states, np.float32(2.0) * act_masked], axis=1)

        next_mu = np.tanh(self.target_actor.forward(next_obs.reshape(b * k, self.central_obs_dim))).reshape(b, k, d_a)
        if smooth_noise:
            noise = np.clip(self.rng.normal(0.0, 0.1, next_mu.shape), -0.2, 0.2).astype(np.float32)
            next_mu = np.clip(next_mu + noise, -1.0, 1.0)
        next_mu_masked = (next_mu * next_alive[:, :, None].astype(np.float32)).reshape(b, k * d_a)
        next_in = np.concatenate([next_states, np.float32(2.0) * next_mu_masked], axis=1)
        q1_next = self.target_critic.forward(next_in)[:, 0]
        q2_next = self.target_critic2.forward(next_in)[:, 0]
        next_q = np.minimum(q1_next, q2_next)
        targets = rewards + (1.0 - dones.astype(np.float32)) * float(self.cfg.gamma) * next_q

        acts1, zs1 = self.critic.forward_cache(c_in)
        err1 = acts1[-1][:, 0] - targets
        abs1 = np.abs(err1)
        loss1 = float(np.mean(np.where(abs1 <= 1.0, 0.5 * err1 * err1, abs1 - 0.5)))
        grads1 = self.critic.backward(acts1, zs1, np.clip(err1, -1.0, 1.0).astype(np.float32)[:, None] / float(b))

        acts2, zs2 = self.critic2.forward_cache(c_in)
        err2 = acts2[-1][:, 0] - targets
        abs2 = np.abs(err2)
        loss2 = float(np.mean(np.where(abs2 <= 1.0, 0.5 * err2 * err2, abs2 - 0.5)))
        grads2 = self.critic2.backward(acts2, zs2, np.clip(err2, -1.0, 1.0).astype(np.float32)[:, None] / float(b))
        return loss1, grads1, loss2, grads2

    def actor_loss_and_grads(self, states, obs, alive):
        b, k, d_a = len(states), self.cfg.uavs, self.per_uav_dim
        obs_flat = obs.reshape(b * k, self.central_obs_dim)
        a_acts, a_zs = self.actor.forward_cache(obs_flat)
        mu = np.tanh(a_acts[-1]).reshape(b, k, d_a)
        mu_masked = (mu * alive[:, :, None].astype(np.float32)).reshape(b, k * d_a)
        c_in = np.concatenate([states, np.float32(2.0) * mu_masked], axis=1)
        c_acts, _ = self.critic.forward_cache(c_in)
        q_val = c_acts[-1][:, 0]
        loss = float(-np.mean(q_val))

        delta = np.full((b, 1), -1.0 / float(b), dtype=np.float32)
        for i in range(len(self.critic.weights) - 1, -1, -1):
            delta = delta @ self.critic.weights[i].T
            if i > 0:
                delta = delta * (1.0 - np.square(c_acts[i]))
        d_mu_masked = np.float32(2.0) * delta[:, self.state_dim:].reshape(b, k, d_a)
        d_mu = d_mu_masked * alive[:, :, None].astype(np.float32)
        d_pre_tanh = d_mu.reshape(b * k, d_a) * (1.0 - np.square(mu.reshape(b * k, d_a)))
        a_grads = self.actor.backward(a_acts, a_zs, d_pre_tanh)
        return loss, a_grads

    def learn(self, state, obs, actions, team_reward, next_state, next_obs, done, alive, next_alive):
        self.buffer.add(state, obs, actions, team_reward, next_state, next_obs, done, alive, next_alive)
        self.steps += 1
        c = self.cfg
        if self.steps < max(c.warmup_steps, c.batch_size) or self.steps % 2:
            return None
        if self.buffer.count < c.batch_size:
            return None
        states, obs_b, act_b, rew_b, next_s, next_o, done_b, alive_b, next_alive_b = self.buffer.sample(c.batch_size, self.rng)
        c1_loss, c1_grads, c2_loss, c2_grads = self.critic_loss_and_grads(
            states, act_b, rew_b, next_s, next_o, done_b, alive_b, next_alive_b, smooth_noise=True
        )
        self.critic.apply_grads(c1_grads, max_norm=2.0)
        self.critic2.apply_grads(c2_grads, max_norm=2.0)
        self.updates += 1
        a_loss = 0.0
        if self.updates % 2 == 0:
            a_loss, a_grads = self.actor_loss_and_grads(states, obs_b, alive_b)
            self.actor.apply_grads(a_grads, max_norm=0.5)
            self.sync_soft()
        return float(abs(a_loss) + 0.5 * (c1_loss + c2_loss))

    def save(self, folder, metadata):
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for j, a in enumerate(self.actor.get_weights()):
            arrays[f'actor_p_{j}'] = a
        for j, a in enumerate(self.critic.get_weights()):
            arrays[f'critic_p_{j}'] = a
        for j, a in enumerate(self.critic2.get_weights()):
            arrays[f'critic2_p_{j}'] = a
        np.savez_compressed(p / 'weights.npz', **arrays)
        meta = {
            **metadata,
            'format_version': 4,
            'algorithm': 'maddpg',
            'centralized': True,
            'obs_mode': self.obs_mode,
            'observe_cloud': self.observe_cloud,
            'config': self.cfg.to_dict(),
            'central_obs_dim': self.central_obs_dim,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'per_uav_dim': self.per_uav_dim,
            'actor_dims': self.actor_dims,
            'critic_dims': self.critic_dims,
            'environment_steps': self.steps,
            'gradient_updates': self.updates,
            'backend': self.backend,
            'device': self.device,
        }
        (p / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, folder, backend='numpy', device='cpu'):
        from .config import Config
        p = Path(folder)
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
        cfg = Config(**meta['config']).validate()
        agent = cls(cfg, meta['central_obs_dim'], meta['state_dim'], meta['observe_cloud'], backend, device)
        with np.load(p / 'weights.npz', allow_pickle=False) as w:
            a_params = [w[f'actor_p_{j}'] for j in range(len(agent.actor.get_weights()))]
            c_params = [w[f'critic_p_{j}'] for j in range(len(agent.critic.get_weights()))]
            c2_params = [w[f'critic2_p_{j}'] for j in range(len(agent.critic2.get_weights()))] if 'critic2_p_0' in w else c_params
        agent.actor.set_weights(a_params)
        agent.critic.set_weights(c_params)
        agent.critic2.set_weights(c2_params)
        agent.sync_hard()
        agent.steps = meta['environment_steps']
        agent.updates = meta['gradient_updates']
        return agent, meta


def build_mappo_critic_inputs(actor_obs_batch, global_state=None, alive_mask=None, obs_mode='mappo'):
    """Tạo đầu vào cho Centralized Critic của MAPPO (cố định dùng Global State + OneHot; Flex dùng Pooling bất biến hoán vị)."""
    obs_arr = np.asarray(actor_obs_batch, dtype=np.float32)
    n_uav = obs_arr.shape[0]
    if obs_mode == 'flex_mappo':
        if alive_mask is None:
            alive = np.ones(n_uav, dtype=bool)
        else:
            alive = np.asarray(alive_mask, dtype=bool)
        active = obs_arr[alive] if alive.any() else obs_arr
        mean_pool = np.broadcast_to(active.mean(axis=0, keepdims=True), obs_arr.shape)
        max_pool = np.broadcast_to(active.max(axis=0, keepdims=True), obs_arr.shape)
        return np.concatenate([obs_arr, mean_pool, max_pool], axis=1).astype(np.float32)
    gs = np.asarray(global_state, dtype=np.float32)
    gs_b = np.broadcast_to(gs[None, :], (n_uav, len(gs)))
    eye = np.eye(n_uav, dtype=np.float32)
    return np.concatenate([gs_b, eye], axis=1).astype(np.float32)


class MAPPOAgent:
    """MAPPO chuẩn CTDE (Yu et al., 2022; Guan et al., 2024 [2]): Decentralized Actor + Global Centralized Critic."""

    def __init__(self, cfg, actor_obs_dim, critic_in_dim, observe_cloud=True, backend='numpy', device='cpu',
                 actor_lr=8e-4, critic_lr=2e-3, clip_eps=0.2, ent_coef=0.001, ppo_gamma=0.98, gae_lambda=0.95,
                 obs_mode='mappo'):
        self.cfg = cfg
        self.algorithm = 'mappo'
        self.centralized = True
        self.obs_mode = str(obs_mode)
        self.observe_cloud = bool(observe_cloud)
        self.backend = backend
        self.device = device
        self.central_obs_dim = int(actor_obs_dim)
        self.critic_in_dim = int(critic_in_dim)
        self.per_uav_dim = 3 if getattr(cfg, 'enable_3d', False) else 2
        self.action_dim = self.per_uav_dim
        self.clip_eps = float(clip_eps)
        self.ent_coef = float(ent_coef)
        self.ppo_gamma = float(ppo_gamma)
        self.gae_lambda = float(gae_lambda)

        hidden = list(cfg.hidden) if cfg.hidden else [128, 64]
        self.actor_dims = [self.central_obs_dim, *hidden, self.per_uav_dim]
        self.critic_dims = [self.critic_in_dim, *hidden, 1]
        self.log_std = np.full(self.per_uav_dim, -0.55, dtype=np.float32)

        self.actor = _TanhMLP(self.actor_dims, seed=cfg.seed, lr=actor_lr, out_gain=0.15, extra_params=[self.log_std])
        self.critic = _TanhMLP(self.critic_dims, seed=cfg.seed + 23, lr=critic_lr, out_gain=1.0)
        self.rng = np.random.default_rng(cfg.seed + 123)
        self.steps = 0
        self.updates = 0

    def _actor_mean(self, obs):
        return np.tanh(self.actor.forward(obs))

    def evaluate_value(self, critic_in_batch):
        return self.critic.forward(critic_in_batch)[:, 0].astype(np.float32)

    def act_with_info(self, actor_obs_batch, critic_in_batch, deterministic=False):
        mu = self._actor_mean(actor_obs_batch)
        vals = self.evaluate_value(critic_in_batch)
        log_std_c = np.clip(self.log_std, -2.2, 0.0)
        if deterministic:
            raw = mu.copy()
        else:
            std = np.exp(log_std_c)
            raw = mu + std[None, :] * self.rng.standard_normal(mu.shape, dtype=np.float32)
        inv_var = np.exp(-2.0 * log_std_c)
        diff = raw - mu
        log_probs = -0.5 * np.sum(diff * diff * inv_var[None, :] + 2.0 * log_std_c[None, :] + np.log(2.0 * np.pi), axis=1)
        clipped = np.clip(raw, -1.0, 1.0)
        return clipped, raw.astype(np.float32), log_probs.astype(np.float32), vals

    def act(self, actor_obs_batch, deterministic=True):
        mu = self._actor_mean(actor_obs_batch)
        if deterministic:
            return np.clip(mu, -1.0, 1.0).astype(np.float32)
        std = np.exp(np.clip(self.log_std, -2.2, 0.0))
        return np.clip(mu + std[None, :] * self.rng.standard_normal(mu.shape, dtype=np.float32), -1.0, 1.0).astype(np.float32)

    def actor_loss_and_grads(self, obs, raw_actions, old_log_probs, advantages):
        acts, zs = self.actor.forward_cache(obs)
        mu = np.tanh(acts[-1])
        log_std = self.actor.extra[0]
        inv_var = np.exp(-2.0 * log_std)[None, :]
        diff = raw_actions - mu
        logp = -0.5 * np.sum(diff * diff * inv_var + 2.0 * log_std[None, :] + np.log(2.0 * np.pi), axis=1)
        ratio = np.exp(np.clip(logp - old_log_probs, -20.0, 20.0))
        surr1 = ratio * advantages
        surr2 = np.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        obj = np.minimum(surr1, surr2)
        entropy = 0.5 * np.sum(np.log(2.0 * np.pi * np.e) + 2.0 * log_std)
        loss = float(-np.mean(obj) - self.ent_coef * entropy)

        unclipped = ((advantages >= 0.0) & (ratio <= 1.0 + self.clip_eps)) | (
            (advantages < 0.0) & (ratio >= 1.0 - self.clip_eps)
        )
        n = float(len(obs))
        d_loss_d_logp = np.where(unclipped, -advantages * ratio / n, 0.0)
        d_loss_d_mu = d_loss_d_logp[:, None] * (diff * inv_var)
        delta_out = d_loss_d_mu * (1.0 - mu * mu)
        net_grads = self.actor.backward(acts, zs, delta_out)
        grad_log_std = np.sum(d_loss_d_logp[:, None] * (diff * diff * inv_var - 1.0), axis=0) - self.ent_coef
        return loss, net_grads + [grad_log_std.astype(np.float32)]

    def critic_loss_and_grads(self, critic_in, returns):
        acts, zs = self.critic.forward_cache(critic_in)
        val = acts[-1][:, 0]
        err = val - returns
        loss = float(0.5 * np.mean(err * err))
        delta_out = (err / float(len(critic_in)))[:, None]
        grads = self.critic.backward(acts, zs, delta_out)
        return loss, grads

    def compute_gae_multi(self, rewards, dones, values, next_values, alive_mask):
        n, u = rewards.shape
        advantages = np.zeros((n, u), dtype=np.float32)
        gae = np.zeros(u, dtype=np.float32)
        for t in range(n - 1, -1, -1):
            active = alive_mask[t] & (~dones[t])
            m = active.astype(np.float32)
            delta = rewards[t] + self.ppo_gamma * next_values[t] * m - values[t]
            gae = (delta + self.ppo_gamma * self.gae_lambda * m * gae) * alive_mask[t].astype(np.float32)
            advantages[t] = gae
        return advantages, advantages + values

    def update_episodes(self, ep_records, ppo_epochs=6, minibatch_size=128):
        all_obs, all_cin, all_raw, all_logp, all_adv, all_ret = [], [], [], [], [], []
        for rec in ep_records:
            obs = np.asarray(rec['obs'], dtype=np.float32)
            cin = np.asarray(rec['cin'], dtype=np.float32)
            raw = np.asarray(rec['raw'], dtype=np.float32)
            logp = np.asarray(rec['logp'], dtype=np.float32)
            val = np.asarray(rec['val'], dtype=np.float32)
            rew = np.asarray(rec['rew'], dtype=np.float32)
            done = np.asarray(rec['done'], dtype=bool)
            nextv = np.asarray(rec['nextv'], dtype=np.float32)
            alive = np.asarray(rec['alive'], dtype=bool)
            adv, ret = self.compute_gae_multi(rew, done, val, nextv, alive)
            mask = alive.reshape(-1)
            if not mask.any():
                continue
            all_obs.append(obs.reshape(-1, self.central_obs_dim)[mask])
            all_cin.append(cin.reshape(-1, self.critic_in_dim)[mask])
            all_raw.append(raw.reshape(-1, self.per_uav_dim)[mask])
            all_logp.append(logp.reshape(-1)[mask])
            all_adv.append(adv.reshape(-1)[mask])
            all_ret.append(ret.reshape(-1)[mask])
        if not all_obs:
            return 0.0, 0.0
        obs_f = np.concatenate(all_obs, axis=0)
        cin_f = np.concatenate(all_cin, axis=0)
        raw_f = np.concatenate(all_raw, axis=0)
        logp_f = np.concatenate(all_logp, axis=0)
        adv_f = np.concatenate(all_adv, axis=0)
        ret_f = np.concatenate(all_ret, axis=0)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)

        n = len(obs_f)
        bs = min(int(minibatch_size), n)
        actor_losses, critic_losses = [], []
        for _ in range(ppo_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, bs):
                idx = perm[start:start + bs]
                a_loss, a_grads = self.actor_loss_and_grads(obs_f[idx], raw_f[idx], logp_f[idx], adv_f[idx])
                self.actor.apply_grads(a_grads, max_norm=0.5)
                self.actor.extra[0][:] = np.clip(self.actor.extra[0], -2.2, 0.0)
                c_loss, c_grads = self.critic_loss_and_grads(cin_f[idx], ret_f[idx])
                self.critic.apply_grads(c_grads, max_norm=2.0)
                actor_losses.append(a_loss)
                critic_losses.append(c_loss)
        self.updates += 1
        return float(np.mean(actor_losses)), float(np.mean(critic_losses))

    def save(self, folder, metadata):
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for j, a in enumerate(self.actor.get_weights()):
            arrays[f'actor_p_{j}'] = a
        for j, a in enumerate(self.critic.get_weights()):
            arrays[f'critic_p_{j}'] = a
        np.savez_compressed(p / 'weights.npz', **arrays)
        meta = {
            **metadata,
            'format_version': 5,
            'algorithm': 'mappo',
            'centralized': True,
            'obs_mode': self.obs_mode,
            'observe_cloud': self.observe_cloud,
            'config': self.cfg.to_dict(),
            'central_obs_dim': self.central_obs_dim,
            'critic_in_dim': self.critic_in_dim,
            'action_dim': self.action_dim,
            'per_uav_dim': self.per_uav_dim,
            'actor_dims': self.actor_dims,
            'critic_dims': self.critic_dims,
            'environment_steps': self.steps,
            'gradient_updates': self.updates,
            'backend': self.backend,
            'device': self.device,
        }
        (p / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, folder, backend='numpy', device='cpu'):
        from .config import Config
        p = Path(folder)
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
        cfg = Config(**meta['config']).validate()
        agent = cls(cfg, meta['central_obs_dim'], meta['critic_in_dim'], meta['observe_cloud'], backend, device,
                    obs_mode=meta.get('obs_mode', 'mappo'))
        with np.load(p / 'weights.npz', allow_pickle=False) as w:
            a_params = [w[f'actor_p_{j}'] for j in range(len(agent.actor.get_weights()))]
            c_params = [w[f'critic_p_{j}'] for j in range(len(agent.critic.get_weights()))]
        agent.actor.set_weights(a_params)
        agent.critic.set_weights(c_params)
        agent.log_std = agent.actor.extra[0]
        agent.steps = meta['environment_steps']
        agent.updates = meta['gradient_updates']
        return agent, meta
