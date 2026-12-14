"""CTDE-HAP Shared-Actor Centralized-Critic PPO (thuần NumPy CPU)."""
import json
from pathlib import Path
import numpy as np


def _orthogonal_init(rng, shape, gain=1.0):
    rows, cols = shape
    a = rng.standard_normal((rows, cols)).astype(np.float64)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == (rows, cols) else vt
    return (gain * q[:rows, :cols]).astype(np.float32)


class _TanhMLP:
    """MLP với kích hoạt tanh và bộ tối ưu Adam + cắt chuẩn gradient."""

    def __init__(self, dims, seed=0, lr=3e-4, out_gain=1.0, extra_params=None):
        self.dims = list(dims)
        self.lr = float(lr)
        self.step_count = 0
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for idx, (a, b) in enumerate(zip(self.dims[:-1], self.dims[1:])):
            gain = out_gain if idx == len(self.dims) - 2 else np.sqrt(2.0)
            self.weights.append(_orthogonal_init(rng, (a, b), gain=gain))
            self.biases.append(np.zeros(b, dtype=np.float32))
        self.extra = list(extra_params) if extra_params else []
        self.m = [np.zeros_like(p, dtype=np.float32) for p in self.parameters()]
        self.v = [np.zeros_like(p, dtype=np.float32) for p in self.parameters()]

    def parameters(self):
        params = [p for pair in zip(self.weights, self.biases) for p in pair]
        params.extend(self.extra)
        return params

    def forward(self, x):
        cur = np.asarray(x, dtype=np.float32)
        if cur.ndim == 1:
            cur = cur[None, :]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            cur = cur @ w + b
            if i < len(self.weights) - 1:
                cur = np.tanh(cur)
        return cur

    def forward_cache(self, x):
        acts = [np.asarray(x, dtype=np.float32)]
        if acts[0].ndim == 1:
            acts[0] = acts[0][None, :]
        zs = []
        cur = acts[0]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = cur @ w + b
            zs.append(z)
            cur = np.tanh(z) if i < len(self.weights) - 1 else z
            acts.append(cur)
        return acts, zs

    def backward(self, acts, zs, delta_out):
        grads = []
        delta = delta_out.astype(np.float32)
        for i in range(len(self.weights) - 1, -1, -1):
            grads[0:0] = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ self.weights[i].T) * (1.0 - np.square(acts[i]))
        return grads

    def apply_grads(self, grads, max_norm=0.5):
        norm = np.sqrt(sum(float(np.square(g).sum()) for g in grads))
        scale = min(1.0, float(max_norm) / (norm + 1e-12))
        self.step_count += 1
        b1_corr = 1.0 - 0.9 ** self.step_count
        b2_corr = 1.0 - 0.999 ** self.step_count
        for i, (p, g) in enumerate(zip(self.parameters(), grads)):
            gs = (g * scale).astype(np.float32)
            self.m[i] = 0.9 * self.m[i] + 0.1 * gs
            self.v[i] = 0.999 * self.v[i] + 0.001 * gs * gs
            step = self.lr * (self.m[i] / b1_corr) / (np.sqrt(self.v[i] / b2_corr) + 1e-8)
            p -= step

    def get_weights(self):
        return [p.copy() for p in self.parameters()]

    def set_weights(self, params):
        own = self.parameters()
        if len(params) != len(own):
            raise ValueError(f"Số lượng tham số không khớp: {len(params)} vs {len(own)}")
        for p, q in zip(own, params):
            if p.shape != q.shape:
                raise ValueError(f"Sai kích thước trọng số: {p.shape} vs {q.shape}")
            p[:] = q


class CentralizedPPOAgent:
    """Shared-Actor Centralized-Critic PPO đặt tại HAP cho đội UAV."""

    def __init__(self, cfg, central_obs_dim, observe_cloud=True, backend='numpy', device='cpu',
                 actor_lr=6e-4, critic_lr=1.5e-3, clip_eps=0.2, ent_coef=0.0005, ppo_gamma=0.95, gae_lambda=0.95,
                 obs_mode='legacy'):
        self.cfg = cfg
        self.algorithm = 'ppo'
        self.centralized = True
        self.obs_mode = str(obs_mode or 'legacy')
        self.observe_cloud = bool(observe_cloud)
        self.backend = backend
        self.device = device
        self.central_obs_dim = int(central_obs_dim)
        self.per_uav_dim = 3 if getattr(cfg, 'enable_3d', False) else 2
        self.action_dim = self.per_uav_dim
        self.clip_eps = float(clip_eps)
        self.ent_coef = float(ent_coef)
        self.ppo_gamma = float(ppo_gamma)
        self.gae_lambda = float(gae_lambda)

        hidden = list(cfg.hidden) if cfg.hidden else [128, 64]
        self.actor_dims = [self.central_obs_dim, *hidden, self.per_uav_dim]
        self.critic_dims = [self.central_obs_dim, *hidden, 1]
        self.log_std = np.full(self.per_uav_dim, -0.55, dtype=np.float32)

        self.actor = _TanhMLP(self.actor_dims, seed=cfg.seed, lr=actor_lr, out_gain=0.15, extra_params=[self.log_std])
        self.critic = _TanhMLP(self.critic_dims, seed=cfg.seed + 17, lr=critic_lr, out_gain=1.0)
        self.rng = np.random.default_rng(cfg.seed + 123)
        self.steps = 0
        self.updates = 0

    def _actor_mean(self, obs):
        return np.tanh(self.actor.forward(obs))

    def evaluate_value(self, obs_batch):
        return self.critic.forward(obs_batch)[:, 0].astype(np.float32)

    def act_with_info(self, central_obs_batch, deterministic=False):
        mu = self._actor_mean(central_obs_batch)
        vals = self.evaluate_value(central_obs_batch)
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

    def act(self, central_obs_batch, deterministic=True):
        actions, _, _, _ = self.act_with_info(central_obs_batch, deterministic=deterministic)
        return actions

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

    def critic_loss_and_grads(self, obs, returns):
        acts, zs = self.critic.forward_cache(obs)
        val = acts[-1][:, 0]
        err = val - returns
        loss = float(0.5 * np.mean(err * err))
        delta_out = (err / float(len(obs)))[:, None]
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
        returns = advantages + values
        return advantages, returns

    def _optimize_flattened(self, obs_f, raw_f, logp_f, adv_f, ret_f, ppo_epochs=6, minibatch_size=128):
        if len(obs_f) == 0:
            return 0.0, 0.0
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

                c_loss, c_grads = self.critic_loss_and_grads(obs_f[idx], ret_f[idx])
                self.critic.apply_grads(c_grads, max_norm=2.0)

                actor_losses.append(a_loss)
                critic_losses.append(c_loss)
        self.updates += 1
        return float(np.mean(actor_losses)), float(np.mean(critic_losses))

    def update(self, obs, raw_actions, old_log_probs, values, rewards, dones, next_values, alive_mask,
               ppo_epochs=6, minibatch_size=128):
        obs = np.asarray(obs, dtype=np.float32)
        raw_actions = np.asarray(raw_actions, dtype=np.float32)
        old_log_probs = np.asarray(old_log_probs, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)
        next_values = np.asarray(next_values, dtype=np.float32)
        alive_mask = np.asarray(alive_mask, dtype=bool)

        advantages, returns = self.compute_gae_multi(rewards, dones, values, next_values, alive_mask)
        mask = alive_mask.reshape(-1)
        return self._optimize_flattened(
            obs.reshape(-1, self.central_obs_dim)[mask],
            raw_actions.reshape(-1, self.per_uav_dim)[mask],
            old_log_probs.reshape(-1)[mask],
            advantages.reshape(-1)[mask],
            returns.reshape(-1)[mask],
            ppo_epochs=ppo_epochs,
            minibatch_size=minibatch_size,
        )

    def update_episodes(self, ep_records, ppo_epochs=6, minibatch_size=128):
        """Cập nhật PPO trên danh sách nhiều episode có thể khác nhau về số lượng UAV."""
        all_obs, all_raw, all_logp, all_adv, all_ret = [], [], [], [], []
        for rec in ep_records:
            obs = np.asarray(rec['obs'], dtype=np.float32)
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
            all_raw.append(raw.reshape(-1, self.per_uav_dim)[mask])
            all_logp.append(logp.reshape(-1)[mask])
            all_adv.append(adv.reshape(-1)[mask])
            all_ret.append(ret.reshape(-1)[mask])
        if not all_obs:
            return 0.0, 0.0
        return self._optimize_flattened(
            np.concatenate(all_obs, axis=0),
            np.concatenate(all_raw, axis=0),
            np.concatenate(all_logp, axis=0),
            np.concatenate(all_adv, axis=0),
            np.concatenate(all_ret, axis=0),
            ppo_epochs=ppo_epochs,
            minibatch_size=minibatch_size,
        )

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
            'format_version': 2,
            'algorithm': 'ppo',
            'centralized': True,
            'obs_mode': self.obs_mode,
            'observe_cloud': self.observe_cloud,
            'config': self.cfg.to_dict(),
            'central_obs_dim': self.central_obs_dim,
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
        if meta.get('format_version') != 2 or meta.get('algorithm') != 'ppo':
            raise ValueError('Model PPO format không được hỗ trợ.')
        cfg = Config(**meta['config']).validate()
        agent = cls(cfg, meta['central_obs_dim'], meta['observe_cloud'], backend, device, obs_mode=meta.get('obs_mode', 'legacy'))
        with np.load(p / 'weights.npz', allow_pickle=False) as w:
            a_params = [w[f'actor_p_{j}'] for j in range(len(agent.actor.get_weights()))]
            c_params = [w[f'critic_p_{j}'] for j in range(len(agent.critic.get_weights()))]
        agent.actor.set_weights(a_params)
        agent.critic.set_weights(c_params)
        agent.log_std = agent.actor.extra[0]
        agent.steps = meta['environment_steps']
        agent.updates = meta['gradient_updates']
        return agent, meta
