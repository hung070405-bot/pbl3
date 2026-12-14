import json
from pathlib import Path
import numpy as np
from .network import make_network


def td_targets(rewards, dones, gamma, online_next, target_next, algorithm):
    if algorithm in ('double', 'd3qn'):
        # Double Q-learning target: action được chọn bởi online network, giá trị được tính bởi target network
        a = online_next.argmax(axis=1)
        next_value = target_next[np.arange(len(a)), a]
    elif algorithm in ('dqn', 'dueling'):
        next_value = target_next.max(axis=1)
    else:
        raise ValueError(f"Thuật toán không hợp lệ: {algorithm}. Chọn một trong: dqn, double, dueling, d3qn.")
    return rewards + (1 - dones.astype(np.float32)) * gamma * next_value


class ReplayBuffer:
    def __init__(self, size, obs_dim):
        self.size = size
        self.count = 0
        self.cursor = 0
        self.obs = np.empty((size, obs_dim), np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty(size, np.int64)
        self.rewards = np.empty(size, np.float32)
        self.done = np.empty(size, bool)

    def add(self, s, a, r, ns, done):
        i = self.cursor
        self.obs[i] = s
        self.next_obs[i] = ns
        self.actions[i] = a
        self.rewards[i] = r
        self.done[i] = done
        self.cursor = (i + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, n, rng):
        i = rng.choice(self.count, n, replace=False)
        return self.obs[i], self.actions[i], self.rewards[i], self.next_obs[i], self.done[i]


class Agent:
    def __init__(self, cfg, obs_dim, algorithm='dqn', observe_cloud=True, backend='numpy', device='cpu', dueling=None, shared_network=False, action_dim=5, obs_mode='2d'):
        self.cfg, self.algorithm, self.observe_cloud = cfg, algorithm, observe_cloud
        self.backend, self.device = backend, device
        self.dueling = (algorithm in ('dueling', 'd3qn')) if dueling is None else bool(dueling)
        self.shared_network = bool(shared_network)
        self.action_dim = int(action_dim)
        self.obs_mode = str(obs_mode)
        self.dims = [obs_dim, *cfg.hidden, self.action_dim]

        if self.shared_network:
            shared_on = make_network(self.dims, cfg.seed, cfg.learning_rate, backend, device, dueling=self.dueling)
            shared_tar = make_network(self.dims, cfg.seed, cfg.learning_rate, backend, device, dueling=self.dueling)
            self.online = [shared_on] * cfg.uavs
            self.target = [shared_tar] * cfg.uavs
        else:
            self.online = [make_network(self.dims, cfg.seed + i, cfg.learning_rate, backend, device, dueling=self.dueling) for i in range(cfg.uavs)]
            self.target = [make_network(self.dims, cfg.seed + i, cfg.learning_rate, backend, device, dueling=self.dueling) for i in range(cfg.uavs)]

        self.sync()
        self.rng = np.random.default_rng(cfg.seed + 123)
        self.buffers = None
        self.steps = 0
        self.updates = 0

    def sync(self):
        if self.shared_network:
            self.target[0].set_weights(self.online[0].get_weights())
        else:
            for o, t in zip(self.online, self.target):
                t.set_weights(o.get_weights())

    def act(self, obs, epsilon=0):
        actions = []
        for i in range(self.cfg.uavs):
            if self.rng.random() < epsilon:
                actions.append(int(self.rng.integers(0, self.action_dim)))
            else:
                actions.append(int(self.online[i].predict(obs[i:i+1]).argmax()))
        return np.asarray(actions)

    def learn(self, obs, actions, rewards, next_obs, done, alive_mask=None):
        c = self.cfg
        if self.buffers is None:
            self.buffers = [ReplayBuffer(c.replay_size, self.dims[0]) for _ in range(c.uavs)]
        for i in range(c.uavs):
            if alive_mask is None or bool(alive_mask[i]):
                self.buffers[i].add(obs[i], actions[i], rewards[i], next_obs[i], done)
        self.steps += 1
        if self.steps < max(c.warmup_steps, c.batch_size) or self.steps % c.train_every:
            return None
        losses = []
        for i in range(c.uavs):
            if self.buffers[i].count < c.batch_size:
                continue
            s, a, r, ns, d = self.buffers[i].sample(c.batch_size, self.rng)
            on = self.online[i].predict(ns) if (self.algorithm in ('double', 'd3qn')) else None
            target = td_targets(r, d, c.gamma, on, self.target[i].predict(ns), self.algorithm)
            losses.append(self.online[i].train_batch(s, a, target))
        if not losses:
            return None
        self.updates += 1
        if self.updates % c.target_every == 0:
            self.sync()
        return float(np.mean(losses))

    def save(self, folder, metadata):
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        arrays = {f'uav_{i}_p_{j}': a for i, net in enumerate(self.online) for j, a in enumerate(net.get_weights())}
        np.savez_compressed(p / 'weights.npz', **arrays)
        meta = {**metadata, 'format_version': 1, 'algorithm': self.algorithm, 'observe_cloud': self.observe_cloud,
                'dueling': self.dueling, 'shared_network': self.shared_network,
                'action_dim': self.action_dim, 'obs_mode': self.obs_mode,
                'config': self.cfg.to_dict(), 'dims': self.dims, 'environment_steps': self.steps, 'gradient_updates': self.updates,
                'backend': self.backend, 'device': self.device}
        (p / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, folder, backend='numpy', device='cpu'):
        from .config import Config
        p = Path(folder)
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
        if meta.get('format_version') != 1:
            raise ValueError('Model format không được hỗ trợ.')
        cfg = Config(**meta['config']).validate()
        dueling = meta.get('dueling', meta['algorithm'] in ('dueling', 'd3qn'))
        shared_network = meta.get('shared_network', False)
        action_dim = int(meta.get('action_dim', meta['dims'][-1]))
        obs_mode = meta.get('obs_mode', '3d' if action_dim == 7 else '2d')
        a = cls(cfg, meta['dims'][0], meta['algorithm'], meta['observe_cloud'], backend, device,
                dueling=dueling, shared_network=shared_network, action_dim=action_dim, obs_mode=obs_mode)
        with np.load(p / 'weights.npz', allow_pickle=False) as weights:
            if shared_network:
                a.online[0].set_weights([weights[f'uav_0_p_{j}'] for j in range(len(a.online[0].get_weights()))])
            else:
                for i, net in enumerate(a.online):
                    net.set_weights([weights[f'uav_{i}_p_{j}'] for j in range(len(net.get_weights()))])
        a.sync()
        a.steps = meta['environment_steps']
        a.updates = meta['gradient_updates']
        return a, meta


def load_any_agent(folder, backend='numpy', device='cpu'):
    p = Path(folder)
    meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
    algo = meta.get('algorithm')
    fv = meta.get('format_version')
    if algo == 'ppo' or fv == 2:
        from .ppo import CentralizedPPOAgent
        return CentralizedPPOAgent.load(p, backend=backend, device=device)
    if algo == 'qmix' or fv == 3:
        from .marl import QMIXAgent
        return QMIXAgent.load(p, backend=backend, device=device)
    if algo == 'maddpg' or fv == 4:
        from .marl import MADDPGAgent
        return MADDPGAgent.load(p, backend=backend, device=device)
    if algo == 'mappo' or fv == 5:
        from .marl import MAPPOAgent
        return MAPPOAgent.load(p, backend=backend, device=device)
    return Agent.load(p, backend=backend, device=device)
