"""Cùng MLP và Dueling Network cho CPU NumPy và PyTorch tùy chọn. Model NPZ dùng chung hai backend."""
import numpy as np


class NumpyNetwork:
    def __init__(self, dims, seed=0, learning_rate=.0003, dueling=False):
        self.dims = list(dims)
        self.lr = learning_rate
        self.dueling = dueling
        self.step_count = 0
        rng = np.random.default_rng(seed)

        if not dueling:
            self.weights = [(rng.standard_normal((a, b)) * np.sqrt(2/a)).astype(np.float32)
                            for a, b in zip(dims[:-1], dims[1:])]
            self.biases = [np.zeros(b, dtype=np.float32) for b in dims[1:]]
        else:
            feat_dims = dims[:-1]
            self.weights = [(rng.standard_normal((a, b)) * np.sqrt(2/a)).astype(np.float32)
                            for a, b in zip(feat_dims[:-1], feat_dims[1:])]
            self.biases = [np.zeros(b, dtype=np.float32) for b in feat_dims[1:]]
            h_dim = feat_dims[-1]
            a_dim = dims[-1]
            self.w_val = (rng.standard_normal((h_dim, 1)) * np.sqrt(2/h_dim)).astype(np.float32)
            self.b_val = np.zeros(1, dtype=np.float32)
            self.w_adv = (rng.standard_normal((h_dim, a_dim)) * np.sqrt(2/h_dim)).astype(np.float32)
            self.b_adv = np.zeros(a_dim, dtype=np.float32)

        self.m = [np.zeros_like(p) for p in self.parameters()]
        self.v = [np.zeros_like(p) for p in self.parameters()]

    def parameters(self):
        params = [p for pair in zip(self.weights, self.biases) for p in pair]
        if self.dueling:
            params.extend([self.w_val, self.b_val, self.w_adv, self.b_adv])
        return params

    def predict(self, x):
        x = np.asarray(x, dtype=np.float32)
        if not self.dueling:
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                x = x @ w + b
                if i < len(self.weights) - 1:
                    x = np.maximum(x, 0)
            return x
        else:
            for w, b in zip(self.weights, self.biases):
                x = np.maximum(x @ w + b, 0)
            val = x @ self.w_val + self.b_val
            adv = x @ self.w_adv + self.b_adv
            return val + adv - adv.mean(axis=-1, keepdims=True)

    def gradients(self, x, actions, targets):
        if not self.dueling:
            acts = [np.asarray(x, dtype=np.float32)]
            zs = []
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                z = acts[-1] @ w + b
                zs.append(z)
                acts.append(np.maximum(z, 0) if i < len(self.weights) - 1 else z)
            idx = np.arange(len(x))
            err = acts[-1][idx, actions] - targets
            loss = np.where(np.abs(err) <= 1, .5 * err**2, np.abs(err) - .5).mean()
            delta = np.zeros_like(acts[-1])
            delta[idx, actions] = np.clip(err, -1, 1) / len(x)
            gradients = []
            for i in range(len(self.weights) - 1, -1, -1):
                gradients[0:0] = [acts[i].T @ delta, delta.sum(axis=0)]
                if i:
                    delta = (delta @ self.weights[i].T) * (zs[i-1] > 0)
            return float(loss), gradients
        else:
            acts = [np.asarray(x, dtype=np.float32)]
            zs = []
            cur = acts[0]
            for w, b in zip(self.weights, self.biases):
                z = cur @ w + b
                zs.append(z)
                cur = np.maximum(z, 0)
                acts.append(cur)
            h = cur
            val = h @ self.w_val + self.b_val
            adv = h @ self.w_adv + self.b_adv
            q = val + adv - adv.mean(axis=1, keepdims=True)
            idx = np.arange(len(x))
            err = q[idx, actions] - targets
            loss = np.where(np.abs(err) <= 1, .5 * err**2, np.abs(err) - .5).mean()
            delta_q = np.zeros_like(q)
            delta_q[idx, actions] = np.clip(err, -1, 1) / len(x)

            delta_v = delta_q.sum(axis=1, keepdims=True)
            delta_adv = delta_q - (1.0 / q.shape[1]) * delta_v
            grad_w_val = h.T @ delta_v
            grad_b_val = delta_v.sum(axis=0)
            grad_w_adv = h.T @ delta_adv
            grad_b_adv = delta_adv.sum(axis=0)

            delta = (delta_v @ self.w_val.T + delta_adv @ self.w_adv.T) * (zs[-1] > 0)
            feat_grads = []
            for i in range(len(self.weights) - 1, -1, -1):
                feat_grads[0:0] = [acts[i].T @ delta, delta.sum(axis=0)]
                if i > 0:
                    delta = (delta @ self.weights[i].T) * (zs[i-1] > 0)
            all_grads = feat_grads + [grad_w_val, grad_b_val, grad_w_adv, grad_b_adv]
            return float(loss), all_grads

    def train_batch(self, x, actions, targets):
        loss, grads = self.gradients(x, actions, targets)
        norm = np.sqrt(sum(float(np.square(g).sum()) for g in grads))
        scale = min(1., 10 / (norm + 1e-12))
        self.step_count += 1
        for i, (p, g) in enumerate(zip(self.parameters(), grads)):
            g = g * scale
            self.m[i] = .9 * self.m[i] + .1 * g
            self.v[i] = .999 * self.v[i] + .001 * g * g
            self.p_step = self.lr * (self.m[i] / (1 - .9**self.step_count)) / (np.sqrt(self.v[i] / (1 - .999**self.step_count)) + 1e-8)
            p -= self.p_step
        return loss

    def get_weights(self):
        return [p.copy() for p in self.parameters()]

    def set_weights(self, params):
        for p, q in zip(self.parameters(), params):
            if p.shape != q.shape:
                raise ValueError(f"Sai kích thước trọng số: {p.shape} vs {q.shape}")
            p[:] = q


class TorchNetwork:
    def __init__(self, dims, seed=0, learning_rate=.0003, device='cpu', dueling=False):
        import torch
        self.torch = torch
        self.dims = list(dims)
        self.device = device
        self.dueling = dueling
        torch.manual_seed(seed)

        if not dueling:
            layers = []
            for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
                layers.append(torch.nn.Linear(a, b))
                if i < len(dims) - 2:
                    layers.append(torch.nn.ReLU())
            self.model = torch.nn.Sequential(*layers).to(device)
        else:
            class TorchDueling(torch.nn.Module):
                def __init__(self, dims):
                    super().__init__()
                    feat = []
                    feat_dims = dims[:-1]
                    for a, b in zip(feat_dims[:-1], feat_dims[1:]):
                        feat.append(torch.nn.Linear(a, b))
                        feat.append(torch.nn.ReLU())
                    self.feature = torch.nn.Sequential(*feat)
                    h, a = feat_dims[-1], dims[-1]
                    self.val = torch.nn.Linear(h, 1)
                    self.adv = torch.nn.Linear(h, a)

                def forward(self, x):
                    f = self.feature(x)
                    v = self.val(f)
                    adv = self.adv(f)
                    return v + adv - adv.mean(dim=-1, keepdim=True)

            self.model = TorchDueling(dims).to(device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def predict(self, x):
        with self.torch.no_grad():
            return self.model(self.torch.as_tensor(x, dtype=self.torch.float32, device=self.device)).cpu().numpy()

    def train_batch(self, x, actions, targets):
        t = self.torch
        x = t.as_tensor(x, dtype=t.float32, device=self.device)
        actions = t.as_tensor(actions, dtype=t.long, device=self.device)
        targets = t.as_tensor(targets, dtype=t.float32, device=self.device)
        q = self.model(x).gather(1, actions[:, None]).squeeze(1)
        loss = t.nn.functional.smooth_l1_loss(q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(self.model.parameters(), 10)
        self.optimizer.step()
        return float(loss.detach().cpu())

    def get_weights(self):
        params = []
        if not self.dueling:
            for layer in self.model:
                if isinstance(layer, self.torch.nn.Linear):
                    params.extend([layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy()])
        else:
            for layer in self.model.feature:
                if isinstance(layer, self.torch.nn.Linear):
                    params.extend([layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy()])
            params.extend([self.model.val.weight.detach().cpu().numpy().T.copy(), self.model.val.bias.detach().cpu().numpy().copy()])
            params.extend([self.model.adv.weight.detach().cpu().numpy().T.copy(), self.model.adv.bias.detach().cpu().numpy().copy()])
        return params

    def set_weights(self, params):
        with self.torch.no_grad():
            i = 0
            if not self.dueling:
                for layer in self.model:
                    if isinstance(layer, self.torch.nn.Linear):
                        layer.weight.copy_(self.torch.as_tensor(params[i].T, device=self.device))
                        layer.bias.copy_(self.torch.as_tensor(params[i+1], device=self.device))
                        i += 2
            else:
                for layer in self.model.feature:
                    if isinstance(layer, self.torch.nn.Linear):
                        layer.weight.copy_(self.torch.as_tensor(params[i].T, device=self.device))
                        layer.bias.copy_(self.torch.as_tensor(params[i+1], device=self.device))
                        i += 2
                self.model.val.weight.copy_(self.torch.as_tensor(params[i].T, device=self.device))
                self.model.val.bias.copy_(self.torch.as_tensor(params[i+1], device=self.device))
                i += 2
                self.model.adv.weight.copy_(self.torch.as_tensor(params[i].T, device=self.device))
                self.model.adv.bias.copy_(self.torch.as_tensor(params[i+1], device=self.device))
                i += 2


def choose_backend(backend='auto', device='auto'):
    if backend == 'numpy':
        if device == 'cuda':
            raise ValueError("CUDA cần --backend torch và PyTorch có CUDA.")
        return 'numpy', 'cpu'
    try:
        import torch
    except ImportError:
        if backend == 'torch' or device == 'cuda':
            raise ValueError("Chưa cài PyTorch. Dùng --backend numpy --device cpu hoặc cài PyTorch.")
        return 'numpy', 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError("PyTorch chưa thấy CUDA. Dùng --device cpu.")
    actual = 'cuda' if (device == 'cuda' or (device == 'auto' and torch.cuda.is_available())) else 'cpu'
    torch.set_num_threads(1)
    return 'torch', actual


def make_network(dims, seed, lr, backend='numpy', device='cpu', dueling=False):
    if backend == 'torch':
        return TorchNetwork(dims, seed, lr, device, dueling=dueling)
    return NumpyNetwork(dims, seed, lr, dueling=dueling)
