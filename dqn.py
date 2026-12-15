"""DQN en NumPy pur (aucune dependance ML externe).

- MLP 20 -> 64 -> 64 -> 3 (ReLU), initialisation He
- Double DQN: le reseau en ligne choisit l'action, le cible evalue
- Replay buffer circulaire
- Optimiseur Adam fait maison
- Epsilon-greedy decroissant lineairement
"""
import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.W = []
        self.b = []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i])
            self.W.append(rng.normal(0, scale, (sizes[i], sizes[i + 1])).astype(np.float64))
            self.b.append(np.zeros(sizes[i + 1], dtype=np.float64))
        # Adam state
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, x):
        h = x
        self._hs = [x]
        self._zs = []
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]
            self._zs.append(z)
            h = np.maximum(0, z)
            self._hs.append(h)
        out = h @ self.W[-1] + self.b[-1]
        return out

    def backward(self, dout):
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)
        dh = dout
        for i in reversed(range(len(self.W))):
            grads_W[i] = self._hs[i].T @ dh
            grads_b[i] = dh.sum(axis=0)
            if i > 0:
                dh = dh @ self.W[i].T
                dh = dh * (self._zs[i - 1] > 0)
        return grads_W, grads_b

    def adam_step(self, grads_W, grads_b, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        bc1 = 1 - b1 ** self.t
        bc2 = 1 - b2 ** self.t
        for i in range(len(self.W)):
            self.mW[i] = b1 * self.mW[i] + (1 - b1) * grads_W[i]
            self.vW[i] = b2 * self.vW[i] + (1 - b2) * grads_W[i] ** 2
            self.W[i] -= lr * (self.mW[i] / bc1) / (np.sqrt(self.vW[i] / bc2) + eps)
            self.mb[i] = b1 * self.mb[i] + (1 - b1) * grads_b[i]
            self.vb[i] = b2 * self.vb[i] + (1 - b2) * grads_b[i] ** 2
            self.b[i] -= lr * (self.mb[i] / bc1) / (np.sqrt(self.vb[i] / bc2) + eps)

    def copy_from(self, other):
        for i in range(len(self.W)):
            self.W[i] = other.W[i].copy()
            self.b[i] = other.b[i].copy()


class ReplayBuffer:
    def __init__(self, capacity, rng):
        self.capacity = capacity
        self.rng = rng
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []

    def __len__(self):
        return len(self.actions)

    def push(self, s, a, r, ns, d):
        if len(self.actions) >= self.capacity:
            idx = self.rng.integers(0, self.capacity)
            self.states[idx] = s; self.actions[idx] = a; self.rewards[idx] = r
            self.next_states[idx] = ns; self.dones[idx] = d
            return
        self.states.append(s); self.actions.append(a); self.rewards.append(r)
        self.next_states.append(ns); self.dones.append(d)

    def sample(self, batch):
        idx = self.rng.integers(0, len(self.actions), batch)
        return (np.array([self.states[i] for i in idx]),
                np.array([self.actions[i] for i in idx]),
                np.array([self.rewards[i] for i in idx], dtype=np.float64),
                np.array([self.next_states[i] for i in idx]),
                np.array([self.dones[i] for i in idx], dtype=np.float64))


class DQNAgent:
    def __init__(self, state_dim=20, n_actions=3, hidden=(64, 64), seed=0,
                 gamma=0.95, lr=1e-3, buffer_capacity=20000, batch=64,
                 target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=40000):
        self.rng = np.random.default_rng(seed)
        sizes = [state_dim, *hidden, n_actions]
        self.online = MLP(sizes, self.rng)
        self.target = MLP(sizes, self.rng)
        self.target.copy_from(self.online)
        self.buffer = ReplayBuffer(buffer_capacity, self.rng)
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = lr
        self.batch = batch
        self.target_update = target_update
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.steps_done = 0
        self.learn_steps = 0

    def epsilon(self):
        frac = min(1.0, self.steps_done / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, greedy=False):
        self.steps_done += 1
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.integers(0, self.n_actions))
        q = self.online.forward(state.reshape(1, -1))[0]
        return int(np.argmax(q))

    def remember(self, s, a, r, ns, d):
        self.buffer.push(s, a, r, ns, d)

    def learn(self):
        if len(self.buffer) < self.batch:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch)
        # Double DQN: action choisie par le reseau en ligne, evaluee par le cible
        q_next_online = self.online.forward(next_states)
        best = np.argmax(q_next_online, axis=1)
        q_next_target = self.target.forward(next_states)
        q_next = q_next_target[np.arange(len(best)), best]
        targets = rewards + self.gamma * (1 - dones) * q_next
        q = self.online.forward(states)
        pred = q[np.arange(len(actions)), actions]
        err = pred - targets
        loss = float(np.mean(err ** 2))
        dout = np.zeros_like(q)
        dout[np.arange(len(actions)), actions] = 2 * err / len(actions)
        grads_W, grads_b = self.online.backward(dout)
        self.online.adam_step(grads_W, grads_b, lr=self.lr)
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.target.copy_from(self.online)
        return loss
