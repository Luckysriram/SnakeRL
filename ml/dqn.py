"""
Double-DQN agent for SnakeEnv (engineered 11-feature state, 3 actions).

Trains a small MLP on CPU in a few minutes. Includes:
  * experience replay
  * target network (soft-synced)
  * Double-DQN target (online net selects action, target net evaluates it)
  * epsilon-greedy with exponential decay

Usage:
    python dqn.py train        # train and save model.pt
    python dqn.py eval         # load model.pt and evaluate greedily
"""

import sys
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from snake_env import SnakeEnv

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class QNet(nn.Module):
    def __init__(self, in_dim=15, hidden=128, actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buf = deque(maxlen=capacity)

    def push(self, *transition):
        self.buf.append(transition)

    def sample(self, batch):
        items = random.sample(self.buf, batch)
        s, a, r, s2, d = zip(*items)
        return (torch.tensor(np.array(s), dtype=torch.float32, device=DEVICE),
                torch.tensor(a, dtype=torch.int64, device=DEVICE).unsqueeze(1),
                torch.tensor(r, dtype=torch.float32, device=DEVICE).unsqueeze(1),
                torch.tensor(np.array(s2), dtype=torch.float32, device=DEVICE),
                torch.tensor(d, dtype=torch.float32, device=DEVICE).unsqueeze(1))

    def __len__(self):
        return len(self.buf)


def train(episodes=6000, save_path="model.pt"):
    env = SnakeEnv(seed=42)
    online = QNet().to(DEVICE)
    target = QNet().to(DEVICE)
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=1e-3)
    buffer = ReplayBuffer()

    gamma = 0.95
    batch = 128
    eps, eps_min, eps_decay = 1.0, 0.02, 0.9994   # slower decay for the longer run
    tau = 0.01                    # soft target update
    warmup = 1000

    recent_scores = deque(maxlen=100)
    best_mean = -1.0

    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        while not done:
            if random.random() < eps:
                a = random.randrange(env.action_space_n)
            else:
                with torch.no_grad():
                    q = online(torch.tensor(s, device=DEVICE).unsqueeze(0))
                    a = int(q.argmax(1).item())

            s2, r, done, info = env.step(a)
            buffer.push(s, a, r, s2, float(done))
            s = s2

            if len(buffer) >= warmup:
                bs, ba, br, bs2, bd = buffer.sample(batch)
                # Double-DQN: online picks argmax, target evaluates it
                with torch.no_grad():
                    next_a = online(bs2).argmax(1, keepdim=True)
                    next_q = target(bs2).gather(1, next_a)
                    tgt = br + gamma * next_q * (1 - bd)
                q = online(bs).gather(1, ba)
                loss = nn.functional.smooth_l1_loss(q, tgt)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                opt.step()
                # soft-update target
                for tp, op in zip(target.parameters(), online.parameters()):
                    tp.data.mul_(1 - tau).add_(tau * op.data)

        eps = max(eps_min, eps * eps_decay)
        recent_scores.append(info["score"])

        if ep % 50 == 0:
            mean = np.mean(recent_scores)
            print(f"ep {ep:>5} | eps {eps:.3f} | "
                  f"mean score (last 100): {mean:.2f} | best cell {max(recent_scores)}")
            if mean > best_mean:
                best_mean = mean
                torch.save(online.state_dict(), save_path)

    torch.save(online.state_dict(), save_path)
    print(f"saved -> {save_path} (best mean score {best_mean:.2f})")


def evaluate(games=50, model_path="model.pt", seed=0):
    net = QNet().to(DEVICE)
    net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    net.eval()
    scores = []
    for g in range(games):
        env = SnakeEnv(seed=seed + g, shaping=False)
        s = env.reset()
        while not env.done:
            with torch.no_grad():
                a = int(net(torch.tensor(s, device=DEVICE).unsqueeze(0)).argmax(1).item())
            s, _, _, info = env.step(a)
        scores.append(info["score"])
    print(f"DQN over {games} games: mean={np.mean(scores):.1f} "
          f"max={max(scores)} min={min(scores)}")
    return scores


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        train()
    elif cmd == "eval":
        evaluate()
    else:
        print("usage: python dqn.py [train|eval]")
