"""
PPO + CNN agent for SnakeEnv (grid observation, 3 relative actions).

Phase 5: the agent sees the whole 30x30 board as a 4-channel image and learns
spatial reasoning about its own body — the thing the 15-feature DQN could not do.

Design notes:
  * CNN uses circular padding so convolutions WRAP around edges, matching the
    game's toroidal walls (index.html `wrap`).
  * Synchronous vectorized envs (a list) for rollout throughput.
  * Standard PPO: GAE(lambda), clipped surrogate, value + entropy terms.
  * Runs on GPU if a CUDA torch build is installed, else CPU.

Usage:
    python ppo.py train        # train -> ppo_model.pt
    python ppo.py eval         # greedy eval of ppo_model.pt
"""

import sys
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from snake_env import SnakeEnv

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ActorCritic(nn.Module):
    def __init__(self, channels=4, actions=3, grid=30):
        super().__init__()
        # circular padding on the wrap-preserving convs; the strided conv
        # downsamples 30 -> 15 to keep the fully-connected layer small (4GB GPU).
        self.features = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1, padding_mode="circular"), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),        # 30 -> 15
            nn.Conv2d(64, 64, 3, padding=1, padding_mode="circular"), nn.ReLU(),
        )
        feat = 64 * (grid // 2) * (grid // 2)
        self.fc = nn.Sequential(nn.Linear(feat, 512), nn.ReLU())
        self.pi = nn.Linear(512, actions)
        self.v = nn.Linear(512, 1)

    def forward(self, x):
        z = self.fc(self.features(x).flatten(1))
        return self.pi(z), self.v(z).squeeze(-1)


def make_envs(n, seed0, grid=30):
    return [SnakeEnv(width=grid, height=grid, seed=seed0 + i, obs_mode="grid")
            for i in range(n)]


def train(updates=3000, num_envs=16, rollout=128, save_path="ppo_model.pt",
          grid=30, log_every=10):
    envs = make_envs(num_envs, seed0=1000, grid=grid)
    obs = np.stack([e.reset() for e in envs])          # (N, 4, H, W)

    net = ActorCritic(grid=grid).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=2.5e-4)

    gamma, lam, clip = 0.99, 0.95, 0.2
    ent_coef, vf_coef = 0.01, 0.5
    epochs, minibatch = 4, 256

    ep_scores = []                                     # finished-episode scores
    best_mean = -1.0

    for upd in range(1, updates + 1):
        # storage
        b_obs = np.zeros((rollout, num_envs, 4, grid, grid), dtype=np.float32)
        b_act = np.zeros((rollout, num_envs), dtype=np.int64)
        b_logp = np.zeros((rollout, num_envs), dtype=np.float32)
        b_val = np.zeros((rollout, num_envs), dtype=np.float32)
        b_rew = np.zeros((rollout, num_envs), dtype=np.float32)
        b_done = np.zeros((rollout, num_envs), dtype=np.float32)

        # ---- collect rollout ----
        for t in range(rollout):
            b_obs[t] = obs
            with torch.no_grad():
                logits, value = net(torch.from_numpy(obs).to(DEVICE))
                dist = Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
            acts = action.cpu().numpy()
            b_act[t], b_logp[t] = acts, logp.cpu().numpy()
            b_val[t] = value.cpu().numpy()

            for i, e in enumerate(envs):
                _, r, done, info = e.step(int(acts[i]))
                b_rew[t, i] = r
                b_done[t, i] = float(done)
                if done:
                    ep_scores.append(info["score"])
                    obs[i] = e.reset()
                else:
                    obs[i] = e._get_state()

        # ---- bootstrap value + GAE ----
        with torch.no_grad():
            _, last_val = net(torch.from_numpy(obs).to(DEVICE))
            last_val = last_val.cpu().numpy()

        adv = np.zeros_like(b_rew)
        gae = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(rollout)):
            next_val = last_val if t == rollout - 1 else b_val[t + 1]
            mask = 1.0 - b_done[t]
            delta = b_rew[t] + gamma * next_val * mask - b_val[t]
            gae = delta + gamma * lam * mask * gae
            adv[t] = gae
        ret = adv + b_val

        # ---- flatten batch ----
        f_obs = torch.from_numpy(b_obs.reshape(-1, 4, grid, grid)).to(DEVICE)
        f_act = torch.from_numpy(b_act.reshape(-1)).to(DEVICE)
        f_logp = torch.from_numpy(b_logp.reshape(-1)).to(DEVICE)
        f_adv = torch.from_numpy(adv.reshape(-1)).to(DEVICE)
        f_ret = torch.from_numpy(ret.reshape(-1)).to(DEVICE)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        n = f_obs.shape[0]
        # ---- PPO update ----
        for _ in range(epochs):
            idx = torch.randperm(n, device=DEVICE)
            for s in range(0, n, minibatch):
                mb = idx[s:s + minibatch]
                logits, value = net(f_obs[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()
                a = f_adv[mb]
                l1 = ratio * a
                l2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a
                pi_loss = -torch.min(l1, l2).mean()
                v_loss = (value - f_ret[mb]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + vf_coef * v_loss - ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if upd % log_every == 0 and ep_scores:
            recent = ep_scores[-200:]
            mean = float(np.mean(recent))
            print(f"upd {upd:>5} | episodes {len(ep_scores):>6} | "
                  f"mean score {mean:6.2f} | max {max(recent):>4} | "
                  f"steps {upd*num_envs*rollout:,}")
            if mean > best_mean:
                best_mean = mean
                torch.save(net.state_dict(), save_path)

    torch.save(net.state_dict(), save_path)
    print(f"saved -> {save_path} (best mean {best_mean:.2f}) on {DEVICE}")


def evaluate(games=30, model_path="ppo_model.pt", grid=30, seed=0):
    net = ActorCritic(grid=grid).to(DEVICE)
    net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    net.eval()
    scores = []
    for g in range(games):
        env = SnakeEnv(width=grid, height=grid, seed=seed + g,
                       shaping=False, obs_mode="grid")
        s = env.reset()
        while not env.done:
            with torch.no_grad():
                logits, _ = net(torch.from_numpy(s).unsqueeze(0).to(DEVICE))
                a = int(logits.argmax(1).item())
            s, _, _, info = env.step(a)
        scores.append(info["score"])
    print(f"PPO over {games} games: mean={np.mean(scores):.1f} "
          f"max={max(scores)} min={min(scores)} on {DEVICE}")
    return scores


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        train()
    elif cmd == "eval":
        evaluate()
    else:
        print("usage: python ppo.py [train|eval]")
