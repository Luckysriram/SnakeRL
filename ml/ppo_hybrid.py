"""
Hybrid PPO for SnakeEnv — the "serious" agent.

Fixes the pure-pixel PPO that collapsed to circling by combining:
  * a CNN over the raw 30x30 board (spatial reasoning about the body), and
  * the 15 engineered features (danger dirs, food dir, directional free space)
    concatenated in before the policy/value heads — the informative shortcuts
    that let the DQN reach mean 125.

Plus reward/exploration fixes:
  * env now uses a short, length-scaled hunger leash (kills toroidal circling),
  * entropy coefficient raised to 0.02 to keep exploring early.

Obs comes from SnakeEnv(obs_mode="hybrid") as a (grid(4,H,W), vec(15,)) tuple.

Usage:
    python ppo_hybrid.py train    # -> ppo_hybrid.pt
    python ppo_hybrid.py eval
"""

import sys
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from snake_env import SnakeEnv

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HybridActorCritic(nn.Module):
    def __init__(self, channels=4, vec_dim=15, actions=3, grid=30):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1, padding_mode="circular"), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),        # 30 -> 15
            nn.Conv2d(64, 64, 3, padding=1, padding_mode="circular"), nn.ReLU(),
        )
        feat = 64 * (grid // 2) * (grid // 2)
        self.grid_fc = nn.Sequential(nn.Linear(feat, 256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256 + vec_dim, 256), nn.ReLU())
        self.pi = nn.Linear(256, actions)
        self.v = nn.Linear(256, 1)

    def forward(self, grid, vec):
        g = self.grid_fc(self.features(grid).flatten(1))
        z = self.head(torch.cat([g, vec], dim=1))
        return self.pi(z), self.v(z).squeeze(-1)


def make_envs(n, seed0, grid=30):
    return [SnakeEnv(width=grid, height=grid, seed=seed0 + i, obs_mode="hybrid")
            for i in range(n)]


def _split(obs_list, grid):
    """list of (grid, vec) -> stacked (N,4,H,W), (N,15) arrays."""
    grids = np.stack([o[0] for o in obs_list])
    vecs = np.stack([o[1] for o in obs_list])
    return grids, vecs


def train(updates=4000, num_envs=16, rollout=128, save_path="ppo_hybrid.pt",
          grid=30, vec_dim=15, log_every=10,
          resume=None, start_update=0, best_mean_init=-1.0):
    envs = make_envs(num_envs, seed0=2000, grid=grid)
    g_obs, v_obs = _split([e.reset() for e in envs], grid)

    net = HybridActorCritic(vec_dim=vec_dim, grid=grid).to(DEVICE)
    if resume:
        net.load_state_dict(torch.load(resume, map_location=DEVICE))
        print(f"resumed weights from {resume}; continuing at update {start_update}, "
              f"best_mean floor {best_mean_init}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=2.5e-4)

    gamma, lam, clip = 0.99, 0.95, 0.2
    ent_coef, vf_coef = 0.02, 0.5
    epochs, minibatch = 4, 256

    # `updates` is the TARGET total; start_update is where we resume from.
    ep_scores, best_mean = [], best_mean_init

    for upd in range(start_update + 1, updates + 1):
        b_g = np.zeros((rollout, num_envs, 4, grid, grid), dtype=np.float32)
        b_v = np.zeros((rollout, num_envs, vec_dim), dtype=np.float32)
        b_act = np.zeros((rollout, num_envs), dtype=np.int64)
        b_logp = np.zeros((rollout, num_envs), dtype=np.float32)
        b_val = np.zeros((rollout, num_envs), dtype=np.float32)
        b_rew = np.zeros((rollout, num_envs), dtype=np.float32)
        b_done = np.zeros((rollout, num_envs), dtype=np.float32)

        for t in range(rollout):
            b_g[t], b_v[t] = g_obs, v_obs
            with torch.no_grad():
                logits, value = net(torch.from_numpy(g_obs).to(DEVICE),
                                    torch.from_numpy(v_obs).to(DEVICE))
                dist = Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
            acts = action.cpu().numpy()
            b_act[t], b_logp[t], b_val[t] = acts, logp.cpu().numpy(), value.cpu().numpy()

            next_g, next_v = [], []
            for i, e in enumerate(envs):
                obs, r, done, info = e.step(int(acts[i]))
                b_rew[t, i], b_done[t, i] = r, float(done)
                if done:
                    ep_scores.append(info["score"])
                    obs = e.reset()
                next_g.append(obs[0]); next_v.append(obs[1])
            g_obs, v_obs = np.stack(next_g), np.stack(next_v)

        with torch.no_grad():
            _, last_val = net(torch.from_numpy(g_obs).to(DEVICE),
                              torch.from_numpy(v_obs).to(DEVICE))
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

        f_g = torch.from_numpy(b_g.reshape(-1, 4, grid, grid)).to(DEVICE)
        f_v = torch.from_numpy(b_v.reshape(-1, vec_dim)).to(DEVICE)
        f_act = torch.from_numpy(b_act.reshape(-1)).to(DEVICE)
        f_logp = torch.from_numpy(b_logp.reshape(-1)).to(DEVICE)
        f_adv = torch.from_numpy(adv.reshape(-1)).to(DEVICE)
        f_ret = torch.from_numpy(ret.reshape(-1)).to(DEVICE)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        n = f_g.shape[0]
        for _ in range(epochs):
            idx = torch.randperm(n, device=DEVICE)
            for s in range(0, n, minibatch):
                mb = idx[s:s + minibatch]
                logits, value = net(f_g[mb], f_v[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()
                a = f_adv[mb]
                pi_loss = -torch.min(ratio * a,
                                     torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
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
                  f"mean {mean:6.2f} | max {max(recent):>4} | "
                  f"steps {upd*num_envs*rollout:,}", flush=True)
            if mean > best_mean:
                best_mean = mean
                torch.save(net.state_dict(), save_path)

    torch.save(net.state_dict(), save_path)
    print(f"saved -> {save_path} (best mean {best_mean:.2f}) on {DEVICE}")


def evaluate(games=30, model_path="ppo_hybrid.pt", grid=30, vec_dim=15, seed=0):
    net = HybridActorCritic(vec_dim=vec_dim, grid=grid).to(DEVICE)
    net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    net.eval()
    scores = []
    for g in range(games):
        env = SnakeEnv(width=grid, height=grid, seed=seed + g,
                       shaping=False, obs_mode="hybrid")
        obs = env.reset()
        while not env.done:
            with torch.no_grad():
                gt = torch.from_numpy(obs[0]).unsqueeze(0).to(DEVICE)
                vt = torch.from_numpy(obs[1]).unsqueeze(0).to(DEVICE)
                a = int(net(gt, vt)[0].argmax(1).item())
            obs, _, _, info = env.step(a)
        scores.append(info["score"])
    print(f"Hybrid PPO over {games} games: mean={np.mean(scores):.1f} "
          f"max={max(scores)} min={min(scores)} on {DEVICE}")
    return scores


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        train()
    elif cmd == "resume":
        # python ppo_hybrid.py resume [start_update] [target_updates]
        start = int(sys.argv[2]) if len(sys.argv) > 2 else 2300
        target = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
        train(updates=target, resume="ppo_hybrid.pt",
              start_update=start, best_mean_init=45.0)
    elif cmd == "eval":
        evaluate()
    else:
        print("usage: python ppo_hybrid.py [train|resume|eval]")
