# SnakeRL — ML agent for the browser Snake game

A faithful Python port of `../index.html` plus a Double-DQN agent that learns to
play it, and a non-learning BFS baseline as a benchmark ceiling.

## Game rules (mirrored from `index.html`)

- 30×30 grid, **toroidal walls** — you can only die by self-collision.
- 3 relative actions: straight / turn-right / turn-left (reversing is impossible).
- Snake starts length 4 heading right; food spawns off-body.
- Theoretical max score ≈ 896 (fill the board).

## Files

| File | Purpose |
|------|---------|
| `snake_env.py` | Headless game + 11-feature engineered state. Run directly for a random-agent smoke test. |
| `bfs_agent.py` | BFS-to-food + flood-fill safety. **Non-ML baseline / ceiling.** |
| `dqn.py`       | Double-DQN agent (small MLP, replay, target net). Train and eval. |
| `safe_dqn.py`  | **Safety-layer hybrid** — DQN preference + flood-fill tail-reachability veto. **Deployed "Neural" mode (~520).** |
| `hamilton.py`  | Hamiltonian cycle + greedy shortcuts. **Solves the board (896). Deployed "Perfect" mode.** |

## Setup

```bash
cd ml
pip install -r requirements.txt        # numpy + torch
```

> `numpy` alone runs the env and the BFS baseline. `torch` is only needed for `dqn.py`.

## Run

```bash
python snake_env.py          # random-agent smoke test
python bfs_agent.py          # benchmark the baseline (mean/max/min over games)
python dqn.py train          # train the DQN -> model.pt
python dqn.py eval           # evaluate the saved model greedily
```

## Baseline result (measured)

BFS baseline over 5 games: **mean ≈ 782, max 876** — near the ~896 ceiling.
This is the number the learned agent is trying to approach.

## State representation (11 features)

```
[0:3]  danger straight / right / left   (self-collision one step ahead)
[3:7]  heading one-hot: right, down, left, up
[7:11] food direction (toroidal-shortest): left, right, up, down
```

## Reward shaping

+10 food · −10 death · −0.01 per step · ±0.1 distance-to-food shaping ·
−5 starvation timeout. Tune in `SnakeEnv.__init__` / `SnakeEnv.step`.

## Results (greedy eval, 30–50 games)

| Agent | Mean | Max | Min |
|-------|------|-----|-----|
| Random | ~1 | — | — |
| DQN v1 (11-feature) | 32.8 | 61 | 5 |
| DQN v2 (global flood-fill, 13-feature) | 39.0 | 70 | 8 |
| **DQN v3 (directional flood-fill, 15-feature)** ⭐ | **125.1** | **175** | **76** |
| Hybrid PPO+CNN (plateaued) | 14.2 | 53 | 0 |
| BFS baseline (non-ML ceiling) | 842.4 | 896 | 672 |

`model.pt` is the deployed v3 DQN.

## Deployment (Phase 6)

`export_dqn.py` exports `model.pt` to `../dqn_agent.js` — a dependency-free JS
port of the network + 15-feature state extraction. `index.html` loads it and
adds an **Autopilot** toggle (button or `P` key) that lets the DQN play live.
The JS port was numerically verified against PyTorch (0 action mismatches over
400 states) and plays at ~127 in-browser.

> Note: deploying revealed a collision bug in the original `index.html` — it
> checked self-collision against the *full* snake, so following your own tail
> was fatal. Fixed to match the training env (the tail vacates its cell), which
> is the correct Snake rule and what lets the agent reach its true skill.

## Roadmap (from the plan)

1. ✅ Faithful env + engineered state
2. ✅ Double-DQN training loop
3. ✅ BFS baseline / ceiling
4. ✅ Flood-fill "reachable free space" reward (directional) — DQN v3, mean 125
5. ✅ PPO + CNN on the raw grid — built & trained; plateaued below the DQN
6. ✅ Export weights → run live in `index.html` (pure-JS agent, Autopilot toggle)
