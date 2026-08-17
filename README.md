# 🐍 SnakeRL

A reinforcement-learning agent that learns to play Snake **from scratch** — and then
plays it live in your browser. No hand-coded strategy: a neural network trained by
trial and error, going from random flailing to a **~125-point average**.

<p align="center">
  <img src="assets/phosphor_snake_frame.svg" alt="The trained DQN mid-game, score 153" width="420">
  <br>
  <em>A real frame from the trained agent — score 153, packing the board in tight columns to avoid trapping itself.</em>
</p>

## What this is

The game is a browser Snake ([`index.html`](index.html)) on a **30×30 toroidal board**
(walls wrap; the only way to die is to hit yourself). The project trains agents to play
it and deploys the best one back into the browser.

https://luckysriram.github.io/SnakeRL/

- **Best agent:** a **Double-DQN** on a 15-feature engineered state → **greedy mean ≈ 125** (max 175).
- **Non-ML ceiling:** a BFS + flood-fill baseline → mean ≈ 842 (near the ~896 theoretical max).
- **Deployed:** the trained network is ported to dependency-free JavaScript
  ([`dqn_agent.js`](dqn_agent.js)) and plays live in the browser with an **Autopilot** toggle.

## Results

Greedy evaluation, 30–50 games each:

| Agent | Mean | Max | Notes |
|-------|-----:|----:|-------|
| Random | ~1 | — | baseline |
| DQN v1 — 11 features | 32.8 | 61 | danger + food direction only |
| DQN v2 — global flood-fill (13 feat) | 39.0 | 70 | one "free space" number |
| DQN v3 — directional flood-fill (15 feat) | 125.1 | 175 | the learned agent |
| Hybrid PPO + CNN | 14.2 | 53 | learned from raw board; plateaued |
| **Safe-DQN — DQN + flood-fill safety layer** ⭐ | **~520** | 534 | **deployed (Neural mode)** |
| BFS + flood-fill (non-ML) | 842.4 | 896 | classical baseline |
| **Hamiltonian + shortcuts (non-ML)** ⭐ | **896.0** | 896 | **fills the board — deployed (Perfect mode)** |

**Key findings:**
- A well-engineered 15-feature representation (DQN) decisively beat a from-scratch pixel
  CNN (PPO) at this compute budget. Good features can be worth more than a bigger network.
- Wrapping the DQN in a **flood-fill safety layer** (veto any move that cuts off the path
  back to the tail) lifted it from ~125 to **~520** — the network already knew *where* to
  go; it just needed to stop trapping itself. This learned + search hybrid is the deployed
  agent. (In the training env, which enforces a no-food "hunger leash", the same agent
  scores ~318 over 20 games; the browser game has no leash, so it reaches ~520.)

## How it works

The agent chooses one of **3 relative actions** each step — go *straight*, turn *left*,
turn *right* (reversing is structurally impossible, matching the game's no-reverse rule).

The 15-feature state fed to the network:

```
[0:3]   danger straight / right / left    (self-collision one step ahead)
[3:7]   heading one-hot: right, down, left, up
[7:11]  food direction (toroidal-shortest): left, right, up, down
[11:14] reachable free space after straight / right / left   (flood-fill)
[14]    normalized snake length
```

The **directional flood-fill** features (11–13) were the breakthrough: they tell the
agent how much open space each move leaves, so it stops sealing itself into pockets —
the failure mode that capped every earlier version. You can see it in the image above:
the snake lays itself down in tight parallel columns to keep its escape route open.

## Play it

**In the browser (no setup):** open [`index.html`](index.html), then click
**🤖 Autopilot** (or press **P**) to watch it play. Two agent modes:
**🧠 Neural** (the Safe-DQN, ~520) and **🐍 Perfect** (the Hamiltonian solver — tick
**Turbo** to watch it fill the whole board). Press P again to take over with Arrow keys / WASD.

**Live demo:** a self-running arcade version (the network baked in, auto-restarting) can
be published as a standalone page — see `ml/README.md` for the exporter that builds it.

## Train it yourself

```bash
cd ml
pip install -r requirements.txt        # numpy + torch (CPU is fine for the DQN)

python bfs_agent.py       # benchmark the non-ML ceiling
python dqn.py train       # train the DQN  -> model.pt   (a few minutes on CPU)
python dqn.py eval        # greedy evaluation
python export_dqn.py      # export model.pt -> ../dqn_agent.js for the browser
```

PPO (needs a CUDA build of torch to be practical):

```bash
python ppo_hybrid.py train   # CNN + engineered features on the raw board
```

## Repository layout

```
.
├── index.html              # the game + 🤖 Autopilot toggle (plays the trained net)
├── dqn_agent.js            # trained network ported to pure JS (verified vs PyTorch)
├── assets/                 # demo image
└── ml/                     # the reinforcement-learning project
    ├── snake_env.py        # headless game env (faithful port of index.html)
    ├── dqn.py              # Double-DQN agent + training/eval
    ├── bfs_agent.py        # non-ML BFS + flood-fill baseline (the ceiling)
    ├── ppo.py              # PPO + CNN on the raw grid (pixel agent)
    ├── ppo_hybrid.py       # PPO + CNN + engineered features (hybrid agent)
    ├── export_dqn.py       # PyTorch weights -> browser JS
    ├── model.pt            # the deployed DQN (~80 KB)
    └── README.md           # ML details, reward shaping, roadmap
```

## Roadmap

1. ✅ Faithful env + engineered state
2. ✅ Double-DQN with directional flood-fill (the mean-125 agent)
3. ✅ BFS + flood-fill baseline (the ceiling)
4. ✅ PPO + CNN (pixel and hybrid) — built; plateaued below the DQN
5. ✅ Export the trained net to the browser (Autopilot)
6. ✅ Safety-layer hybrid — DQN + flood-fill veto (~520, "Neural" mode)
7. ✅ Hamiltonian cycle + shortcuts — solves the board (896, "Perfect" mode)
8. ⬜ Entropy-annealed PPO — a real attempt to beat the DQN end-to-end
9. ⬜ Self-play speed-up: vectorized env, early-exit flood-fill

See [`ml/README.md`](ml/README.md) for the full technical write-up.

## License

[MIT](LICENSE).
