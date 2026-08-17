"""
Safety-layer hybrid: the trained DQN proposes, a flood-fill safety check disposes.

The DQN (model.pt) is excellent at seeking food but plateaus at ~125 because it
walks itself into pockets it can't escape. This wrapper keeps the network's
preferences but filters them through a classical survival check:

  1. Rank the 3 actions by the DQN's Q-values (its preference order).
  2. Take the highest-Q action that is SAFE, where "safe" means: after the move,
     the head can still reach the snake's own tail via a flood-fill over free
     cells (an escape route exists — the standard tail-reachability heuristic).
  3. If no move is safe (late endgame), fall back to the move that leaves the
     most reachable free space, to survive as long as possible.

This is a learned + search hybrid: the net decides *where to go*, the search
guarantees the snake doesn't seal itself in. Rules mirror snake_env exactly
(toroidal wrap, tail vacates its cell unless eating).

Usage:
    python safe_dqn.py            # evaluate safe-DQN vs plain DQN
"""

from collections import deque

import numpy as np
import torch

from snake_env import SnakeEnv, DIRS, _turn_right, _turn_left
from dqn import QNet

DEVICE = "cpu"


def _reachable(start, target, blocked, w, h):
    """Can we reach `target` from `start` over cells not in `blocked` (toroidal)?"""
    q = deque([start])
    seen = {start}
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == target:
            return True
        for dx, dy in DIRS:
            nxt = ((cx + dx) % w, (cy + dy) % h)
            if nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                q.append(nxt)
    return False


def _simulate(snake, direction, food, w, h):
    """Return (head, new_snake, eats) for moving `snake` one step in `direction`."""
    hx, hy = snake[0]
    head = ((hx + direction[0]) % w, (hy + direction[1]) % h)
    eats = (food is not None and head == food)
    new_snake = [head] + list(snake) if eats else [head] + list(snake[:-1])
    return head, new_snake, eats


def _is_safe(snake, direction, food, w, h):
    """A move is safe if it doesn't self-collide and leaves a path to the tail."""
    head, new_snake, eats = _simulate(snake, direction, food, w, h)
    # env collision rule: colliding with the tail is fine (it vacates) unless eating
    body = snake if eats else snake[:-1]
    if head in set(body):
        return False
    tail = new_snake[-1]
    blocked = set(new_snake[:-1])          # tail is escapable
    return _reachable(head, tail, blocked, w, h)


def _reach_size(snake, direction, food, w, h):
    """Free cells reachable from the head after the move (survival fallback)."""
    head, new_snake, _ = _simulate(snake, direction, food, w, h)
    blocked = set(new_snake[:-1])
    seen = {head}
    stack = [head]
    while stack:
        cx, cy = stack.pop()
        for dx, dy in DIRS:
            nxt = ((cx + dx) % w, (cy + dy) % h)
            if nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen)


def choose_action(env, net):
    """DQN preference filtered by the safety layer."""
    with torch.no_grad():
        q = net(torch.tensor(env._get_state(), device=DEVICE).unsqueeze(0))[0].tolist()
    order = sorted(range(3), key=lambda a: q[a], reverse=True)

    d = env.direction
    cand = {0: d, 1: _turn_right(d), 2: _turn_left(d)}

    # highest-Q action that keeps an escape route
    for a in order:
        if _is_safe(env.snake, cand[a], env.food, env.w, env.h):
            return a

    # nothing is provably safe -> maximize reachable space, avoid instant death
    best_a, best = order[0], -1
    for a in order:
        head, _, eats = _simulate(env.snake, cand[a], env.food, env.w, env.h)
        body = env.snake if eats else env.snake[:-1]
        if head in set(body):
            continue                       # instant self-collision, skip if we can
        r = _reach_size(env.snake, cand[a], env.food, env.w, env.h)
        if r > best:
            best, best_a = r, a
    return best_a


def evaluate(games=30, model_path="model.pt", seed=0, verbose=True, max_steps=60000):
    net = QNet().to(DEVICE)
    net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    net.eval()
    scores = []
    for g in range(games):
        env = SnakeEnv(seed=seed + g, shaping=False)
        env.reset()
        steps = 0
        while not env.done and steps < max_steps:
            env.step(choose_action(env, net))
            steps += 1
        scores.append(env.score)
        if verbose:
            print(f"  game {g+1:>3}: score {env.score:>4}  ({steps} steps)", flush=True)
    if verbose:
        print(f"Safe-DQN over {games} games: mean={np.mean(scores):.1f} "
              f"max={max(scores)} min={min(scores)}", flush=True)
    return scores


if __name__ == "__main__":
    evaluate()
