"""
Hamiltonian-cycle hybrid — the push toward the ceiling.

A Hamiltonian cycle visits every one of the W*H cells exactly once and returns to
start. A snake that follows it can never trap itself and fills the whole board,
but tracing the full loop for every food is slow. So this agent takes SHORTCUTS:

  * Overlay a fixed Hamiltonian cycle; each cell gets an index 0..N-1.
  * A move to neighbour `n` is a safe shortcut if `n` is ahead of the head but
    still BEHIND the tail in cycle order:
    1 <= (idx[n]-idx[head]) mod N < (idx[tail]-idx[head]) mod N. Staying behind
    the tail guarantees the snake never laps itself.
  * Among safe shortcuts, take the one that gets CLOSEST to the food along the
    cycle (homing on it guarantees we eventually land on it). If none, follow the
    cycle exactly (guaranteed progress). Final backstop: a flood-fill survival move.

Pure following (no shortcuts) fills the whole board (896) but is slow; the
shortcuts make it fast while keeping the completion guarantee. Rules mirror
snake_env (toroidal wrap, tail vacates unless eating).

Usage:
    python hamilton.py            # evaluate Hamiltonian hybrid (no hunger leash)
"""

import numpy as np

from snake_env import SnakeEnv, DIRS, _turn_right, _turn_left


def _reach_after(snake, direction, food, W, H):
    """Free cells reachable from the head after moving in `direction`."""
    hx, hy = snake[0]
    head = ((hx + direction[0]) % W, (hy + direction[1]) % H)
    eats = (food is not None and head == food)
    new_snake = [head] + list(snake) if eats else [head] + list(snake[:-1])
    blocked = set(new_snake[:-1])
    seen, stack = {head}, [head]
    while stack:
        cx, cy = stack.pop()
        for dx, dy in DIRS:
            nxt = ((cx + dx) % W, (cy + dy) % H)
            if nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen)


def build_cycle(W, H):
    """Return {(x,y): cycle_index}. Requires even height (30 is even)."""
    assert H % 2 == 0, "this construction needs an even number of rows"
    path = []
    for x in range(W):                       # row 0: left -> right (the spine)
        path.append((x, 0))
    for y in range(1, H):                    # interior rows: boustrophedon over x=1..W-1
        xs = range(W - 1, 0, -1) if y % 2 == 1 else range(1, W)
        for x in xs:
            path.append((x, y))
    for y in range(H - 1, 0, -1):            # column 0: bottom -> up, closes the loop
        path.append((0, y))

    # Orient the cycle so the game's initial heading (+x from (15,15)) is the
    # FORWARD (increasing-index) direction; otherwise the snake runs against the
    # cycle and the follow/shortcut logic inverts.
    path.reverse()

    # verify it is a genuine Hamiltonian cycle before we trust it
    assert len(path) == W * H, f"length {len(path)} != {W*H}"
    assert len(set(path)) == W * H, "cells repeat"
    for i in range(len(path)):
        a, b = path[i], path[(i + 1) % len(path)]
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1, f"not adjacent: {a}->{b}"
    return {c: i for i, c in enumerate(path)}


def choose_action(env, idx):
    W, H, N = env.w, env.h, env.w * env.h
    snake = env.snake
    head, tail, food = snake[0], snake[-1], env.food
    h, t = idx[head], idx[tail]
    to_tail = (t - h) % N                    # cycle runway before we'd reach the tail
    fi = idx[food] if food is not None else h

    d = env.direction
    dirs = {0: d, 1: _turn_right(d), 2: _turn_left(d)}
    nb = lambda a: ((head[0] + dirs[a][0]) % W, (head[1] + dirs[a][1]) % H)

    def hits_body(n):
        eats = (food is not None and n == food)
        return n in set(snake if eats else snake[:-1])

    # 1) safe shortcut (ahead of head, strictly behind tail) that gets CLOSEST to
    #    the food along the cycle. Homing on the food guarantees we land on it.
    best_a, best_key = None, None
    for a in (0, 1, 2):
        n = nb(a)
        if hits_body(n):
            continue
        gap = (idx[n] - h) % N
        if 1 <= gap < to_tail:
            key = (fi - idx[n]) % N           # remaining cycle-distance to food
            if best_key is None or key < best_key:
                best_a, best_key = a, key
    if best_a is not None:
        return best_a

    # 2) follow the cycle exactly (the +1 successor), if it's free
    for a in (0, 1, 2):
        n = nb(a)
        if (idx[n] - h) % N == 1 and not hits_body(n):
            return a

    # 3) survival backstop: free neighbour with the most reachable space
    best_a, best = 0, -1
    for a in (0, 1, 2):
        n = nb(a)
        if hits_body(n):
            continue
        r = _reach_after(snake, dirs[a], food, W, H)
        if r > best:
            best, best_a = r, a
    return best_a


def evaluate(games=5, seed=0, verbose=True, max_steps=1_000_000):
    scores, step_counts = [], []
    for g in range(games):
        # no hunger leash (match the browser): games can run long
        env = SnakeEnv(seed=seed + g, shaping=False, hunger_leash=False)
        env.reset()
        idx = build_cycle(env.w, env.h)
        steps = 0
        while not env.done and steps < max_steps:
            env.step(choose_action(env, idx))
            steps += 1
        scores.append(env.score)
        step_counts.append(steps)
        if verbose:
            print(f"  game {g+1:>3}: score {env.score:>4}  ({steps} steps)", flush=True)
    if verbose:
        print(f"Hamiltonian over {games} games: mean={np.mean(scores):.1f} "
              f"max={max(scores)} min={min(scores)} | "
              f"avg steps {int(np.mean(step_counts))}", flush=True)
    return scores


if __name__ == "__main__":
    evaluate()
