"""
BFS baseline agent — a NON-learning ceiling to benchmark the DQN against.

Strategy (greedy but safe):
  1. BFS (respecting toroidal wrap and treating the body as walls) from head to
     food. If a path exists, take its first step.
  2. Before committing, check the move is "safe": after moving, the tail must
     still be reachable from the new head (a flood-fill survival heuristic that
     avoids sealing the snake into a pocket).
  3. If no safe path to food exists, make any safe move (follow the tail); if
     none, move anywhere legal and hope.

This is deliberately simple. It reaches high scores and gives the learned agent
a target to beat. It is NOT machine learning.
"""

from collections import deque
from snake_env import SnakeEnv, DIRS, _turn_right, _turn_left


def _neighbors(cell, w, h):
    x, y = cell
    for dx, dy in DIRS:
        yield ((x + dx) % w, (y + dy) % h)


def _bfs(start, goal, blocked, w, h):
    """Shortest path start->goal avoiding `blocked` cells. Returns list or None."""
    if start == goal:
        return [start]
    q = deque([start])
    prev = {start: None}
    while q:
        cur = q.popleft()
        for nxt in _neighbors(cur, w, h):
            if nxt in prev or nxt in blocked:
                continue
            prev[nxt] = cur
            if nxt == goal:
                path = [nxt]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append(nxt)
    return None


def _reachable(start, targets, blocked, w, h):
    """Can we reach any cell in `targets` from start, avoiding blocked?"""
    q = deque([start])
    seen = {start}
    while q:
        cur = q.popleft()
        if cur in targets:
            return True
        for nxt in _neighbors(cur, w, h):
            if nxt not in seen and nxt not in blocked:
                seen.add(nxt)
                q.append(nxt)
    return False


def _abs_to_action(cur_dir, target_dir):
    """Map desired absolute direction to a relative action 0/1/2, or None."""
    if target_dir == cur_dir:
        return 0
    if target_dir == _turn_right(cur_dir):
        return 1
    if target_dir == _turn_left(cur_dir):
        return 2
    return None  # 180-degree reverse — illegal


def choose_action(env: SnakeEnv):
    w, h = env.w, env.h
    head = env.snake[0]
    body = set(env.snake)

    def move_is_safe(next_head):
        # after moving, body shifts: tail leaves (unless eating)
        eats = (next_head == env.food)
        new_body = [next_head] + env.snake[:-1] if not eats else [next_head] + env.snake
        blocked = set(new_body)
        tail = new_body[-1]
        blocked.discard(tail)  # tail cell is escapable
        return _reachable(next_head, {tail}, blocked, w, h)

    # 1) try a safe path to food
    if env.food is not None:
        path = _bfs(head, env.food, body - {env.snake[-1]}, w, h)
        if path and len(path) > 1:
            step_cell = path[1]
            tdir = ((step_cell[0] - head[0]) % w, (step_cell[1] - head[1]) % h)
            tdir = (tdir[0] if tdir[0] <= 1 else tdir[0] - w,
                    tdir[1] if tdir[1] <= 1 else tdir[1] - h)
            act = _abs_to_action(env.direction, tdir)
            if act is not None and move_is_safe(step_cell):
                return act

    # 2) no safe food path — pick any safe legal move
    for act, ndir in ((0, env.direction),
                      (1, _turn_right(env.direction)),
                      (2, _turn_left(env.direction))):
        nh = ((head[0] + ndir[0]) % w, (head[1] + ndir[1]) % h)
        if nh not in (body - {env.snake[-1]}) and move_is_safe(nh):
            return act

    # 3) desperation: any non-immediately-fatal move
    for act, ndir in ((0, env.direction),
                      (1, _turn_right(env.direction)),
                      (2, _turn_left(env.direction))):
        nh = ((head[0] + ndir[0]) % w, (head[1] + ndir[1]) % h)
        if nh not in (body - {env.snake[-1]}):
            return act
    return 0


def evaluate(games=50, seed=0, verbose=True):
    scores = []
    for g in range(games):
        env = SnakeEnv(seed=seed + g, shaping=False)
        env.reset()
        while not env.done:
            env.step(choose_action(env))
        scores.append(env.score)
    if verbose:
        import statistics
        print(f"BFS baseline over {games} games: "
              f"mean={statistics.mean(scores):.1f} "
              f"max={max(scores)} min={min(scores)}")
    return scores


if __name__ == "__main__":
    evaluate()
