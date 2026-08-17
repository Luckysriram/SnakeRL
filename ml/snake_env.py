"""
SnakeEnv — a headless, faithful Python port of the browser game in ../index.html.

Rules mirrored exactly from index.html:
  * 30x30 grid (canvas 600 / gridSize 20).
  * TOROIDAL walls: moving off an edge wraps to the opposite edge (see `wrap`).
    => You can NEVER die by hitting a wall. Self-collision is the only death.
  * Snake starts length 4 at (15,15),(14,15),(13,15),(12,15), heading right.
  * The no-reverse rule is enforced structurally: the agent chooses a RELATIVE
    action (straight / turn-right / turn-left), so reversing is impossible.
  * Food spawns on a random cell that is not occupied by the snake.

State (engineered, 11 features) — designed for a small MLP DQN:
  [0:3]  danger straight, danger right, danger left   (self-collision one step ahead)
  [3:7]  current heading one-hot: right, down, left, up
  [7:11] food direction (toroidal-shortest): left, right, up, down
"""

import numpy as np

# --- constants copied from index.html ---
GRID_W = 30          # canvas.width / gridSize = 600 / 20
GRID_H = 30          # canvas.height / gridSize
START_LEN = 4

# Absolute directions in screen coords (y grows downward), ordered for one-hot.
# right, down, left, up
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def _turn_right(d):
    # clockwise on screen: right->down->left->up. (dx,dy) -> (-dy, dx)
    return (-d[1], d[0])


def _turn_left(d):
    # counter-clockwise: (dx,dy) -> (dy, -dx)
    return (d[1], -d[0])


class SnakeEnv:
    def __init__(self, width=GRID_W, height=GRID_H, seed=None,
                 shaping=True, max_steps_without_food=None, obs_mode="vector",
                 hunger_leash=True):
        self.w = width
        self.h = height
        self.shaping = shaping
        self.obs_mode = obs_mode   # "vector" (DQN) or "grid" (PPO+CNN)
        # length-scaled anti-circling timeout; disable for browser-equivalent
        # eval or agents (e.g. Hamiltonian) that legitimately take long paths.
        self.hunger_leash = hunger_leash
        # anti-loop: cap wandering (scaled by board size). Reset every time we eat.
        self.max_no_food = max_steps_without_food or (self.w * self.h)
        self.rng = np.random.default_rng(seed)
        self.action_space_n = 3   # 0=straight, 1=right, 2=left
        self.observation_size = 15               # vector mode
        self.grid_channels = 4                    # grid mode: body, head, food, neck
        self.reset()

    # ---- helpers ----
    def _wrap(self, x, y):
        # mirrors index.html: (value + max) % max
        return (x % self.w, y % self.h)

    def _spawn_food(self):
        occupied = set(self.snake)
        free = [(x, y) for x in range(self.w) for y in range(self.h)
                if (x, y) not in occupied]
        if not free:
            self.food = None          # board is full — a win
            return
        self.food = free[self.rng.integers(len(free))]

    def reset(self):
        cx, cy = self.w // 2, self.h // 2      # (15,15) on a 30x30 board
        # head first; matches index.html snake[] order
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy), (cx - 3, cy)]
        self.direction = (1, 0)                # heading right
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self._spawn_food()
        return self._get_state()

    # ---- state ----
    def _danger(self, d):
        """True if stepping in absolute direction d hits the snake body."""
        nx, ny = self._wrap(self.snake[0][0] + d[0], self.snake[0][1] + d[1])
        # tail will vacate this step (unless we eat), so exclude it
        body = set(self.snake[:-1])
        return (nx, ny) in body

    def _get_state(self):
        if self.obs_mode == "grid":
            return self._get_grid_state()
        if self.obs_mode == "hybrid":
            return (self._get_grid_state(), self._get_vector_state())
        return self._get_vector_state()

    def _get_vector_state(self):
        d = self.direction
        r, l = _turn_right(d), _turn_left(d)

        danger = [self._danger(d), self._danger(r), self._danger(l)]
        heading = [d == dd for dd in DIRS]      # right, down, left, up

        hx, hy = self.snake[0]
        fx, fy = self.food if self.food else (hx, hy)
        ddx, ddy = fx - hx, fy - hy
        # toroidal-shortest signed delta
        if ddx > self.w / 2:  ddx -= self.w
        if ddx < -self.w / 2: ddx += self.w
        if ddy > self.h / 2:  ddy -= self.h
        if ddy < -self.h / 2: ddy += self.h
        food_dir = [ddx < 0, ddx > 0, ddy < 0, ddy > 0]  # left,right,up,down

        # DIRECTIONAL flood-fill: for each candidate move (straight/right/left),
        # how much open space would remain reachable after taking it. This is the
        # actionable "don't trap yourself" signal — the agent can compare moves
        # directly instead of inferring from a single global number.
        blocked = set(self.snake[:-1])          # tail will vacate this step
        area = self.w * self.h
        reach = []
        for cand in (d, r, l):
            nh = self._wrap(hx + cand[0], hy + cand[1])
            # stepping into the body = immediate death => zero space
            reach.append(0.0 if nh in blocked
                         else self._reachable_free(nh, blocked) / area)
        len_norm = len(self.snake) / area

        return np.array(danger + heading + food_dir + reach + [len_norm],
                        dtype=np.float32)

    def _get_grid_state(self):
        """(4, H, W) image: [body, head, food, neck]. Neck lets a CNN decode
        heading, which matters because actions are relative to it."""
        g = np.zeros((4, self.h, self.w), dtype=np.float32)
        for x, y in self.snake:
            g[0, y, x] = 1.0                      # body (incl. head)
        hx, hy = self.snake[0]
        g[1, hy, hx] = 1.0                        # head
        if self.food is not None:
            fx, fy = self.food
            g[2, fy, fx] = 1.0                    # food
        nx, ny = self.snake[1]                    # neck (second segment)
        g[3, ny, nx] = 1.0
        return g

    def _reachable_free(self, head, blocked):
        """Count free cells reachable from `head`, treating `blocked` as walls."""
        seen = {head}
        stack = [head]
        while stack:
            cx, cy = stack.pop()
            for dx, dy in DIRS:
                nxt = self._wrap(cx + dx, cy + dy)
                if nxt not in seen and nxt not in blocked:
                    seen.add(nxt)
                    stack.append(nxt)
        return len(seen)

    # ---- step ----
    def step(self, action):
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")

        if action == 1:
            self.direction = _turn_right(self.direction)
        elif action == 2:
            self.direction = _turn_left(self.direction)
        # action 0 => keep heading

        hx, hy = self.snake[0]
        head = self._wrap(hx + self.direction[0], hy + self.direction[1])

        old_dist = self._food_dist()

        # self-collision (index.html: snake.some(seg == head)). Tail moves unless
        # we eat, so colliding with the current tail cell is allowed.
        ate = (self.food is not None and head == self.food)
        body = self.snake if ate else self.snake[:-1]
        if head in set(body):
            self.done = True
            return self._get_state(), -10.0, True, {"score": self.score}

        self.snake.insert(0, head)
        reward = 0.0
        if ate:
            self.score += 1
            self.steps_since_food = 0
            reward += 10.0
            self._spawn_food()
            if self.food is None:                 # filled the board
                self.done = True
                return self._get_state(), reward + 100.0, True, {"score": self.score}
        else:
            self.snake.pop()
            self.steps_since_food += 1
            reward -= 0.01                         # small time penalty
            if self.shaping:
                # reward getting closer to food, penalize drifting away
                reward += 0.1 if self._food_dist() < old_dist else -0.15
                # entrapment penalty: if the space reachable from the new head
                # is smaller than the snake, it is boxing itself in.
                reach = self._reachable_free(head, set(self.snake[:-1]))
                if reach < len(self.snake):
                    reward -= 2.0 * (len(self.snake) - reach) / len(self.snake)

        self.steps += 1
        # length-scaled hunger leash: short early (kills pointless circling on the
        # toroidal board), grows as the snake needs more room, capped at board size.
        if self.hunger_leash:
            leash = min(self.max_no_food, 120 + 40 * len(self.snake))
            if self.steps_since_food >= leash:
                self.done = True                   # starved / looping
                reward -= 5.0

        return self._get_state(), reward, self.done, {"score": self.score}

    def _food_dist(self):
        if self.food is None:
            return 0
        hx, hy = self.snake[0]
        fx, fy = self.food
        dx = min(abs(fx - hx), self.w - abs(fx - hx))   # toroidal manhattan
        dy = min(abs(fy - hy), self.h - abs(fy - hy))
        return dx + dy

    def render_ascii(self):
        grid = [["." for _ in range(self.w)] for _ in range(self.h)]
        if self.food:
            fx, fy = self.food
            grid[fy][fx] = "@"
        for i, (x, y) in enumerate(self.snake):
            grid[y][x] = "H" if i == 0 else "o"
        return "\n".join("".join(row) for row in grid)


if __name__ == "__main__":
    # quick smoke test: random agent
    env = SnakeEnv(seed=0)
    s = env.reset()
    assert s.shape == (env.observation_size,)
    total, steps = 0.0, 0
    while not env.done and steps < 500:
        s, r, done, info = env.step(env.rng.integers(3))
        total += r
        steps += 1
    print(f"random rollout: score={info['score']} reward={total:.2f} steps={steps}")
