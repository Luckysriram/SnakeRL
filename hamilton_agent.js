// Hamiltonian-cycle solver for the browser - mirrors ml/hamilton.py.
// Overlays a fixed Hamiltonian cycle and takes greedy shortcuts toward the food
// that stay behind the tail in cycle order. Fills the board (perfect play).
(function () {
  const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]];
  const wrap = (v, m) => ((v % m) + m) % m;
  const turnRight = d => [-d[1], d[0]];
  const turnLeft  = d => [d[1], -d[0]];

  // Build the cycle once per board size (H even). Returns {"x,y": index}.
  function buildCycle(W, H) {
    const path = [];
    for (let x = 0; x < W; x++) path.push([x, 0]);               // row 0 spine
    for (let y = 1; y < H; y++) {                                // boustrophedon
      if (y % 2 === 1) for (let x = W - 1; x >= 1; x--) path.push([x, y]);
      else             for (let x = 1; x < W; x++)      path.push([x, y]);
    }
    for (let y = H - 1; y >= 1; y--) path.push([0, y]);          // column 0 return
    path.reverse();  // orient so the game's initial +x heading is forward
    const idx = {};
    for (let i = 0; i < path.length; i++) idx[path[i][0] + "," + path[i][1]] = i;
    return idx;
  }

  let IDX = null, CW = 0, CH = 0;

  function reachAfter(snake, dir, food, W, H) {
    const head = [wrap(snake[0].x + dir[0], W), wrap(snake[0].y + dir[1], H)];
    const eats = food && head[0] === food.x && head[1] === food.y;
    const kept = eats ? snake : snake.slice(0, -1);
    const newSnake = [{ x: head[0], y: head[1] }].concat(kept);
    const blocked = new Set();
    for (let i = 0; i < newSnake.length - 1; i++) blocked.add(newSnake[i].x + "," + newSnake[i].y);
    const seen = new Set([head[0] + "," + head[1]]);
    const stack = [head];
    while (stack.length) {
      const c = stack.pop();
      for (const dd of DIRS) {
        const nx = wrap(c[0] + dd[0], W), ny = wrap(c[1] + dd[1], H);
        const k = nx + "," + ny;
        if (!seen.has(k) && !blocked.has(k)) { seen.add(k); stack.push([nx, ny]); }
      }
    }
    return seen.size;
  }

  function nextDirection(snake, food, direction, W, H) {
    if (!IDX || CW !== W || CH !== H) { IDX = buildCycle(W, H); CW = W; CH = H; }
    const N = W * H;
    const head = snake[0], tail = snake[snake.length - 1];
    const h = IDX[head.x + "," + head.y], t = IDX[tail.x + "," + tail.y];
    const toTail = ((t - h) % N + N) % N;
    const fi = food ? IDX[food.x + "," + food.y] : h;

    const d = [direction.x, direction.y];
    const dirs = { 0: d, 1: turnRight(d), 2: turnLeft(d) };
    const nb = a => [wrap(head.x + dirs[a][0], W), wrap(head.y + dirs[a][1], H)];
    // O(1) body test: the tail cell vacates this step (unless we eat).
    const bodySet = new Set();
    for (const s of snake) bodySet.add(s.x + "," + s.y);
    const tailKey = tail.x + "," + tail.y;
    const hitsBody = n => {
      const k = n[0] + "," + n[1];
      if (!bodySet.has(k)) return false;
      const eats = food && n[0] === food.x && n[1] === food.y;
      return eats ? true : (k !== tailKey);
    };
    const idxOf = n => IDX[n[0] + "," + n[1]];

    // 1) safe shortcut (ahead of head, behind tail) closest to food along cycle
    let bestA = null, bestKey = null;
    for (const a of [0, 1, 2]) {
      const n = nb(a);
      if (hitsBody(n)) continue;
      const gap = ((idxOf(n) - h) % N + N) % N;
      if (gap >= 1 && gap < toTail) {
        const key = ((fi - idxOf(n)) % N + N) % N;
        if (bestKey === null || key < bestKey) { bestA = a; bestKey = key; }
      }
    }
    if (bestA !== null) return { x: dirs[bestA][0], y: dirs[bestA][1], action: bestA };

    // 2) follow the cycle exactly (gap == 1)
    for (const a of [0, 1, 2]) {
      const n = nb(a);
      if (((idxOf(n) - h) % N + N) % N === 1 && !hitsBody(n))
        return { x: dirs[a][0], y: dirs[a][1], action: a };
    }

    // 3) survival backstop: most reachable space
    let ba = 0, best = -1;
    for (const a of [0, 1, 2]) {
      const n = nb(a);
      if (hitsBody(n)) continue;
      const r = reachAfter(snake, dirs[a], food, W, H);
      if (r > best) { best = r; ba = a; }
    }
    return { x: dirs[ba][0], y: dirs[ba][1], action: ba };
  }

  window.SnakeHamilton = { nextDirection, _buildCycle: buildCycle };
})();
