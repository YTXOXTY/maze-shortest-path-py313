"""Fastest Python 3.13 maze shortest-path solver (make.fun entry).

Reads the mazes of one test from the single file in the input directory
(MAKEFUN_INPUT_DIR, default /input; mazes separated by one empty line)
and writes one answer line per maze -- the fewest moves from S to E, or
-1 -- to the matching file in the output directory (MAKEFUN_OUTPUT_DIR,
default /output).

Method, chosen by timing variants against each other on generated mazes
shaped like the hidden tests (open and sparse grids, random walls at
12-37%, perfect and looped mazes, serpentines, pillar lattices, rooms,
wall-line / diagonal / shut-in no-path traps, many small mazes) and on
the public practice test, counting expanded cells as well as time:

* No walls at all: the answer is the Manhattan distance, read off after
  one C-speed wall count that also routes every other maze.
* Wall density at most about two fifths: A* with the Manhattan estimate
  and a bucket queue keyed by f (Dial), LIFO inside a bucket so ties
  dive toward E.  On open, sparse, pillar, room and up-to-25%-random
  mazes this expands only a few times the Manhattan distance in cells
  where a plain BFS expands most of the grid.  It runs under an
  expansion cap proportional to the Manhattan distance; the mazes
  where the estimate misleads (serpentines, dense random, no-path
  traps) expand tens to hundreds of times the Manhattan distance, so
  the cap aborts them cheaply and the fallback below takes over.
* Otherwise (dense mazes, and every A* abort): bidirectional BFS over
  a byte grid padded with a wall border (the newline column is a wall
  too, so no move wraps), expanding the smaller frontier one level at
  a time.  The first meeting of the two searches is exact: before the
  meeting level the two visited radii sum to less than any path, and
  the meeting level raises the sum by one, so it equals the shortest
  path.  Expanding the smaller side also stops at once when one side
  is shut in a small region, however large the other side is.
* Very sparse mazes that survive both caps (a wall line or diagonal
  splitting the grid, a gap in such a line) finish with a bit-set BFS:
  the whole grid as one Python integer, one dilation step per level,
  under a step cap, with a plain single-direction BFS behind that.

Every route is exact; the caps only choose which exact search runs.
"""

import gc
import os

gc.disable()

# Byte translation tables, built once: walls and newlines become 1 and
# every open cell 0 for the byte grid; '0'/'1' digits for the bit set.
TABLE = bytes(1 if i in (35, 10) else 0 for i in range(256))
BTABLE = bytes(48 if i in (35, 10) else 49 for i in range(256))


def solve_astar(g, st, s, e, er, ec, f0, cap):
    """A* bucket search; None if expansions pass cap."""
    dist = [-1] * len(g)
    dist[s] = 0
    buckets = [[] for _ in range(64)]
    buckets[0].append(s)
    cur = 0
    exp = 0
    while True:
        while cur < len(buckets) and not buckets[cur]:
            cur += 1
        if cur >= len(buckets):
            return -1
        v = buckets[cur].pop()
        gv = dist[v]
        r, c = divmod(v, st)
        if gv + abs(r - er) + abs(c - ec) != f0 + cur:
            continue
        if v == e:
            return gv
        exp += 1
        if exp > cap:
            return None
        ng = gv + 1
        nb = v - 1
        if g[nb] != 1 and (dist[nb] < 0 or ng < dist[nb]):
            dist[nb] = ng
            idx = ng + abs(r - er) + abs(c - 1 - ec) - f0
            while idx >= len(buckets):
                buckets.append([])
            buckets[idx].append(nb)
        nb = v + 1
        if g[nb] != 1 and (dist[nb] < 0 or ng < dist[nb]):
            dist[nb] = ng
            idx = ng + abs(r - er) + abs(c + 1 - ec) - f0
            while idx >= len(buckets):
                buckets.append([])
            buckets[idx].append(nb)
        nb = v - st
        if g[nb] != 1 and (dist[nb] < 0 or ng < dist[nb]):
            dist[nb] = ng
            idx = ng + abs(r - 1 - er) + abs(c - ec) - f0
            while idx >= len(buckets):
                buckets.append([])
            buckets[idx].append(nb)
        nb = v + st
        if g[nb] != 1 and (dist[nb] < 0 or ng < dist[nb]):
            dist[nb] = ng
            idx = ng + abs(r + 1 - er) + abs(c - ec) - f0
            while idx >= len(buckets):
                buckets.append([])
            buckets[idx].append(nb)


def solve_bidir(g, st, s, e, cap):
    """Smaller-frontier bidirectional BFS; None if expansions pass cap.

    g holds 0 open, 1 wall/newline/padding, 2 visited from S, 3 from E.
    """
    g[s] = 2
    g[e] = 3
    fa = [s]
    fb = [e]
    da = db = 0
    exp = 0
    while fa and fb:
        if len(fa) <= len(fb):
            exp += len(fa)
            if exp > cap:
                return None
            da += 1
            nxt = []
            ap = nxt.append
            tot = da + db
            for v in fa:
                nb = v - 1
                c = g[nb]
                if not c:
                    g[nb] = 2
                    ap(nb)
                elif c == 3:
                    return tot
                nb = v + 1
                c = g[nb]
                if not c:
                    g[nb] = 2
                    ap(nb)
                elif c == 3:
                    return tot
                nb = v - st
                c = g[nb]
                if not c:
                    g[nb] = 2
                    ap(nb)
                elif c == 3:
                    return tot
                nb = v + st
                c = g[nb]
                if not c:
                    g[nb] = 2
                    ap(nb)
                elif c == 3:
                    return tot
            fa = nxt
        else:
            exp += len(fb)
            if exp > cap:
                return None
            db += 1
            nxt = []
            ap = nxt.append
            tot = da + db
            for v in fb:
                nb = v - 1
                c = g[nb]
                if not c:
                    g[nb] = 3
                    ap(nb)
                elif c == 2:
                    return tot
                nb = v + 1
                c = g[nb]
                if not c:
                    g[nb] = 3
                    ap(nb)
                elif c == 2:
                    return tot
                nb = v - st
                c = g[nb]
                if not c:
                    g[nb] = 3
                    ap(nb)
                elif c == 2:
                    return tot
                nb = v + st
                c = g[nb]
                if not c:
                    g[nb] = 3
                    ap(nb)
                elif c == 2:
                    return tot
            fb = nxt
    return -1


def solve_single(g, st, s, e):
    """Plain level-by-level BFS from S (last-resort exact search)."""
    g[s] = 2
    g[e] = 3
    front = [s]
    d = 0
    while front:
        d += 1
        nxt = []
        ap = nxt.append
        for v in front:
            nb = v - 1
            c = g[nb]
            if not c:
                g[nb] = 2
                ap(nb)
            elif c == 3:
                return d
            nb = v + 1
            c = g[nb]
            if not c:
                g[nb] = 2
                ap(nb)
            elif c == 3:
                return d
            nb = v - st
            c = g[nb]
            if not c:
                g[nb] = 2
                ap(nb)
            elif c == 3:
                return d
            nb = v + st
            c = g[nb]
            if not c:
                g[nb] = 2
                ap(nb)
            elif c == 3:
                return d
        front = nxt
    return -1


def solve_bitset(piece, st, s, e, cap):
    """Bit-set BFS: one dilation of a whole-grid integer per level.

    Bit i of the integer is cell i of the piece (newlines included as
    wall bits, so shifts never wrap a row).  None if levels pass cap.
    """
    n = len(piece)
    unvis = int(piece.translate(BTABLE), 2)
    start = 1 << (n - 1 - s)
    target = 1 << (n - 1 - e)
    unvis ^= start
    f = start
    d = 0
    while f:
        d += 1
        if d > cap:
            return None
        f = ((f << 1) | (f >> 1) | (f << st) | (f >> st)) & unvis
        if f & target:
            return d
        unvis ^= f
    return -1


def solve_maze(piece):
    nl = piece.find(10)
    w = nl if nl >= 0 else len(piece)
    st = w + 1
    s0 = piece.find(83)
    e0 = piece.find(69)
    sr, sc = divmod(s0, st)
    er, ec = divmod(e0, st)
    f0 = abs(sr - er) + abs(sc - ec)
    walls = piece.count(35)
    if not walls:
        return f0
    # Density over bytes (newlines included) is close enough to route.
    dens = walls / len(piece)
    g = bytearray(b"\x01" * st + piece.translate(TABLE) + b"\x01" * st)
    s = s0 + st
    e = e0 + st
    if dens <= 0.42:
        if dens < 0.004:
            ans = solve_astar(g, st, s, e, er + 1, ec, f0, 4 * f0 + 1000)
            if ans is not None:
                return ans
            ans = solve_bidir(g, st, s, e, 25000)
            if ans is not None:
                return ans
            ans = solve_bitset(piece, st, s0, e0, 2 * f0 + 200)
            if ans is not None:
                return ans
            g = bytearray(b"\x01" * st + piece.translate(TABLE) + b"\x01" * st)
            return solve_single(g, st, s, e)
        ans = solve_astar(g, st, s, e, er + 1, ec, f0, 18 * f0 + 1500)
        if ans is not None:
            return ans
    return solve_bidir(g, st, s, e, 1 << 62)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    if not names:
        names = os.listdir(in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = [solve_maze(piece) for piece in data.split(b"\n\n")]
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as fh:
        fh.write(("\n".join(map(str, answers)) + "\n").encode())


if __name__ == "__main__":
    main()
