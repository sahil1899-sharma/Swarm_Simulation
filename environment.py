"""
environment.py
==============
Dynamic obstacle manager for the UAV swarm simulation.

Supports two modes, selected by cfg.DYNAMIC_MODE:

  "static" — NEW required behaviour.
    Obstacles spawn at cells on/near the global leader path, persist for
    OBSTACLE_LIFETIME_STEPS animation frames, then vanish.  New ones appear
    every OBSTACLE_SPAWN_INTERVAL frames up to N_DYNAMIC active at once.

  "mobile" — legacy behaviour (kept behind the flag).
    Obstacles sweep back and forth using the original VerticalHazard /
    HorizontalHazard gates.

Public interface (identical shape in both modes):
    mgr = ObstacleManager(grid, path)
    mgr.step(frame_counter)     # call once per animation frame
    pts = mgr.get_haz_pts()     # list[(row, col)] currently occupied
"""

import random
import numpy as np
import configuration as cfg


# ══════════════════════════════════════════════════════════════
# LEGACY MOBILE HAZARD CLASSES  (DYNAMIC_MODE = "mobile")
# ══════════════════════════════════════════════════════════════

class VerticalHazard:
    def __init__(self, col, rmin, rmax, r0, direction, spacing=1, n_dots=6):
        self.col, self.rmin, self.rmax = col, rmin, rmax
        self.top, self.dir, self.sp, self.n = r0, direction, spacing, n_dots

    def points(self):
        return [(self.top + i * self.sp, self.col)
                for i in range(self.n)
                if 0 <= self.top + i * self.sp < cfg.ROWS]

    def step(self):
        self.top += self.dir
        bot = self.top + (self.n - 1) * self.sp
        if self.top <= self.rmin:
            self.top = self.rmin
            self.dir = 1
        if bot >= self.rmax:
            self.top = self.rmax - (self.n - 1) * self.sp
            self.dir = -1


class HorizontalHazard:
    def __init__(self, row, cmin, cmax, c0, direction, spacing=1, n_dots=6):
        self.row, self.cmin, self.cmax = row, cmin, cmax
        self.left, self.dir, self.sp, self.n = c0, direction, spacing, n_dots

    def points(self):
        return [(self.row, self.left + i * self.sp)
                for i in range(self.n)
                if 0 <= self.left + i * self.sp < cfg.COLS]

    def step(self):
        self.left += self.dir
        right = self.left + (self.n - 1) * self.sp
        if self.left <= self.cmin:
            self.left = self.cmin
            self.dir = 1
        if right >= self.cmax:
            self.left = self.cmax - (self.n - 1) * self.sp
            self.dir = -1


_MOBILE_SKIP = 10  # mobile hazards advance every N frames (preserves original cadence)


def _generate_slicing_gates(path):
    """Reproduce the original gate layout exactly."""
    n = cfg.N_DYNAMIC
    si = int(len(path) * 0.15)
    ei = int(len(path) * 0.90)
    indices = np.linspace(si, ei, n, dtype=int)
    hzs = []
    for idx in indices:
        r, c = path[idx]
        ip  = max(0, idx - 3)
        in_ = min(len(path) - 1, idx + 3)
        dr  = path[in_][0] - path[ip][0]
        dc  = path[in_][1] - path[ip][1]
        sweep, n_dots = 11, 6
        if abs(dc) >= abs(dr):
            rm = max(0, r - sweep)
            hzs.append(VerticalHazard(
                col=c, rmin=rm, rmax=min(cfg.ROWS - 1, r + sweep),
                r0=rm, direction=1, n_dots=n_dots))
        else:
            cm_ = max(0, c - sweep)
            hzs.append(HorizontalHazard(
                row=r, cmin=cm_, cmax=min(cfg.COLS - 1, c + sweep),
                c0=cm_, direction=1, n_dots=n_dots))
    return hzs


# ══════════════════════════════════════════════════════════════
# STATIC SPAWN HELPER
# ══════════════════════════════════════════════════════════════

def _bfs_cells(center_r, center_c, size, grid):
    """
    Return up to `size` free integer-coordinate cells expanding from
    (center_r, center_c) via 4-connected BFS.
    Skips walls, START, and GOAL.
    """
    cells = []
    visited = {(center_r, center_c)}
    queue = [(center_r, center_c)]
    while queue and len(cells) < size:
        r, c = queue.pop(0)
        if (0 <= r < cfg.ROWS and 0 <= c < cfg.COLS
                and int(grid[r, c]) == 0
                and (r, c) != cfg.START
                and (r, c) != cfg.GOAL):
            cells.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (r + dr, c + dc)
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
    return cells


# ══════════════════════════════════════════════════════════════
# OBSTACLE MANAGER
# ══════════════════════════════════════════════════════════════

class ObstacleManager:
    """
    Manages dynamic hazard obstacles for the simulation.

    Parameters
    ----------
    grid : np.ndarray, shape (ROWS, COLS), dtype uint8
        Static occupancy grid — 1 = wall, 0 = free.  Never modified.
    path : list of (row, col)
        Global leader path; used to place obstacles along the route.
    """

    def __init__(self, grid: np.ndarray, path: list) -> None:
        self._grid = grid
        self._path = path
        self._mode = cfg.DYNAMIC_MODE

        # "static" mode: list of {"cells": [(r,c),...], "ttl": int}
        self._active: list = []
        # "mobile" mode: list of hazard objects
        self._mobile: list = []

        self._spawn_pool: list = []
        self._pool_idx: int = 0

        if self._mode == "mobile":
            self._mobile = _generate_slicing_gates(path)
        else:
            self._spawn_pool = self._build_spawn_pool()
            self._pre_populate()

    # ── public interface ──────────────────────────────────────────────────────

    def step(self, fc: int) -> None:
        """Advance obstacle state by one animation frame (fc = frame_counter)."""
        if self._mode == "mobile":
            if fc % _MOBILE_SKIP == 0:
                for hz in self._mobile:
                    hz.step()
        else:
            self._tick(fc)

    def get_haz_pts(self) -> list:
        """Flat list of (row, col) integer tuples currently occupied."""
        if self._mode == "mobile":
            pts = []
            for hz in self._mobile:
                pts.extend(hz.points())
            return pts
        pts = []
        for obs in self._active:
            pts.extend(obs["cells"])
        return pts

    # ── static-mode internals ─────────────────────────────────────────────────

    def _build_spawn_pool(self) -> list:
        path = self._path
        si = int(len(path) * 0.15)
        ei = int(len(path) * 0.90)
        n  = max(cfg.N_DYNAMIC * 4, 24)
        indices = np.linspace(si, ei, n, dtype=int).tolist()
        random.shuffle(indices)
        return indices

    def _next_center(self):
        if not self._spawn_pool:
            r, c = self._path[len(self._path) // 2]
            return int(r), int(c)
        idx = self._spawn_pool[self._pool_idx % len(self._spawn_pool)]
        self._pool_idx += 1
        r, c = self._path[idx]
        return int(r), int(c)

    def _occupied_set(self) -> set:
        s = set()
        for obs in self._active:
            s.update(obs["cells"])
        return s

    def _try_spawn(self) -> bool:
        """Try to add one new obstacle. Returns True on success."""
        occupied = self._occupied_set()
        attempts = max(len(self._spawn_pool), 1)
        for _ in range(attempts):
            r, c = self._next_center()
            cells = _bfs_cells(r, c, cfg.OBSTACLE_SIZE, self._grid)
            cells = [(cr, cc) for cr, cc in cells if (cr, cc) not in occupied]
            if cells:
                self._active.append({
                    "cells": cells,
                    "ttl":   cfg.OBSTACLE_LIFETIME_STEPS,
                })
                return True
        return False

    def _pre_populate(self) -> None:
        """Spawn initial obstacles with staggered lifetimes so they don't all
        expire at the same moment."""
        n    = min(cfg.N_DYNAMIC, 3)
        step = cfg.OBSTACLE_LIFETIME_STEPS // max(n, 1)
        for k in range(n):
            if self._try_spawn():
                self._active[-1]["ttl"] = cfg.OBSTACLE_LIFETIME_STEPS - k * step

    def _tick(self, fc: int) -> None:
        # Age all active obstacles, then remove expired ones
        for obs in self._active:
            obs["ttl"] -= 1
        self._active = [o for o in self._active if o["ttl"] > 0]
        # Spawn if the interval has elapsed and a slot is free
        if fc % cfg.OBSTACLE_SPAWN_INTERVAL == 0 and len(self._active) < cfg.N_DYNAMIC:
            self._try_spawn()


# ══════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    grid = cfg.build_grid()

    # Build a test path that traverses the free grid
    path = []
    for c in range(1, cfg.COLS - 1):
        if grid[1, c] == 0:
            path.append((1, c))
    for r in range(2, cfg.ROWS - 1):
        if grid[r, cfg.COLS - 2] == 0:
            path.append((r, cfg.COLS - 2))
    if not path:
        path = [cfg.START, cfg.GOAL]

    mgr = ObstacleManager(grid, path)
    print(f"Mode             : {cfg.DYNAMIC_MODE}")
    print(f"Spawn interval   : {cfg.OBSTACLE_SPAWN_INTERVAL} frames")
    print(f"Obstacle lifetime: {cfg.OBSTACLE_LIFETIME_STEPS} frames")
    print(f"Max active       : {cfg.N_DYNAMIC}")
    if cfg.DYNAMIC_MODE == "static":
        print(f"Pre-populated    : {len(mgr._active)} obstacles, "
              f"{sum(len(o['cells']) for o in mgr._active)} cells")
        ttls = [o['ttl'] for o in mgr._active]
        print(f"Initial TTLs     : {ttls}")
    print()

    prev = -1
    run = cfg.OBSTACLE_LIFETIME_STEPS * 4
    for fc in range(1, run + 1):
        mgr.step(fc)
        pts = mgr.get_haz_pts()
        n = len(pts)
        if n != prev:
            if cfg.DYNAMIC_MODE == "static":
                obs_n = len(mgr._active)
            else:
                obs_n = len(mgr._mobile)
            print(f"  frame {fc:4d}: {n:3d} cells  ({obs_n} obstacles active)")
            prev = n

    print("\nSelf-test complete.")
