"""
configuration.py
================
Single source of truth for every tunable parameter in the UAV swarm
simulation. Change a value here, rerun main.py, and the whole system
picks it up. Nothing else in the codebase should hardcode these numbers.

Organised to match the eleven configurable requirements from the
project brief. Each section is labelled with the corresponding item.
"""

import numpy as np


# ══════════════════════════════════════════════════════════════
# SIMULATION TIMEBASE
# ------------------------------------------------------------------
# Several requirements are specified in SECONDS (obstacle lifetime,
# spawn rate) but the simulation advances in discrete integer STEPS.
# SIM_HZ is the bridge: how many simulation steps equal one second.
# All second-based values below are converted to steps by the helper
# functions at the bottom of this file. Change this once and every
# time-based quantity rescales correctly.
# ══════════════════════════════════════════════════════════════
SIM_HZ = 10                      # steps per simulated second


# ══════════════════════════════════════════════════════════════
# ITEM 11 — SOURCE AND GOAL
# ══════════════════════════════════════════════════════════════
START = (1, 1)                   # (row, col)
GOAL  = (38, 58)                 # (row, col)


# ══════════════════════════════════════════════════════════════
# ITEM 1 — ENVIRONMENT / STATIC OBSTACLES
# ------------------------------------------------------------------
# Grid dimensions and the static obstacle layout. Static obstacles
# are defined as rectangles (r0, r1, c0, c1) meaning grid[r0:r1, c0:c1]=1.
# To change the environment, edit STATIC_OBSTACLES and rerun.
# build_grid() (bottom of file) turns this into the occupancy array.
# ══════════════════════════════════════════════════════════════
ROWS, COLS = 40, 60

STATIC_OBSTACLES = [
    (2, 6, 2, 5),    (3, 8, 7, 10),   (1, 4, 12, 15),  (5, 9, 14, 17),
    (6, 10, 3, 6),   (9, 13, 8, 12),  (2, 5, 18, 21),  (7, 11, 18, 22),
    (10, 14, 2, 5),  (11, 15, 13, 17),(14, 18, 5, 9),  (16, 20, 12, 15),
    (18, 23, 3, 7),  (20, 24, 9, 13), (22, 27, 1, 4),  (24, 28, 6, 10),
    (26, 30, 13, 17),(28, 32, 3, 7),  (2, 6, 22, 26),  (5, 10, 25, 29),
    (8, 12, 22, 25), (12, 16, 24, 28),(15, 19, 27, 31),(18, 23, 22, 26),
    (21, 25, 28, 33),(25, 29, 24, 28),(28, 33, 21, 25),(32, 36, 25, 29),
    (35, 39, 22, 26),(2, 6, 32, 36),  (4, 9, 38, 42),  (7, 11, 33, 37),
    (10, 14, 36, 40),(12, 17, 42, 46),(15, 19, 33, 37),(18, 23, 38, 43),
    (21, 26, 43, 47),(24, 28, 34, 38),(27, 31, 40, 45),(30, 34, 35, 39),
    (2, 5, 47, 51),  (5, 9, 52, 56),  (8, 13, 48, 52), (12, 16, 54, 58),
    (15, 20, 47, 51),(19, 23, 53, 57),(22, 27, 48, 52),(26, 30, 54, 58),
    (29, 33, 47, 51),(32, 36, 52, 56),(30, 34, 6, 10), (33, 37, 11, 15),
    (35, 39, 3, 7),  (36, 40, 8, 12), (33, 37, 16, 20),(36, 39, 21, 25),
    (34, 38, 28, 33),(37, 40, 33, 37),(35, 39, 38, 42),(33, 37, 43, 47),
    (36, 40, 48, 52),(34, 38, 53, 57),(0, 2, 30, 35),  (0, 3, 42, 47),
    (38, 40, 14, 19),(38, 40, 40, 45),
]


# ══════════════════════════════════════════════════════════════
# ITEM 10 — NUMBER OF UAVs
# ══════════════════════════════════════════════════════════════
N_UAVS = 20                      # total followers behind the main leader


# ══════════════════════════════════════════════════════════════
# ITEM 4 & 6 — UAV SPEED AND STEP SIZE
# ------------------------------------------------------------------
# UAV_SPEED is the conceptual speed (cells per step), kept at 1 to
# satisfy the brief. STEP_SIZE is how many cells a UAV may advance in
# a single move attempt (1, 2, or 3). They are distinct knobs: speed
# is the baseline, step size lets a UAV "jump" multiple cells per tick.
# ══════════════════════════════════════════════════════════════
UAV_SPEED = 1                    # cells per step (baseline)
STEP_SIZE = 1                    # cells advanced per move attempt: 1, 2, or 3


# ══════════════════════════════════════════════════════════════
# ITEM 7 & 8 — SENSING AND DETECTION RANGES
# ------------------------------------------------------------------
# SENSING_RANGE (S): radius in cells used for clustering — UAVs within
#   S of each other belong to the same cluster.
# DETECT_RANGE: how far ahead a UAV looks for obstacles. Per the brief,
#   detection applies ONLY to cells on the cluster leader's path and the
#   immediate front next cell, not a full 360 sweep.
# ══════════════════════════════════════════════════════════════
SENSING_RANGE = 5                # S, in cells (used by clusterformation.py)
DETECT_RANGE  = 2                # obstacle look-ahead distance, in cells


# ══════════════════════════════════════════════════════════════
# ITEM 9 — MOVEMENT DIRECTIONS
# ------------------------------------------------------------------
# Set MOVE_MODE to 4 or 8. MOVE_DIRS is derived automatically so the
# pathfinders import the coordinate offsets directly without branching.
# ══════════════════════════════════════════════════════════════
MOVE_MODE = 4                    # 4 (L/R/U/D) or 8 (adds diagonals)

_DIRS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DIRS_8 = _DIRS_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
MOVE_DIRS = _DIRS_8 if MOVE_MODE == 8 else _DIRS_4


# ══════════════════════════════════════════════════════════════
# ITEM 2, 3, 5 — DYNAMIC OBSTACLES
# ------------------------------------------------------------------
# DYNAMIC_MODE selects behaviour:
#   "static" : obstacles appear at a location, persist, then disappear
#              (the new required behaviour).
#   "mobile" : obstacles sweep back and forth (the legacy behaviour,
#              kept available behind the flag).
#
# N_DYNAMIC               : how many dynamic obstacles exist at once.
# OBSTACLE_RATE_PER_SEC   : r, obstacles appearing per second.
# OBSTACLE_LIFETIME_SEC   : how long each obstacle stays before vanishing.
# OBSTACLE_SIZE           : footprint of a single dynamic obstacle (cells).
# Step-converted versions are computed at the bottom of the file.
# ══════════════════════════════════════════════════════════════
DYNAMIC_MODE          = "static"   # "static" or "mobile"
N_DYNAMIC             = 6           # number of dynamic obstacles at once
OBSTACLE_RATE_PER_SEC = 0.5         # r: obstacles appearing per second
OBSTACLE_LIFETIME_SEC = 4.0         # how long an obstacle persists (seconds)
OBSTACLE_SIZE         = 6           # cells per dynamic obstacle


# ══════════════════════════════════════════════════════════════
# PATHFINDING ALGORITHM SELECTION
# ------------------------------------------------------------------
# Picks which planner main.py loads AND drives the on-screen title
# (requirement: the simulation must show which algorithm is running).
# Valid values: "A*", "D*Lite", "Local A*", "Local D*Lite".
# ══════════════════════════════════════════════════════════════
ALGORITHM = "A*"

# Per-algorithm tunables shared by the planners.
TURN_PENALTY = 0.3               # discourages zig-zag paths in A* variants
LOCAL_MARGIN = 8                 # window half-size for the Local planners


# ══════════════════════════════════════════════════════════════
# SWARM / FORMATION BEHAVIOUR
# ------------------------------------------------------------------
# SPACING is the desired equidistant gap between UAVs within a cluster
# (supports the "all UAVs in a cluster should be equidistant" fix).
# The promotion/demotion knobs control sub-leader election.
# ══════════════════════════════════════════════════════════════
SPACING            = 2           # target equidistant gap inside a cluster
FOLLOWER_GAP       = 2           # min queue depth before a follower advances

STALL_TO_PROMOTE   = 8           # frames blocked (ahead drone free) -> promote
PROMOTE_COOLDOWN   = 10          # frames before another promotion may fire
PHYSICAL_DEMOTE    = 2.5         # distance at which a sub-leader demotes

BRAKE_DIST         = 1.1         # hazard proximity that triggers braking


# ══════════════════════════════════════════════════════════════
# RENDERING
# ══════════════════════════════════════════════════════════════
ANIM_INTERVAL_MS = 60            # delay between rendered frames
MATPLOTLIB_BACKEND = "TkAgg"


# ══════════════════════════════════════════════════════════════
# DERIVED VALUES & HELPERS
# ------------------------------------------------------------------
# Everything below is computed from the knobs above. Do not edit by
# hand — change the source values and these update automatically.
# ══════════════════════════════════════════════════════════════
def seconds_to_steps(seconds: float) -> int:
    """Convert a duration in seconds to an integer number of sim steps."""
    return max(1, int(round(seconds * SIM_HZ)))


def rate_to_spawn_interval(rate_per_sec: float) -> int:
    """Convert a spawn rate (obstacles/sec) to a spawn interval in steps.

    Example: rate 0.5 /sec at SIM_HZ 10 -> spawn one obstacle every 20 steps.
    """
    if rate_per_sec <= 0:
        return 10 ** 9           # effectively never
    return max(1, int(round(SIM_HZ / rate_per_sec)))


def build_grid() -> np.ndarray:
    """Build the occupancy grid from STATIC_OBSTACLES.

    Returns a (ROWS, COLS) uint8 array: 1 = blocked, 0 = free.
    START and GOAL are forced free.
    """
    g = np.zeros((ROWS, COLS), dtype=np.uint8)
    for (r0, r1, c0, c1) in STATIC_OBSTACLES:
        g[r0:r1, c0:c1] = 1
    g[START] = 0
    g[GOAL] = 0
    return g


# Step-converted dynamic-obstacle timings (used by the obstacle manager).
OBSTACLE_LIFETIME_STEPS = seconds_to_steps(OBSTACLE_LIFETIME_SEC)
OBSTACLE_SPAWN_INTERVAL = rate_to_spawn_interval(OBSTACLE_RATE_PER_SEC)


def summary() -> str:
    """Human-readable dump of the active configuration (handy for logs)."""
    return (
        f"Algorithm        : {ALGORITHM}\n"
        f"Grid             : {ROWS} x {COLS}\n"
        f"Start -> Goal    : {START} -> {GOAL}\n"
        f"UAVs             : {N_UAVS}\n"
        f"Move mode        : {MOVE_MODE}-directional\n"
        f"Step size        : {STEP_SIZE} cell(s)/attempt\n"
        f"Sensing range S  : {SENSING_RANGE} cells\n"
        f"Detect range     : {DETECT_RANGE} cells\n"
        f"Dynamic mode     : {DYNAMIC_MODE}\n"
        f"Dynamic count    : {N_DYNAMIC}\n"
        f"Spawn rate       : {OBSTACLE_RATE_PER_SEC}/s "
        f"(every {OBSTACLE_SPAWN_INTERVAL} steps)\n"
        f"Obstacle life    : {OBSTACLE_LIFETIME_SEC}s "
        f"({OBSTACLE_LIFETIME_STEPS} steps)\n"
        f"Sim rate         : {SIM_HZ} steps/sec\n"
    )


if __name__ == "__main__":
    # Quick self-test: print config and verify the grid builds.
    print(summary())
    grid = build_grid()
    print(f"Grid built OK. Free cells: {int((grid == 0).sum())} "
          f"/ {ROWS * COLS}")