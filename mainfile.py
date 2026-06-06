"""
UAV Swarm Navigation Simulation 
"""

import sys
import numpy as np
import configuration as cfg
import matplotlib
matplotlib.use(cfg.MATPLOTLIB_BACKEND)
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.widgets import Button
import heapq
import environment as env
import collision

# ══════════════════════════════════════════════════════════════
# 1. OCCUPANCY GRID  (40 rows × 60 cols)
# ══════════════════════════════════════════════════════════════
ROWS, COLS = cfg.ROWS, cfg.COLS
START = cfg.START
GOAL  = cfg.GOAL
grid = cfg.build_grid()

# ══════════════════════════════════════════════════════════════
# 2. A* PATHFINDING  (turn penalty +0.3 for smooth routes)
# ══════════════════════════════════════════════════════════════
def heuristic(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


def astar(g, start, goal):
    """Full-grid A* — used for bridge repairs and demotion merges."""
    if start == goal:
        return [start]
    heap    = [(heuristic(start, goal), 0, start, (0, 0))]
    g_score = {start: 0}
    parent  = {start: None}
    while heap:
        _, cost, cur, (ldr, ldc) = heapq.heappop(heap)
        if cost > g_score.get(cur, float('inf')):
            continue
        if cur == goal:
            path, node = [], cur
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        r, c = cur
        for dr, dc in cfg.MOVE_DIRS:
            new_r, new_c = r+dr, c+dc
            nxt = (new_r, new_c)
            if 0 <= new_r < ROWS and 0 <= new_c < COLS and g[new_r, new_c] == 0:
                tp       = 0.0 if (ldr == 0 and ldc == 0) else (0.3 if (dr != ldr or dc != ldc) else 0.0)
                new_cost = cost + 1 + tp
                if new_cost < g_score.get(nxt, float('inf')):
                    g_score[nxt] = new_cost
                    parent[nxt]  = cur
                    heapq.heappush(heap,
                        (new_cost + heuristic(nxt, goal), new_cost, nxt, (dr, dc)))
    return []


print("Computing global A* path …", end=" ", flush=True)
PATH = list(astar(grid, START, GOAL))   # mutable list for Pillar-5 splicing
if not PATH:
    sys.exit("ERROR: No global path found.")
print(f"{len(PATH)} steps.")


# ══════════════════════════════════════════════════════════════
# 3. LOCAL GEOFENCED A*  (Pillar 3 – Tiered A*)
#    inflation=1 → comfortable;  inflation=0 → tight squeeze fallback
# ══════════════════════════════════════════════════════════════
def local_astar_geofenced(g, start, goal, hazard_pts, margin=8, inflation=1,
                          blocked_first_steps=None):
    """
    Pillar 3: inflation controls hazard bubble size.
    inflation=0  → only exact hazard cells blocked (tight squeeze).
    inflation=1  → 4-neighbour cross blocked (comfortable lane).
    blocked_first_steps — optional set of cells that may NOT be the immediate
        next step from `start`.  Used to enforce forward-only progress for the
        main leader: the A* finds a path that starts with a new cell rather than
        falling back to a previously visited one, so the leader keeps moving
        instead of waiting and starving the follower chain.
    """
    blocked = set()
    for hr, hc in hazard_pts:
        for dr in range(-inflation, inflation + 1):
            for dc in range(-inflation, inflation + 1):
                if abs(dr) + abs(dc) <= inflation:
                    blocked.add((hr+dr, hc+dc))
    blocked.discard(start)
    blocked.discard(goal)

    r_lo = min(start[0], goal[0]) - margin
    r_hi = max(start[0], goal[0]) + margin
    c_lo = min(start[1], goal[1]) - margin
    c_hi = max(start[1], goal[1]) + margin

    heap    = [(heuristic(start, goal), 0, start, (0, 0))]
    g_score = {start: 0}
    parent  = {start: None}
    while heap:
        _, cost, cur, (ldr, ldc) = heapq.heappop(heap)
        if cost > g_score.get(cur, float('inf')):
            continue
        if cur == goal:
            path, node = [], cur
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        r, c = cur
        for dr, dc in cfg.MOVE_DIRS:
            new_r, new_c = r+dr, c+dc
            nxt = (new_r, new_c)
            if not (r_lo <= new_r <= r_hi and c_lo <= new_c <= c_hi):
                continue
            # Enforce forward-only first step when requested: prune any
            # neighbour of start that is in the visited-cell set.
            if blocked_first_steps is not None and cur == start and nxt in blocked_first_steps:
                continue
            if 0 <= new_r < ROWS and 0 <= new_c < COLS and g[new_r, new_c] == 0 and nxt not in blocked:
                tp       = 0.0 if (ldr == 0 and ldc == 0) else (0.3 if (dr != ldr or dc != ldc) else 0.0)
                new_cost = cost + 1 + tp
                if new_cost < g_score.get(nxt, float('inf')):
                    g_score[nxt] = new_cost
                    parent[nxt]  = cur
                    heapq.heappush(heap,
                        (new_cost + heuristic(nxt, goal), new_cost, nxt, (dr, dc)))
    return []


def get_follower_global_idx(pos, current_main_idx):
    # Scan the full path up to just past main_idx so followers arbitrarily far
    # behind (up to N_FOLLOWERS * FOLLOWER_GAP steps) are always found correctly.
    # PATH may have grown or shrunk due to splices, so we never hard-code a
    # backwards window — searching from 0 is the only safe choice.
    hi  = min(len(PATH), current_main_idx + 5)
    seg = PATH[:hi]
    if not seg:
        return 0
    dists = [abs(p[0]-pos[0]) + abs(p[1]-pos[1]) for p in seg]
    return int(np.argmin(dists))


def get_clean_detour_tiered(start_pos, haz_pts, current_global_idx, margin=8,
                            blocked_first_steps=None):
    """
    Pillar 3 – Tiered detour search:
      Pass 1: comfortable (inflation=1)
      Pass 2: tight squeeze (inflation=0)
    Scans forward on PATH to find a hazard-free re-entry node.
    blocked_first_steps is forwarded to local_astar_geofenced unchanged.
    """
    end  = min(len(PATH), current_global_idx + 40)
    for inflation in (1, 0):
        for step in range(current_global_idx + 4, end, 3):
            node = PATH[step]
            if any(np.hypot(node[0]-h[0], node[1]-h[1]) <= 1.5 for h in haz_pts):
                continue
            detour = local_astar_geofenced(grid, start_pos, node, haz_pts,
                                           margin=margin, inflation=inflation,
                                           blocked_first_steps=blocked_first_steps)
            if detour:
                return detour, node, step
    return None, None, None


# ══════════════════════════════════════════════════════════════
# 4. DYNAMIC HAZARDS
# ══════════════════════════════════════════════════════════════
obstacle_mgr = env.ObstacleManager(grid, PATH)

# ══════════════════════════════════════════════════════════════
# 5. SWARM PARAMETERS
# ══════════════════════════════════════════════════════════════
N_FOLLOWERS      = cfg.N_UAVS
FOLLOWER_GAP     = cfg.FOLLOWER_GAP
LEAD_SKIP        = 4

# Pillar 3 – tight braking thresholds (next_pos ONLY check)
BRAKE_LEAD       = cfg.BRAKE_DIST
BRAKE_FOLLOW     = cfg.BRAKE_DIST

# Pillar 6 – dual-proximity demotion radius
PHYSICAL_DEMOTE  = cfg.PHYSICAL_DEMOTE

# Pillar 2 – promotion gates
ORPHAN_STALL     = cfg.STALL_TO_PROMOTE
QUEUE_STALL_LEN  = 15   # breadcrumb queue overflow → self-promote

# ══════════════════════════════════════════════════════════════
# 6. STATE VARIABLES
# ══════════════════════════════════════════════════════════════
# Pillar 5: main_idx is a direct index into the mutable PATH list.
# No separate detour-state-machine; spliced nodes live in PATH itself.
main_idx          = 0
leader_pos        = PATH[main_idx]
main_brake_count  = 0
main_leapfrog_lock = False
# Monotonic-progress guard: set of cells the leader has committed to.
# The leader may only move to a cell NOT in this set (forward-only invariant).
_leader_cells     = {PATH[0]}

frame_counter           = 0
max_subleaders_recorded = 0

f_pos            = [PATH[0] for _ in range(N_FOLLOWERS)]
f_queues         = [[] for _ in range(N_FOLLOWERS)]
is_subleader     = [False] * N_FOLLOWERS
sub_paths        = [[] for _ in range(N_FOLLOWERS)]
sub_idx          = [0 for _ in range(N_FOLLOWERS)]
active_detours   = {}          # i → (detour_pts_list, goal_node)
sub_brake_counts   = [0] * N_FOLLOWERS
f_brake_counts     = [0] * N_FOLLOWERS   # Pillar 2 traffic-jam stall tracker
sub_leapfrog_locks = [False] * N_FOLLOWERS
# How many times each sub-leader has re-computed an escape path without
# successfully moving forward.  Forced demotion fires when this exceeds
# SUB_ESCAPE_LIMIT, preventing indefinite oscillation.
sub_escape_counts  = [0] * N_FOLLOWERS
SUB_ESCAPE_LIMIT   = 3


# ══════════════════════════════════════════════════════════════
# 7. HELPERS
# ══════════════════════════════════════════════════════════════

# Pillar 3: only check next_pos — cur_pos check causes permanent freezing
def is_blocked_by_hazard(next_pos, brake_dist, hazard_pts):
    nr, nc = next_pos
    for hr, hc in hazard_pts:
        if np.hypot(hr - nr, hc - nc) <= brake_dist:
            return True
    return False


# Pillar 4: Kinematic Loop Pruning
def drop_breadcrumb(q, coord):
    """
    Add coord to queue q.
    If coord already appears at index idx, delete q[idx+1:] (prune the loop)
    and do NOT append — the follower drives straight to the existing waypoint.
    """
    try:
        idx = q.index(coord)
        del q[idx + 1:]          # prune everything after the repeated node
        # do NOT append — coord is already the new tail
    except ValueError:
        q.append(coord)


# Pillar 1: Kinematic Memory Clamp — called before every queue pop
def safe_pop_queue(i, q, haz_pts):
    """
    Pop and return next waypoint from queue q for drone i.
    If the gap to q[0] is > 2.0 (memory severed), bridge it with local A*
    prepended to the queue before popping.
    Returns the new position, or None if still blocked/bridging.
    """
    if not q:
        return None
    nxt = q[0]
    dist = np.hypot(nxt[0]-f_pos[i][0], nxt[1]-f_pos[i][1])
    if dist > 2.0:
        # Memory severed: compute bridge, prepend, then pop normally next tick
        bridge = astar(grid, f_pos[i], nxt)
        if bridge and len(bridge) > 1:
            q[:0] = bridge[1:]        # prepend bridge steps (excl. current pos)
        else:
            q.clear()                 # target unreachable — abandon queue
            q.append(f_pos[i])        # wait in place
        return None                   # don't pop this tick; re-evaluate next tick
    return q.pop(0)


# ══════════════════════════════════════════════════════════════
# 8. FIGURE, AXES & UI
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(15, 9))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_title(f"UAV Swarm — {cfg.ALGORITHM}",
             fontsize=14, fontweight="bold")

plt.subplots_adjust(bottom=0.10)

ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
ax.tick_params(which="both", bottom=False, left=False,
               labelbottom=False, labelleft=False)
ax.grid(which="minor", color="#cccccc", linewidth=0.35, zorder=0)
ax.set_xlim(-0.5, COLS-0.5);  ax.set_ylim(ROWS-0.5, -0.5);  ax.set_aspect("equal")

bg = np.ones((ROWS, COLS, 3), dtype=float)
bg[grid == 1] = [0.1, 0.1, 0.1]
ax.imshow(bg, origin="upper", extent=[-0.5, COLS-0.5, ROWS-0.5, -0.5],
          interpolation="nearest", zorder=1)

ax.plot(GOAL[1], GOAL[0], marker="*", color="darkorange", markersize=18,
        markeredgecolor="sienna", markeredgewidth=1.2, linestyle="None", zorder=6)
ax.plot([p[1] for p in PATH], [p[0] for p in PATH],
        "--", color="gray", alpha=0.25, linewidth=2, zorder=2)

trail_ln,  = ax.plot([], [], "-",  color="gold",    linewidth=2.5, alpha=0.9, zorder=3)
lead_mk,   = ax.plot([], [], marker="*", color="gold", markersize=22,
                      markeredgecolor="darkorange", markeredgewidth=1.5,
                      linestyle="None", zorder=7)

detour_lines    = [ax.plot([], [], "--", color="lime", linewidth=2, zorder=4)[0]
                   for _ in range(N_FOLLOWERS)]
subleader_colors = cm.rainbow(np.linspace(0, 1, N_FOLLOWERS))
foll_mks = [ax.plot([], [], marker="o", markerfacecolor="cyan", markersize=10,
                     markeredgecolor="royalblue", markeredgewidth=1.5,
                     linestyle="None", zorder=5)[0]
            for _ in range(N_FOLLOWERS)]

haz_sc = ax.scatter([], [], s=80, c="red", marker="s", zorder=4, linewidths=0)

status_txt = ax.text(0.01, 0.97, "", transform=ax.transAxes,
                      fontsize=10, color="red", verticalalignment="top",
                      bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
subleader_txt = ax.text(0.01, 0.90, "Sub-Leaders: 0",
                         transform=ax.transAxes, fontsize=12, fontweight="bold",
                         color="goldenrod", verticalalignment="top",
                         bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9, ec="goldenrod"))

# Pillar 3 — legend lower left (keeps maze clear)
ax.legend(handles=[
    Line2D([0],[0], marker="*", color="w", markerfacecolor="gold",
           markeredgecolor="darkorange", markersize=14, label="Main Leader"),
    Line2D([0],[0], marker="*", color="w", markerfacecolor="gray",
           markeredgecolor="black", markersize=14, label="Sub-Leader"),
    Line2D([0],[0], marker="o", color="w", markerfacecolor="cyan",
           markeredgecolor="royalblue", markersize=10, label=f"Followers ({N_FOLLOWERS})"),
    Line2D([0],[0], linestyle="--", color="lime", linewidth=2, label="Sub-Leader Detour"),
], loc="lower left", fontsize=9, framealpha=0.9)

is_paused = False
def toggle_pause(event):
    global is_paused
    is_paused = not is_paused
    btn_pause.label.set_text("▶ PLAY" if is_paused else "⏸ PAUSE")

ax_btn    = plt.axes([0.85, 0.02, 0.10, 0.05])
btn_pause = Button(ax_btn, "⏸ PAUSE", color="lightcyan", hovercolor="azure")
btn_pause.on_clicked(toggle_pause)

# ══════════════════════════════════════════════════════════════
# 9. ANIMATION CALLBACK
# ══════════════════════════════════════════════════════════════
_RETURN_ARTISTS = lambda: (
    [trail_ln, lead_mk, status_txt, subleader_txt] + foll_mks + [haz_sc] + detour_lines
)

def update(_frame):
    global main_idx, leader_pos, main_brake_count, main_leapfrog_lock
    global max_subleaders_recorded, is_paused, frame_counter

    if is_paused:
        return _RETURN_ARTISTS()

    frame_counter += 1
    fc = frame_counter

    # Phase-1/2 collision-avoidance state (reset every frame)
    _intents      = {}    # agent_id -> intended cell; "L"=leader, int=follower idx
    _sub_moved    = set() # sub-leader indices that tentatively advanced sub_idx
    _foll_popped  = {}    # follower idx -> cell popped from queue (restore if rejected)
    _coll_blocked = set() # agents whose move was rejected by resolver (suppresses lerp)

    # ── Advance hazards ──────────────────────────────────────
    obstacle_mgr.step(fc)
    haz_pts = obstacle_mgr.get_haz_pts()

    braking_followers = 0
    leader_braking    = False

    # ── Helper: chain of pure followers behind a given index ─
    def get_chain(l_idx):
        chain = []
        start = 0 if l_idx == -1 else l_idx + 1
        for j in range(start, N_FOLLOWERS):
            if is_subleader[j]:
                break
            chain.append(j)
        return chain

    # ══════════════════════════════════════════════════════════
    # A. MAIN LEADER  — Pillar 5: Zero-Latency PATH Splicing
    #    Detour nodes are inserted directly into PATH[] so there
    #    is no separate detour-state-machine to maintain.
    # ══════════════════════════════════════════════════════════
    if fc % LEAD_SKIP == 0:
        if main_idx < len(PATH) - 1:
            nxt = PATH[main_idx + 1]

            if is_blocked_by_hazard(nxt, BRAKE_LEAD, haz_pts):
                leader_braking = True
                main_brake_count += 1

                # Zero-latency splice — try tiered detour.
                # Pass _leader_cells so the A* prunes backward first steps
                # at search time, returning a naturally forward-starting path.
                detour, _, r_idx = get_clean_detour_tiered(
                    leader_pos, haz_pts, main_idx, margin=8,
                    blocked_first_steps=_leader_cells)

                if detour and r_idx is not None and detour[1] not in _leader_cells:
                    # Splice: replace PATH[main_idx+1 : r_idx+1] with detour
                    # detour[0] == current leader_pos, so skip it
                    splice_nodes = detour[1:]
                    PATH[main_idx+1 : r_idx+1] = splice_nodes
                    # Advance one step into the spliced path (tentative — Phase 2 commits)
                    main_idx  += 1
                    _intents["L"] = PATH[main_idx]
                    main_brake_count  = 0
                    main_leapfrog_lock = False
                    leader_braking    = False
                # else: no forward-first detour available — wait (braking stays True)
            else:
                main_brake_count  = 0
                main_leapfrog_lock = False
                main_idx  += 1
                _intents["L"] = PATH[main_idx]              # committed in Phase 2

    # ══════════════════════════════════════════════════════════
    # B. OPPORTUNISTIC ELECTION  — Pillar 2 organic gate
    #    Only fires when main is genuinely stuck (brake > 2)
    #    and leapfrog lock is not active.
    # ══════════════════════════════════════════════════════════
    # Emergency safety: if the main leader has been stalled for a very long time
    # the elected sub-leader likely got stuck too without demoting.  Force-reset
    # the lock so a new election can occur.
    if main_brake_count > 40:
        main_leapfrog_lock = False

    if fc % LEAD_SKIP == 0 and main_brake_count > 2 and not main_leapfrog_lock:
        chain = get_chain(-1)
        for f_idx in chain[::-3]:
            fg_idx = get_follower_global_idx(f_pos[f_idx], main_idx)
            detour, _, r_idx = get_clean_detour_tiered(
                f_pos[f_idx], haz_pts, fg_idx, margin=8)
            if detour and r_idx is not None:
                is_subleader[f_idx]    = True
                sub_paths[f_idx]       = detour + PATH[r_idx+1:]
                sub_idx[f_idx]         = 0
                sub_brake_counts[f_idx] = 0
                sub_escape_counts[f_idx] = 0
                f_queues[f_idx].clear()
                active_detours[f_idx]  = (detour, PATH[r_idx])
                # Force-clear all downstream queues (Pillar 2 / no cascade)
                for j in range(f_idx+1, N_FOLLOWERS):
                    f_queues[j].clear()
                main_brake_count  = 0
                main_leapfrog_lock = True
                break

    # ══════════════════════════════════════════════════════════
    # C. FOLLOWER SWARM LOOP
    # ══════════════════════════════════════════════════════════
    for i in range(N_FOLLOWERS):
        front_pos      = leader_pos if i == 0 else f_pos[i-1]
        dist_to_prev   = np.hypot(front_pos[0]-f_pos[i][0], front_pos[1]-f_pos[i][1])
        dist_to_leader = np.hypot(leader_pos[0]-f_pos[i][0], leader_pos[1]-f_pos[i][1])

        # ── C1. SUB-LEADER branch ──────────────────────────────
        if is_subleader[i]:

            # Pillar 6: Dual-Proximity Demotion
            if dist_to_prev <= PHYSICAL_DEMOTE or dist_to_leader <= PHYSICAL_DEMOTE:
                # Demote cleanly
                is_subleader[i]      = False
                sub_brake_counts[i]  = 0
                sub_leapfrog_locks[i] = False
                sub_escape_counts[i] = 0
                f_brake_counts[i]    = 0
                sub_paths[i]         = []
                main_leapfrog_lock   = False   # allow re-election after this sub-leader demotes
                if i in active_detours:
                    del active_detours[i]

                # Compute a bridge back to the predecessor (Pillar 1 style)
                bridge = astar(grid, f_pos[i], front_pos)
                if bridge and len(bridge) > 1:
                    f_queues[i] = list(bridge[1:])
                else:
                    f_queues[i] = [f_pos[i]]   # wait in place — no teleport

                # Continue as follower this tick (fall through to C2 skipped
                # because is_subleader[i] is now False — handled next tick)
                continue

            # Pillar 5: Trapped sub-leader escapes its own trap.
            # sub_escape_counts tracks re-route attempts without forward progress.
            # When the budget runs out the sub-leader demotes instead of looping.
            if sub_brake_counts[i] > 6 and fc % LEAD_SKIP == 0:
                sub_escape_counts[i] += 1
                if sub_escape_counts[i] > SUB_ESCAPE_LIMIT:
                    # Escape budget exhausted — demote to unblock the chain
                    is_subleader[i]       = False
                    sub_brake_counts[i]   = 0
                    sub_leapfrog_locks[i] = False
                    sub_escape_counts[i]  = 0
                    f_brake_counts[i]     = 0
                    sub_paths[i]          = []
                    main_leapfrog_lock    = False
                    if i in active_detours:
                        del active_detours[i]
                    bridge = astar(grid, f_pos[i], front_pos)
                    if bridge and len(bridge) > 1:
                        f_queues[i] = list(bridge[1:])
                    else:
                        f_queues[i] = [f_pos[i]]
                    continue
                fg_idx = get_follower_global_idx(f_pos[i], main_idx)
                esc, _, r_idx = get_clean_detour_tiered(f_pos[i], haz_pts, fg_idx, margin=8)
                if esc and r_idx is not None:
                    sub_paths[i]          = esc + PATH[r_idx+1:]
                    sub_idx[i]            = 0
                    active_detours[i]     = (esc, PATH[r_idx])
                    sub_brake_counts[i]   = 0
                    sub_leapfrog_locks[i] = False
                    # Do NOT clear downstream queues on escape recompute —
                    # followers already have valid breadcrumbs from the sub-leader's
                    # prior moves; clearing them causes mass starvation and cascade
                    # elections every time the sub-leader tries a new path.

            # Move along sub_path
            if fc % LEAD_SKIP == 0:
                if sub_idx[i] < len(sub_paths[i]) - 1:
                    nxt = sub_paths[i][sub_idx[i]+1]
                    if is_blocked_by_hazard(nxt, BRAKE_LEAD, haz_pts):
                        braking_followers += 1
                        sub_brake_counts[i] += 1
                        # Beacon immediately when hazard-braking (position unchanged)
                        if i < N_FOLLOWERS - 1:
                            drop_breadcrumb(f_queues[i+1], f_pos[i])
                    else:
                        sub_brake_counts[i]  = 0
                        sub_leapfrog_locks[i] = False
                        sub_escape_counts[i]  = 0   # forward progress — reset escape budget
                        sub_idx[i] += 1      # tentative — reverted in Phase 2 if blocked
                        _intents[i] = nxt
                        _sub_moved.add(i)
                        # beacon deferred to Phase 2 (uses committed position)
                else:
                    # sub_path exhausted — demote back to follower so drones behind
                    # are not starved of breadcrumbs indefinitely.
                    is_subleader[i]       = False
                    sub_brake_counts[i]   = 0
                    sub_leapfrog_locks[i] = False
                    sub_escape_counts[i]  = 0
                    f_brake_counts[i]     = 0
                    sub_paths[i]          = []
                    main_leapfrog_lock    = False
                    if i in active_detours:
                        del active_detours[i]
                    bridge = astar(grid, f_pos[i], front_pos)
                    if bridge and len(bridge) > 1:
                        f_queues[i] = list(bridge[1:])
                    else:
                        f_queues[i] = [f_pos[i]]

            # Sub-leader cascade election — threshold raised above the escape
            # threshold (> 6) so the sub-leader always attempts its own escape
            # before spawning a cascade.  This prevents the burst of clustered
            # sub-leaders seen when the cascade fired at the old > 2 threshold.
            if sub_brake_counts[i] > 8 and not sub_leapfrog_locks[i] and fc % LEAD_SKIP == 0:
                chain = get_chain(i)
                for f_idx in chain[::-3]:
                    fg_idx = get_follower_global_idx(f_pos[f_idx], main_idx)
                    det, _, r_idx = get_clean_detour_tiered(
                        f_pos[f_idx], haz_pts, fg_idx, margin=8)
                    if det and r_idx is not None:
                        is_subleader[f_idx]    = True
                        sub_paths[f_idx]       = det + PATH[r_idx+1:]
                        sub_idx[f_idx]         = 0
                        sub_brake_counts[f_idx] = 0
                        sub_escape_counts[f_idx] = 0
                        f_queues[f_idx].clear()
                        active_detours[f_idx]  = (det, PATH[r_idx])
                        for j in range(f_idx+1, N_FOLLOWERS):
                            f_queues[j].clear()
                        sub_brake_counts[i]   = 0
                        sub_leapfrog_locks[i] = True
                        break

        # ── C2. NORMAL FOLLOWER branch ─────────────────────────
        else:
            # Pillar 2: stall-based promotion gates
            #   Gate A — queue overflow (stalled)
            if len(f_queues[i]) > QUEUE_STALL_LEN:
                is_subleader[i] = True
                f_queues[i].clear()
                fg_idx  = get_follower_global_idx(f_pos[i], main_idx)
                re_node = PATH[fg_idx]
                # Build an A* bridge so the first sub_path step is adjacent,
                # preventing the teleportation that occurs when PATH[fg_idx] is
                # not next to f_pos[i].
                bridge_a = astar(grid, f_pos[i], re_node)
                if bridge_a and len(bridge_a) > 1:
                    sub_paths[i] = bridge_a + PATH[fg_idx + 1:]
                else:
                    sub_paths[i] = [f_pos[i]] + PATH[fg_idx:]
                sub_idx[i]           = 0
                sub_brake_counts[i]  = 0
                sub_escape_counts[i] = 0
                for j in range(i+1, N_FOLLOWERS):
                    f_queues[j].clear()
                continue

            # Compute whether the drone ahead is also blocked (traffic jam check)
            if i > 0 and not is_subleader[i-1]:
                ahead_q   = f_queues[i-1]
                ahead_nxt = ahead_q[0] if ahead_q else None
                ahead_blocked = (ahead_nxt is not None and
                                 is_blocked_by_hazard(ahead_nxt, BRAKE_FOLLOW, haz_pts))
            elif i == 0:
                ahead_blocked = leader_braking
            else:
                ahead_blocked = False   # sub-leader ahead — don't chain-stall

            # Pillar 2: only increment stall if ahead drone is FREE
            dist_to_goal = np.hypot(front_pos[0]-GOAL[0], front_pos[1]-GOAL[1])
            current_gap  = 0 if dist_to_goal <= 4.0 else FOLLOWER_GAP

            if len(f_queues[i]) > current_gap:
                nxt = f_queues[i][0]
                if is_blocked_by_hazard(nxt, BRAKE_FOLLOW, haz_pts):
                    braking_followers += 1
                    if not ahead_blocked:
                        f_brake_counts[i] += 1   # real stall, not traffic
                    # Gate B — orphaned stall
                    if f_brake_counts[i] > ORPHAN_STALL:
                        fg_idx = get_follower_global_idx(f_pos[i], main_idx)
                        det, _, r_idx = get_clean_detour_tiered(
                            f_pos[i], haz_pts, fg_idx, margin=8)
                        if det and r_idx is not None:
                            is_subleader[i]      = True
                            sub_paths[i]         = det + PATH[r_idx+1:]
                            sub_idx[i]           = 0
                            sub_brake_counts[i]  = 0
                            sub_escape_counts[i] = 0
                            f_queues[i].clear()
                            active_detours[i]    = (det, PATH[r_idx])
                            for j in range(i+1, N_FOLLOWERS):
                                f_queues[j].clear()
                            f_brake_counts[i]    = 0
                        else:
                            # No detour found — fall back to a direct A* bridge
                            # to the predecessor so the drone is never permanently
                            # stuck when the hazard blocks every detour candidate.
                            bridge = astar(grid, f_pos[i], front_pos)
                            if bridge and len(bridge) > 1:
                                f_queues[i] = list(bridge[1:])
                            f_brake_counts[i] = 0
                elif fc % LEAD_SKIP == 0:
                    # Pillar 1: safe_pop_queue checks for memory severing
                    new_pos = safe_pop_queue(i, f_queues[i], haz_pts)
                    if new_pos is not None:
                        _intents[i]     = new_pos   # tentative — committed in Phase 2
                        _foll_popped[i] = new_pos   # saved so we can restore if rejected
            else:
                # Queue is thin / empty — follower is holding gap intentionally.
                if len(f_queues[i]) == 0 and not ahead_blocked:
                    # Completely drained: predecessor is not beaconing (sub-leader
                    # blocked, or at goal and stationary).  Count stall frames and
                    # auto-bridge to predecessor after ORPHAN_STALL frames so the
                    # follower does not wait forever.
                    f_brake_counts[i] += 1
                    if f_brake_counts[i] > ORPHAN_STALL and fc % LEAD_SKIP == 0:
                        bridge = astar(grid, f_pos[i], front_pos)
                        if bridge and len(bridge) > 1:
                            f_queues[i] = list(bridge[1:])
                        f_brake_counts[i] = 0
                elif not is_blocked_by_hazard(front_pos, BRAKE_FOLLOW, haz_pts):
                    f_brake_counts[i] = 0   # queue thin but ahead clear — reset

    # ══════════════════════════════════════════════════════════
    # D-PRE. PHASE 2 — resolve UAV-UAV conflicts, commit moves
    # ══════════════════════════════════════════════════════════
    if _intents:
        _cur = {"L": leader_pos, **{i: f_pos[i] for i in range(N_FOLLOWERS)}}
        _sl  = {i for i in range(N_FOLLOWERS) if is_subleader[i]}
        _res = collision.resolve_moves(_intents, _cur, _sl)

        # Leader
        if "L" in _res:
            if _res["L"] == _intents["L"]:
                leader_pos = _res["L"]
                _leader_cells.add(leader_pos)   # record committed cell for forward-only guard
                drop_breadcrumb(f_queues[0], leader_pos)
            else:
                main_idx -= 1            # undo tentative advance
                _coll_blocked.add("L")

        # Followers / sub-leaders
        for _i in range(N_FOLLOWERS):
            if _i not in _intents:
                continue
            if _res[_i] == _intents[_i]:
                f_pos[_i] = _res[_i]
                if _i in _foll_popped:
                    f_brake_counts[_i] = 0
                if _i < N_FOLLOWERS - 1:
                    drop_breadcrumb(f_queues[_i + 1], f_pos[_i])
            else:
                if _i in _sub_moved:
                    sub_idx[_i] -= 1              # undo tentative advance
                if _i in _foll_popped:
                    f_queues[_i].insert(0, _foll_popped[_i])   # restore popped item
                if is_subleader[_i] and _i < N_FOLLOWERS - 1:
                    drop_breadcrumb(f_queues[_i + 1], f_pos[_i])  # beacon old pos
                _coll_blocked.add(_i)

    # ══════════════════════════════════════════════════════════
    # D. RENDERING  (Lerp interpolation — untouched)
    # ══════════════════════════════════════════════════════════
    msgs = []
    if leader_braking:    msgs.append("⛔ Leader computing detour")
    if braking_followers: msgs.append(f"⛔ {braking_followers} drone(s) braking")
    if is_paused:         msgs.append("⏸ PAUSED")
    status_txt.set_text("\n".join(msgs))

    active_subs = sum(is_subleader)
    if active_subs > max_subleaders_recorded:
        max_subleaders_recorded = active_subs
    subleader_txt.set_text(f"Sub-Leaders: {active_subs}  (peak {max_subleaders_recorded})")

    trail_ln.set_data([p[1] for p in PATH[:main_idx+1]],
                      [p[0] for p in PATH[:main_idx+1]])

    # Sub-grid interpolation: t ∈ [0,1) within one LEAD_SKIP window
    t = (fc % LEAD_SKIP) / LEAD_SKIP

    # Main leader lerp
    if not leader_braking and "L" not in _coll_blocked and main_idx < len(PATH) - 1:
        p2 = PATH[main_idx+1]
        if np.hypot(p2[0]-leader_pos[0], p2[1]-leader_pos[1]) <= 2.0:
            vr = leader_pos[0] + (p2[0]-leader_pos[0]) * t
            vc = leader_pos[1] + (p2[1]-leader_pos[1]) * t
        else:
            vr, vc = leader_pos
    else:
        vr, vc = leader_pos
    lead_mk.set_data([vc], [vr])

    # Detour lines for sub-leaders
    for i in range(N_FOLLOWERS):
        if i in active_detours:
            dpts = active_detours[i][0]
            detour_lines[i].set_data([p[1] for p in dpts], [p[0] for p in dpts])
        else:
            detour_lines[i].set_data([], [])

    # Follower lerp
    for i, mk in enumerate(foll_mks):
        p1     = f_pos[i]
        vr, vc = float(p1[0]), float(p1[1])

        if is_subleader[i]:
            if sub_idx[i] < len(sub_paths[i]) - 1 and i not in _coll_blocked:
                p2 = sub_paths[i][sub_idx[i]+1]
                if (not is_blocked_by_hazard(p2, BRAKE_LEAD, haz_pts) and
                        np.hypot(p2[0]-p1[0], p2[1]-p1[1]) <= 2.0):
                    vr = p1[0] + (p2[0]-p1[0]) * t
                    vc = p1[1] + (p2[1]-p1[1]) * t
        else:
            front = leader_pos if i == 0 else f_pos[i-1]
            dg    = np.hypot(front[0]-GOAL[0], front[1]-GOAL[1])
            gap   = 0 if dg <= 4.0 else FOLLOWER_GAP
            if len(f_queues[i]) > gap and i not in _coll_blocked:
                p2 = f_queues[i][0]
                if (not is_blocked_by_hazard(p2, BRAKE_FOLLOW, haz_pts) and
                        np.hypot(p2[0]-p1[0], p2[1]-p1[1]) <= 2.0):
                    vr = p1[0] + (p2[0]-p1[0]) * t
                    vc = p1[1] + (p2[1]-p1[1]) * t

        mk.set_data([vc], [vr])
        if is_subleader[i]:
            mk.set_marker('*');  mk.set_markerfacecolor(subleader_colors[i])
            mk.set_markeredgecolor('black');  mk.set_markersize(18)
        else:
            mk.set_marker('o');  mk.set_markerfacecolor('cyan')
            mk.set_markeredgecolor('royalblue');  mk.set_markersize(10)

    if haz_pts:
        haz_sc.set_offsets(np.c_[[p[1] for p in haz_pts], [p[0] for p in haz_pts]])
    else:
        haz_sc.set_offsets(np.empty((0, 2)))

    drones_at_goal = sum(1 for pos in f_pos if pos == GOAL)
    if main_idx >= len(PATH)-1 and drones_at_goal == N_FOLLOWERS:
        status_txt.set_text("GOAL REACHED ✓")
        status_txt.set_color("green")
        ani.event_source.stop()

    return _RETURN_ARTISTS()


ani = animation.FuncAnimation(
    fig, update, frames=20000, interval=cfg.ANIM_INTERVAL_MS, blit=True, repeat=False)

print("Simulation window opened. Close it to exit.")
plt.show(block=True)