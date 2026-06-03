"""
collision.py
============
UAV-UAV cell-contention and swap/crossing resolver.

    committed = resolve_moves(intents, cur_pos, subleader_ids)

Used by mainfile.py in a two-phase move each animation frame:
  Phase 1 — compute every agent's intended next cell (no commits yet).
  Phase 2 — call resolve_moves, then commit only the approved cells.
"""


def resolve_moves(intents: dict, cur_pos: dict, subleader_ids: set) -> dict:
    """
    Resolve cell contention and swap/crossing conflicts for one sim step.

    Parameters
    ----------
    intents       : {agent_id: intended_cell}
                    "L" = main leader, int = follower index.
                    Must contain every agent that has a pending move or stay.
    cur_pos       : {agent_id: current_cell}  (same key set as intents)
    subleader_ids : set of follower indices currently acting as sub-leaders

    Priority (highest first)
    ------------------------
    "L"  →  sub-leaders by ascending index  →  followers by ascending index

    Rules
    -----
    Cell contention : lower-priority agent waits (stays at current cell).
    Swap / crossing : BOTH agents wait, regardless of priority.
    Stay            : intent == current is always allowed; cell is held against
                      all movers (a stationary drone is an immovable obstacle).

    Returns
    -------
    {agent_id: committed_cell}  — integer (row, col) tuples throughout.
    """
    def pkey(aid):
        if aid == "L":            return (0, 0)
        if aid in subleader_ids:  return (1, int(aid))
        return (2, int(aid))

    # ── 1. Detect swap pairs ──────────────────────────────────────────────
    # A swap is: A intends B's current cell AND B intends A's current cell,
    # and both are actual moves (not stay-in-place).
    swap_blocked: set = set()
    aids = list(intents)
    for i in range(len(aids)):
        for j in range(i + 1, len(aids)):
            a, b = aids[i], aids[j]
            if (intents[a] == cur_pos.get(b)
                    and intents[b] == cur_pos.get(a)
                    and intents[a] != cur_pos[a]
                    and intents[b] != cur_pos[b]):
                swap_blocked.add(a)
                swap_blocked.add(b)

    # ── 2. Pre-claim cells held by stayers and swap-blocked agents ────────
    # These cells are unavailable to any mover, regardless of priority.
    claimed: set = set()
    for aid in aids:
        if intents[aid] == cur_pos[aid] or aid in swap_blocked:
            claimed.add(cur_pos[aid])

    # ── 3. Greedy assignment in priority order ────────────────────────────
    committed: dict = {}
    for aid in sorted(intents, key=pkey):
        current = cur_pos[aid]
        target  = intents[aid]

        if aid in swap_blocked or target in claimed:
            committed[aid] = current
            claimed.add(current)   # hold cell so lower-priority agents can't take it
        else:
            committed[aid] = target
            claimed.add(target)

    return committed


# ══════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    failures = 0

    def _ok(label, committed):
        cells = list(committed.values())
        passed = len(cells) == len(set(cells))
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}: {committed}")
        if not passed:
            global failures
            failures += 1
        return passed

    def _no_swap(label, intents, committed, cur_pos):
        aids = list(intents)
        clean = True
        for i in range(len(aids)):
            for j in range(i + 1, len(aids)):
                a, b = aids[i], aids[j]
                if (committed.get(a) == cur_pos.get(b)
                        and committed.get(b) == cur_pos.get(a)
                        and cur_pos[a] != cur_pos[b]):
                    print(f"  [FAIL] {label}: swap persisted between {a} and {b}")
                    clean = False
        if clean:
            print(f"  [PASS] {label}: no swap")
        global failures
        if not clean:
            failures += 1
        return clean

    print("=== resolve_moves self-test ===\n")

    # ── 1. No conflicts — all moves approved ──────────────────────────────
    print("Test 1: no conflicts")
    c = resolve_moves({"L": (0,1), 0: (1,1), 1: (2,1)},
                      {"L": (0,0), 0: (1,0), 1: (2,0)}, set())
    _ok("no-conflict", c)

    # ── 2. Cell contention — two followers want the same cell ─────────────
    print("\nTest 2: cell contention (followers 0 and 1 both target (5,5))")
    cur  = {"L": (0,0), 0: (3,5), 1: (7,5)}
    intn = {"L": (0,1), 0: (5,5), 1: (5,5)}
    c = resolve_moves(intn, cur, set())
    if _ok("contention-no-collision", c):
        assert c[0] == (5,5), f"follower 0 (lower idx) should win, got {c[0]}"
        assert c[1] != (5,5), f"follower 1 should be blocked"
        print("  [PASS] follower 0 wins, follower 1 waits")

    # ── 3. Swap — two followers exchange cells ────────────────────────────
    print("\nTest 3: swap (0 at A->B, 1 at B->A)")
    A, B = (1,1), (1,2)
    cur  = {"L": (0,0), 0: A, 1: B}
    intn = {"L": (0,1), 0: B,   1: A}
    c = resolve_moves(intn, cur, set())
    _ok("swap-no-collision", c)
    _no_swap("swap-blocked", intn, c, cur)
    assert c[0] == A and c[1] == B, f"both should stay: got {c[0]}, {c[1]}"
    print(f"  [PASS] both blocked: 0 stays {A}, 1 stays {B}")

    # ── 4. Stayer blocks a mover ──────────────────────────────────────────
    print("\nTest 4: follower staying blocks leader trying to enter same cell")
    cur  = {"L": (2,2), 0: (2,3)}
    intn = {"L": (2,3), 0: (2,3)}   # follower stays
    c = resolve_moves(intn, cur, set())
    _ok("stayer-blocks-mover", c)
    assert c["L"] == (2,2), f"leader should be blocked, got {c['L']}"
    print("  [PASS] leader blocked by stationary follower")

    # ── 5. Sub-leader beats follower for same cell ────────────────────────
    print("\nTest 5: sub-leader (idx 1) vs follower (idx 2) - sub-leader wins")
    cur  = {"L": (0,0), 1: (3,3), 2: (5,5)}
    intn = {"L": (0,1), 1: (4,4), 2: (4,4)}
    c = resolve_moves(intn, cur, {1})
    _ok("subleader-wins", c)
    assert c[1] == (4,4) and c[2] != (4,4), f"sub-leader should win: {c}"
    print("  [PASS] sub-leader 1 gets (4,4), follower 2 blocked")

    # ── 6. Three-way contention ───────────────────────────────────────────
    print("\nTest 6: three followers all target (9,9)")
    cur  = {"L": (0,0), 0: (9,8), 1: (9,10), 2: (8,9)}
    intn = {"L": (0,1), 0: (9,9), 1: (9,9),  2: (9,9)}
    c = resolve_moves(intn, cur, set())
    _ok("three-way", c)
    assert c[0] == (9,9), f"lowest index should win, got {c[0]}"
    print("  [PASS] follower 0 wins, 1 and 2 blocked")

    # ── 7. Chain move: A into B's old cell after B moves away ────────────
    print("\nTest 7: chain (A at X->Y, B at Y->Z - no conflict)")
    cur  = {"L": (0,0), 0: (1,0), 1: (1,1)}
    intn = {"L": (0,1), 0: (1,1), 1: (1,2)}   # 0 wants 1's current cell; 1 is leaving
    c = resolve_moves(intn, cur, set())
    _ok("chain-move", c)
    assert c[0] == (1,1) and c[1] == (1,2), f"chain should succeed: {c}"
    print("  [PASS] chain move allowed (B vacates before A arrives)")

    print(f"\n=== {'ALL PASSED' if failures == 0 else str(failures) + ' FAILURE(S)'} ===")
