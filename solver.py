"""
Sliding Puzzle Solver
=====================
Validates an NxN sliding puzzle and finds the optimal solution.

When optimal search takes too long, returns a quick (near-optimal) solution
immediately and continues searching for the optimal one in the background.
The caller can poll or block until the optimal result is ready.

Input:  list of lists of ints, with None for the empty slot.
Output: SolveResult with moves, optimality flag, and background handle.
"""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class PuzzleError(Exception):
    """Raised when the input puzzle is invalid."""


def validate(puzzle: list[list[int | None]]) -> tuple[int, tuple[int, int]]:
    """Validate the puzzle grid and return (n, blank_pos).

    Checks:
      1. Non-empty, square grid (every row has the same length as the number of rows).
      2. Contains exactly the integers 1..n²-1 plus one None.
      3. The puzzle is solvable (inversion + blank-row parity check).

    Raises PuzzleError with a descriptive message on failure.
    """
    if not puzzle or not isinstance(puzzle, list):
        raise PuzzleError("Puzzle must be a non-empty list of lists.")

    n = len(puzzle)
    for i, row in enumerate(puzzle):
        if not isinstance(row, list) or len(row) != n:
            raise PuzzleError(
                f"Row {i} has length {len(row) if isinstance(row, list) else '?'}, "
                f"expected {n}. The puzzle must be a square grid."
            )

    # Collect all values
    flat: list[int | None] = []
    blank_pos: tuple[int, int] | None = None
    for r, row in enumerate(puzzle):
        for c, val in enumerate(row):
            if val is None:
                if blank_pos is not None:
                    raise PuzzleError("Puzzle contains more than one empty slot (None).")
                blank_pos = (r, c)
            elif not isinstance(val, int):
                raise PuzzleError(
                    f"Invalid value {val!r} at ({r}, {c}). "
                    "Expected an integer or None."
                )
            flat.append(val)

    if blank_pos is None:
        raise PuzzleError("Puzzle has no empty slot (None).")

    expected = set(range(1, n * n))
    actual = {v for v in flat if v is not None}
    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        parts = []
        if missing:
            parts.append(f"missing tiles: {sorted(missing)}")
        if extra:
            parts.append(f"unexpected values: {sorted(extra)}")
        raise PuzzleError(f"Invalid tile set — {', '.join(parts)}.")

    # Solvability check
    if not _is_solvable(flat, n, blank_pos):
        raise PuzzleError("This puzzle configuration is unsolvable.")

    return n, blank_pos


def _is_solvable(flat: list[int | None], n: int, blank_pos: tuple[int, int]) -> bool:
    """Determine whether the puzzle is solvable.

    The goal state has tiles 1..n²-1 in row-major order with the blank at
    blank_pos (same position as in the start state).

    Solvability is determined by computing the parity of the permutation that
    transforms the start arrangement into the goal arrangement.  Because the
    blank occupies the same cell in both start and goal, we only need to look
    at the permutation of the non-blank tiles across the non-blank positions.

    A permutation is reachable (even parity) iff the number of inversions is
    even.
    """
    blank_index = blank_pos[0] * n + blank_pos[1]

    # Collect start tiles at non-blank positions in row-major order
    start_at_nonblank = []
    for i in range(n * n):
        if i != blank_index:
            start_at_nonblank.append(flat[i])

    # perm[k] = the non-blank-position where tile start_at_nonblank[k] belongs
    # in the goal.  Goal tile at non-blank-position j is j+1.
    # So tile t belongs at non-blank-position t-1.
    perm = [t - 1 for t in start_at_nonblank]

    # Count the parity of this permutation by counting inversions.
    inversions = 0
    m = len(perm)
    for i in range(m):
        for j in range(i + 1, m):
            if perm[i] > perm[j]:
                inversions += 1

    return inversions % 2 == 0


# ---------------------------------------------------------------------------
# Goal state construction
# ---------------------------------------------------------------------------

def build_goal(n: int, blank_pos: tuple[int, int]) -> tuple[tuple[int | None, ...], ...]:
    """Build the goal state: tiles 1..n²-1 in row-major order, None at blank_pos."""
    blank_index = blank_pos[0] * n + blank_pos[1]
    flat: list[int | None] = []
    tile = 1
    for i in range(n * n):
        if i == blank_index:
            flat.append(None)
        else:
            flat.append(tile)
            tile += 1
    return tuple(tuple(flat[r * n:(r + 1) * n]) for r in range(n))


# ---------------------------------------------------------------------------
# State representation helpers
# ---------------------------------------------------------------------------

def _find_blank(state: tuple[tuple[int | None, ...], ...]) -> tuple[int, int]:
    for r, row in enumerate(state):
        for c, val in enumerate(row):
            if val is None:
                return (r, c)
    raise RuntimeError("No blank found")


# Directions: (dr, dc) — direction the BLANK moves
DIRECTIONS = {
    'up':    (-1, 0),
    'down':  (1, 0),
    'left':  (0, -1),
    'right': (0, 1),
}

OPPOSITE = {
    'up': 'down', 'down': 'up',
    'left': 'right', 'right': 'left',
}


def _neighbors(state: tuple[tuple[int | None, ...], ...], n: int, blank: tuple[int, int]):
    """Yield (new_state, new_blank, tile_moved, direction_name) for each valid move.

    direction_name describes the direction the TILE moves (opposite of blank).
    """
    br, bc = blank
    for direction, (dr, dc) in DIRECTIONS.items():
        nr, nc = br + dr, bc + dc
        if 0 <= nr < n and 0 <= nc < n:
            # Swap blank and tile
            rows = [list(row) for row in state]
            tile_moved = rows[nr][nc]
            rows[br][bc] = tile_moved
            rows[nr][nc] = None
            new_state = tuple(tuple(row) for row in rows)
            # The tile moves in the opposite direction from the blank
            tile_direction = OPPOSITE[direction]
            yield new_state, (nr, nc), tile_moved, tile_direction


# ---------------------------------------------------------------------------
# Heuristic — Manhattan distance
# ---------------------------------------------------------------------------

def _manhattan(state: tuple[tuple[int | None, ...], ...],
               goal_positions: dict[int, tuple[int, int]]) -> int:
    """Sum of Manhattan distances of each tile from its goal position."""
    dist = 0
    for r, row in enumerate(state):
        for c, val in enumerate(row):
            if val is not None and val in goal_positions:
                gr, gc = goal_positions[val]
                dist += abs(r - gr) + abs(c - gc)
    return dist


def _build_goal_positions(goal: tuple[tuple[int | None, ...], ...]) -> dict[int, tuple[int, int]]:
    positions: dict[int, tuple[int, int]] = {}
    for r, row in enumerate(goal):
        for c, val in enumerate(row):
            if val is not None:
                positions[val] = (r, c)
    return positions


# ---------------------------------------------------------------------------
# Cancellation support
# ---------------------------------------------------------------------------

class _Cancelled(Exception):
    """Raised internally when a solver detects it should stop."""


# ---------------------------------------------------------------------------
# A* solver (optimal, for small puzzles)
# ---------------------------------------------------------------------------

@dataclass(order=True)
class _AStarNode:
    f: int
    g: int = field(compare=False)
    state: tuple[tuple[int | None, ...], ...] = field(compare=False)
    blank: tuple[int, int] = field(compare=False)
    path: list[dict] = field(compare=False, default_factory=list)


def _solve_astar(
    start: tuple[tuple[int | None, ...], ...],
    goal: tuple[tuple[int | None, ...], ...],
    n: int,
    blank_pos: tuple[int, int],
    *,
    deadline: float | None = None,
    cancel: threading.Event | None = None,
) -> list[dict]:
    """A* search.  Raises _Cancelled if deadline is exceeded or cancel is set."""
    goal_positions = _build_goal_positions(goal)
    h = _manhattan(start, goal_positions)

    open_set: list[_AStarNode] = []
    heapq.heappush(open_set, _AStarNode(f=h, g=0, state=start, blank=blank_pos, path=[]))
    closed: set[tuple[tuple[int | None, ...], ...]] = set()

    check_interval = 1000  # check deadline every N expansions
    expansions = 0

    while open_set:
        node = heapq.heappop(open_set)
        if node.state == goal:
            return node.path

        if node.state in closed:
            continue
        closed.add(node.state)

        expansions += 1
        if expansions % check_interval == 0:
            if cancel and cancel.is_set():
                raise _Cancelled()
            if deadline is not None and time.monotonic() > deadline:
                raise _Cancelled()

        for new_state, new_blank, tile, direction in _neighbors(node.state, n, node.blank):
            if new_state not in closed:
                new_g = node.g + 1
                new_h = _manhattan(new_state, goal_positions)
                new_path = node.path + [{'tile': tile, 'direction': direction}]
                heapq.heappush(
                    open_set,
                    _AStarNode(f=new_g + new_h, g=new_g, state=new_state,
                               blank=new_blank, path=new_path),
                )

    raise PuzzleError("No solution found (this should not happen for a valid puzzle).")


# ---------------------------------------------------------------------------
# IDA* solver (memory-efficient, for larger puzzles)
# ---------------------------------------------------------------------------

def _solve_ida_star(
    start: tuple[tuple[int | None, ...], ...],
    goal: tuple[tuple[int | None, ...], ...],
    n: int,
    blank_pos: tuple[int, int],
    *,
    deadline: float | None = None,
    cancel: threading.Event | None = None,
) -> list[dict]:
    """IDA* search.  Raises _Cancelled if deadline is exceeded or cancel is set."""
    goal_positions = _build_goal_positions(goal)
    threshold = _manhattan(start, goal_positions)

    path: list[dict] = []
    INF = float('inf')
    nodes_since_check = 0
    check_interval = 5000

    def _check_cancelled():
        nonlocal nodes_since_check
        nodes_since_check += 1
        if nodes_since_check % check_interval == 0:
            if cancel and cancel.is_set():
                raise _Cancelled()
            if deadline is not None and time.monotonic() > deadline:
                raise _Cancelled()

    def search(state, blank, g, threshold, last_direction):
        _check_cancelled()
        h = _manhattan(state, goal_positions)
        f = g + h
        if f > threshold:
            return f
        if state == goal:
            return -1  # sentinel: found

        minimum = INF
        for new_state, new_blank, tile, direction in _neighbors(state, n, blank):
            # Prune: don't reverse the last move
            if last_direction is not None and direction == OPPOSITE[last_direction]:
                continue

            path.append({'tile': tile, 'direction': direction})
            result = search(new_state, new_blank, g + 1, threshold, direction)
            if result == -1:
                return -1
            if result < minimum:
                minimum = result
            path.pop()

        return minimum

    while True:
        result = search(start, blank_pos, 0, threshold, None)
        if result == -1:
            return list(path)
        if result == INF:
            raise PuzzleError("No solution found (this should not happen for a valid puzzle).")
        threshold = result


# ---------------------------------------------------------------------------
# Weighted A* solver (fast, near-optimal)
# ---------------------------------------------------------------------------

def _solve_weighted_astar(
    start: tuple[tuple[int | None, ...], ...],
    goal: tuple[tuple[int | None, ...], ...],
    n: int,
    blank_pos: tuple[int, int],
    weight: float = 3.0,
) -> list[dict]:
    """Weighted A* — trades optimality for speed.

    With weight > 1, the heuristic is inflated so the search is pulled
    strongly toward the goal.  The solution length is at most `weight`
    times the optimal length (in practice much closer).  For weight=1
    this degenerates to standard A*.
    """
    goal_positions = _build_goal_positions(goal)
    h = _manhattan(start, goal_positions)

    open_set: list[tuple[float, int, int, tuple, tuple, list]] = []
    counter = 0
    heapq.heappush(open_set, (weight * h, counter, 0, start, blank_pos, []))
    closed: set[tuple[tuple[int | None, ...], ...]] = set()

    while open_set:
        _f, _cnt, g, state, blank, path = heapq.heappop(open_set)
        if state == goal:
            return path

        if state in closed:
            continue
        closed.add(state)

        for new_state, new_blank, tile, direction in _neighbors(state, n, blank):
            if new_state not in closed:
                new_g = g + 1
                new_h = _manhattan(new_state, goal_positions)
                new_path = path + [{'tile': tile, 'direction': direction}]
                counter += 1
                heapq.heappush(
                    open_set,
                    (new_g + weight * new_h, counter, new_g, new_state,
                     new_blank, new_path),
                )

    raise PuzzleError("No solution found (this should not happen for a valid puzzle).")


# ---------------------------------------------------------------------------
# SolveResult — returned by solve()
# ---------------------------------------------------------------------------

@dataclass
class SolveResult:
    """Result of a puzzle solve.

    Attributes:
        moves:       The move list (quick or optimal depending on timing).
        is_optimal:  True if the returned moves are provably optimal.
        puzzle:      The original puzzle input (for reference).

    Methods:
        wait_for_optimal(timeout=None):
            Blocks until the optimal solution is available (or timeout in
            seconds expires).  Returns a new SolveResult with the optimal
            moves, or None on timeout.
        optimal_ready:
            Property — True if the background search has finished.
    """
    moves: list[dict[str, int | str]]
    is_optimal: bool
    puzzle: list[list[int | None]]
    _optimal_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _optimal_moves: list[dict] | None = field(default=None, repr=False)
    _optimal_error: Exception | None = field(default=None, repr=False)
    _bg_thread: threading.Thread | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.is_optimal:
            self._optimal_moves = self.moves
            self._optimal_event.set()

    @property
    def optimal_ready(self) -> bool:
        """True if the optimal solution has been computed."""
        return self._optimal_event.is_set()

    def wait_for_optimal(self, timeout: float | None = None) -> SolveResult | None:
        """Block until the optimal solution is ready.

        Args:
            timeout: Max seconds to wait.  None = wait forever.

        Returns:
            A new SolveResult with is_optimal=True, or None if timed out.

        Raises:
            The background solver's exception if it failed.
        """
        if self._optimal_event.wait(timeout):
            if self._optimal_error is not None:
                raise self._optimal_error
            assert self._optimal_moves is not None
            return SolveResult(
                moves=self._optimal_moves,
                is_optimal=True,
                puzzle=self.puzzle,
            )
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_DEFAULT_QUICK_TIMEOUT = 3.0  # seconds before falling back to greedy
_WEIGHTED_ASTAR_WEIGHT = 3.0  # heuristic inflation for quick solve


def solve(
    puzzle: list[list[int | None]],
    *,
    timeout: float = _DEFAULT_QUICK_TIMEOUT,
) -> SolveResult:
    """Validate and solve a sliding puzzle.

    Tries the optimal solver first.  If it doesn't finish within `timeout`
    seconds, returns a quick (near-optimal) solution immediately and
    continues searching for the optimal one in a background thread.

    Args:
        puzzle:  NxN grid as list of lists.  Tiles are integers 1..N²-1,
                 the empty slot is None.
        timeout: Seconds to wait for the optimal solver before falling back.
                 Set to 0 to always use the quick solver first.
                 Set to None to disable the timeout (always wait for optimal).

    Returns:
        SolveResult with:
          - moves: list of dicts, each with 'tile' (int) and 'direction' (str).
          - is_optimal: True if the solution is provably optimal.
          - wait_for_optimal(): blocks until optimal is available.
          - optimal_ready: property to poll.
    """
    n, blank_pos = validate(puzzle)
    goal = build_goal(n, blank_pos)
    start = tuple(tuple(row) for row in puzzle)

    if start == goal:
        return SolveResult(moves=[], is_optimal=True, puzzle=puzzle)

    # -- Attempt optimal solve within the time budget --------------------
    if timeout is not None and timeout > 0:
        deadline = time.monotonic() + timeout
        try:
            if n <= 3:
                moves = _solve_astar(start, goal, n, blank_pos, deadline=deadline)
            else:
                moves = _solve_ida_star(start, goal, n, blank_pos, deadline=deadline)
            return SolveResult(moves=moves, is_optimal=True, puzzle=puzzle)
        except _Cancelled:
            pass  # fall through to quick solve + background

    # -- Quick solve (weighted A*) ---------------------------------------
    quick_moves = _solve_weighted_astar(
        start, goal, n, blank_pos, weight=_WEIGHTED_ASTAR_WEIGHT,
    )

    result = SolveResult(
        moves=quick_moves,
        is_optimal=False,
        puzzle=puzzle,
    )

    # -- Background optimal solve ----------------------------------------
    def _background():
        try:
            if n <= 3:
                optimal = _solve_astar(start, goal, n, blank_pos)
            else:
                optimal = _solve_ida_star(start, goal, n, blank_pos)
            result._optimal_moves = optimal
        except Exception as exc:
            result._optimal_error = exc
        finally:
            result._optimal_event.set()

    thread = threading.Thread(target=_background, daemon=True)
    result._bg_thread = thread
    thread.start()

    return result


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def format_solution(moves: list[dict]) -> str:
    """Return a human-readable string describing the move list."""
    if not moves:
        return "Puzzle is already solved!"
    lines = [f"Solution in {len(moves)} move(s):\n"]
    for i, move in enumerate(moves, 1):
        lines.append(
            f"  {i:3d}. Move tile {move['tile']:>2d} {move['direction']}"
        )
    return "\n".join(lines)


def format_result(result: SolveResult) -> str:
    """Format a SolveResult including optimality status."""
    parts = []
    if result.is_optimal:
        parts.append(format_solution(result.moves))
        if result.moves:
            parts.append(f"\n  (optimal)")
    else:
        parts.append(format_solution(result.moves))
        parts.append(f"\n  (quick — may not be optimal, searching in background...)")
    return "".join(parts)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import ast
    import sys

    print("Sliding Puzzle Solver")
    print("=" * 40)
    print("Enter puzzle as a Python list of lists.")
    print("Use None for the empty slot.")
    print("Example: [[1,2,3],[4,None,5],[7,8,6]]")
    print()

    raw = input("Puzzle: ").strip()
    try:
        puzzle = ast.literal_eval(raw)
    except (ValueError, SyntaxError) as e:
        print(f"Could not parse input: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        result = solve(puzzle)
    except PuzzleError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print()
    print(format_result(result))

    if not result.is_optimal:
        print()
        print("Searching for optimal solution in the background...")
        print("Press Ctrl+C to stop waiting.\n")

        try:
            while not result.optimal_ready:
                # Poll every second so Ctrl+C works cleanly on Windows
                result._optimal_event.wait(timeout=1.0)

            optimal = result.wait_for_optimal()
            if optimal is None:
                print("\nBackground search did not produce a result.")
                sys.exit(0)

            quick_len = len(result.moves)
            optimal_len = len(optimal.moves)

            if optimal_len < quick_len:
                ans = input(
                    f"\nOptimal solution found: {optimal_len} moves "
                    f"(vs {quick_len} from quick search).\n"
                    f"View it? [y/n]: "
                ).strip().lower()
                if ans in ('y', 'yes', ''):
                    print()
                    print(format_solution(optimal.moves))
                    print(f"\n  (optimal)")
            else:
                print(f"\nQuick solution was already optimal ({quick_len} moves).")

        except KeyboardInterrupt:
            print("\nStopped waiting.")
