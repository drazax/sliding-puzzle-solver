"""Tests for the sliding puzzle solver."""

import time
import pytest
from solver import (
    solve, validate, build_goal, PuzzleError, SolveResult,
    _solve_weighted_astar,
)


# ── Validation tests ──────────────────────────────────────────────────────

class TestValidation:
    def test_empty_input(self):
        with pytest.raises(PuzzleError, match="non-empty"):
            validate([])

    def test_non_square(self):
        with pytest.raises(PuzzleError, match="square"):
            validate([[1, 2, 3], [4, None, 5]])

    def test_ragged_rows(self):
        with pytest.raises(PuzzleError, match="Row 1"):
            validate([[1, 2, 3], [4, None], [7, 8, 6]])

    def test_duplicate_none(self):
        with pytest.raises(PuzzleError, match="more than one"):
            validate([[None, 2, 3], [4, None, 5], [7, 8, 6]])

    def test_no_none(self):
        with pytest.raises(PuzzleError, match="no empty slot"):
            validate([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    def test_missing_tile(self):
        with pytest.raises(PuzzleError, match="missing tiles"):
            validate([[1, 2, 3], [4, 10, 5], [7, 8, None]])

    def test_invalid_type(self):
        with pytest.raises(PuzzleError, match="Invalid value"):
            validate([[1, 2, 3], [4, "x", 5], [7, 8, None]])

    def test_unsolvable_3x3(self):
        with pytest.raises(PuzzleError, match="unsolvable"):
            validate([[2, 1, 3], [4, 5, 6], [7, 8, None]])

    def test_valid_3x3(self):
        n, blank = validate([[1, 2, 3], [4, 5, 6], [7, None, 8]])
        assert n == 3
        assert blank == (2, 1)

    def test_valid_4x4(self):
        n, blank = validate([
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, None, 15],
        ])
        assert n == 4
        assert blank == (3, 2)


# ── Goal state tests ─────────────────────────────────────────────────────

class TestGoalState:
    def test_blank_bottom_right(self):
        goal = build_goal(3, (2, 2))
        assert goal == ((1, 2, 3), (4, 5, 6), (7, 8, None))

    def test_blank_top_left(self):
        goal = build_goal(3, (0, 0))
        assert goal == ((None, 1, 2), (3, 4, 5), (6, 7, 8))

    def test_blank_center(self):
        goal = build_goal(3, (1, 1))
        assert goal == ((1, 2, 3), (4, None, 5), (6, 7, 8))


# ── Solver tests ─────────────────────────────────────────────────────────

class TestSolver:
    def test_already_solved_3x3(self):
        result = solve([[1, 2, 3], [4, 5, 6], [7, 8, None]])
        assert result.moves == []
        assert result.is_optimal

    def test_already_solved_blank_center(self):
        result = solve([[1, 2, 3], [4, None, 5], [6, 7, 8]])
        assert result.moves == []
        assert result.is_optimal

    def test_simple_3x3(self):
        puzzle = [[1, 2, 3], [4, None, 5], [7, 8, 6]]
        result = solve(puzzle)
        assert result.is_optimal  # 3x3 should always be fast enough
        _verify_solution(puzzle, result.moves)
        assert len(result.moves) > 0

    def test_harder_3x3(self):
        puzzle = [[8, 6, 7], [2, 5, 4], [3, None, 1]]
        result = solve(puzzle)
        assert result.is_optimal
        _verify_solution(puzzle, result.moves)
        assert len(result.moves) <= 31

    def test_blank_top_left_3x3(self):
        puzzle = [[None, 2, 3], [1, 4, 5], [6, 7, 8]]
        result = solve(puzzle)
        assert result.is_optimal
        _verify_solution(puzzle, result.moves)
        assert len(result.moves) > 0

    def test_2x2(self):
        puzzle = [[3, None], [1, 2]]
        result = solve(puzzle)
        assert result.is_optimal
        _verify_solution(puzzle, result.moves)
        assert len(result.moves) == 4

    def test_4x4_already_solved(self):
        puzzle = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, None, 15],
        ]
        result = solve(puzzle)
        assert result.moves == []
        assert result.is_optimal

    def test_4x4_solvable(self):
        puzzle = [
            [1, 2, 3, 4],
            [6, None, 7, 8],
            [5, 10, 12, 15],
            [9, 13, 14, 11],
        ]
        result = solve(puzzle)
        _verify_solution(puzzle, result.moves)
        assert len(result.moves) > 0

    def test_move_format(self):
        """Every move must have 'tile' (int) and 'direction' (str) keys."""
        puzzle = [[1, 2, 3], [4, None, 5], [7, 8, 6]]
        result = solve(puzzle)
        for move in result.moves:
            assert isinstance(move['tile'], int)
            assert move['direction'] in ('up', 'down', 'left', 'right')

    def test_unsolvable_rejected(self):
        with pytest.raises(PuzzleError, match="unsolvable"):
            solve([[2, 1, 3], [4, 5, 6], [7, 8, None]])


# ── SolveResult API tests ────────────────────────────────────────────────

class TestSolveResult:
    def test_optimal_result_properties(self):
        """When solve returns optimal, result is fully populated."""
        result = solve([[1, 2, 3], [4, None, 5], [7, 8, 6]])
        assert result.is_optimal
        assert result.optimal_ready
        # wait_for_optimal should return immediately
        opt = result.wait_for_optimal(timeout=0.1)
        assert opt is not None
        assert opt.is_optimal
        assert opt.moves == result.moves

    def test_quick_result_background_completes(self):
        """When timeout=0, a quick result is returned and background runs."""
        puzzle = [[8, 6, 7], [2, 5, 4], [3, None, 1]]
        result = solve(puzzle, timeout=0)
        # Quick result should be valid (reaches goal) but maybe not optimal
        _verify_solution(puzzle, result.moves)
        assert not result.is_optimal

        # Wait for background to finish (should be fast for 3x3)
        optimal = result.wait_for_optimal(timeout=30)
        assert optimal is not None
        assert optimal.is_optimal
        _verify_solution(puzzle, optimal.moves)
        # Optimal should be <= quick
        assert len(optimal.moves) <= len(result.moves)

    def test_wait_for_optimal_timeout(self):
        """wait_for_optimal returns None if timeout expires."""
        # Force quick path
        puzzle = [[8, 6, 7], [2, 5, 4], [3, None, 1]]
        result = solve(puzzle, timeout=0)
        # Don't wait long enough (background is fast for 3x3 but test the API)
        # This might or might not be None depending on speed, so just test
        # the type contract
        opt = result.wait_for_optimal(timeout=0.0001)
        assert opt is None or opt.is_optimal


# ── Weighted A* tests ────────────────────────────────────────────────────

class TestWeightedAStar:
    def test_weighted_produces_valid_solution(self):
        """Weighted A* must produce a valid (but possibly non-optimal) path."""
        puzzle = [[8, 6, 7], [2, 5, 4], [3, None, 1]]
        n = 3
        blank_pos = (2, 1)
        goal = build_goal(n, blank_pos)
        start = tuple(tuple(row) for row in puzzle)
        moves = _solve_weighted_astar(start, goal, n, blank_pos, weight=3.0)
        _verify_solution(puzzle, moves)
        assert len(moves) > 0

    def test_weight_1_is_optimal(self):
        """Weight=1 should behave like standard A* and give optimal results."""
        puzzle = [[8, 6, 7], [2, 5, 4], [3, None, 1]]
        n = 3
        blank_pos = (2, 1)
        goal = build_goal(n, blank_pos)
        start = tuple(tuple(row) for row in puzzle)
        moves_w1 = _solve_weighted_astar(start, goal, n, blank_pos, weight=1.0)
        # Compare to optimal
        result = solve(puzzle)
        assert len(moves_w1) == len(result.moves)


# ── Helper ────────────────────────────────────────────────────────────────

def _verify_solution(puzzle, moves):
    """Apply moves to the puzzle and assert it reaches the goal state."""
    n = len(puzzle)
    grid = [list(row) for row in puzzle]

    br, bc = -1, -1
    for r in range(n):
        for c in range(n):
            if grid[r][c] is None:
                br, bc = r, c

    blank_start = (br, bc)
    direction_deltas = {
        'up': (-1, 0),
        'down': (1, 0),
        'left': (0, -1),
        'right': (0, 1),
    }
    opposite = {'up': 'down', 'down': 'up', 'left': 'right', 'right': 'left'}

    for i, move in enumerate(moves):
        # direction describes the TILE's movement; blank moves opposite
        blank_dir = opposite[move['direction']]
        dr, dc = direction_deltas[blank_dir]
        nr, nc = br + dr, bc + dc
        assert 0 <= nr < n and 0 <= nc < n, f"Move {i+1} goes out of bounds"
        assert grid[nr][nc] == move['tile'], (
            f"Move {i+1}: expected tile {move['tile']} at ({nr},{nc}), "
            f"found {grid[nr][nc]}"
        )
        grid[br][bc] = grid[nr][nc]
        grid[nr][nc] = None
        br, bc = nr, nc

    goal = build_goal(n, blank_start)
    result = tuple(tuple(row) for row in grid)
    assert result == goal, f"Solution does not reach goal.\nGot:  {result}\nGoal: {goal}"
