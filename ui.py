"""
Sliding Puzzle Solver — Tkinter GUI
====================================
Select the grid size (N), type tile numbers into the grid (leave one cell
empty for the blank), and hit Solve.  The solution is displayed as an
animated step-through on the grid itself.

If the optimal solver takes too long, a quick solution is shown first and
the UI updates when the optimal one is ready.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox
from solver import solve, build_goal, format_solution, PuzzleError, SolveResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_N = 2
MAX_N = 6
DEFAULT_N = 3

CELL_SIZE = 72          # pixels per cell
CELL_FONT_SIZE = 20
PAD = 4                 # inner padding in cells

COLOR_BG = "#2b2b2b"
COLOR_TILE = "#4a90d9"
COLOR_TILE_TEXT = "#ffffff"
COLOR_BLANK = "#1e1e1e"
COLOR_HIGHLIGHT = "#f5a623"
COLOR_SOLVED = "#7ec850"
COLOR_ENTRY_BG = "#3c3f41"
COLOR_ENTRY_FG = "#ffffff"
COLOR_ENTRY_ERR = "#ff6b6b"
COLOR_STATUS_FG = "#cccccc"
COLOR_BTN = "#4a90d9"
COLOR_BTN_FG = "#ffffff"
COLOR_OPTIMAL_BG = "#335c2b"


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class PuzzleSolverApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sliding Puzzle Solver")
        self.root.configure(bg=COLOR_BG)
        self.root.resizable(False, False)

        self.n = DEFAULT_N
        self.entries: list[list[tk.Entry]] = []
        self.grid_frame: tk.Frame | None = None
        self.canvas: tk.Canvas | None = None

        # Solve state
        self.result: SolveResult | None = None
        self.current_grid: list[list[int | None]] = []
        self.move_index = 0
        self.blank_pos: tuple[int, int] = (0, 0)       # tracks blank during stepping
        self.initial_blank_pos: tuple[int, int] = (0, 0)  # blank pos in the input
        self.animating = False
        self._poll_id: str | None = None

        self._build_ui()

    # ── UI construction ───────────────────────────────────────────────

    def _build_ui(self):
        # -- Top bar: N selector ---
        top = tk.Frame(self.root, bg=COLOR_BG)
        top.pack(fill=tk.X, padx=12, pady=(12, 4))

        tk.Label(
            top, text="Grid size (N):", bg=COLOR_BG, fg=COLOR_STATUS_FG,
            font=("Segoe UI", 11),
        ).pack(side=tk.LEFT)

        self.n_var = tk.IntVar(value=DEFAULT_N)
        spin = ttk.Spinbox(
            top, from_=MIN_N, to=MAX_N, width=4,
            textvariable=self.n_var, font=("Segoe UI", 11),
            command=self._on_n_changed,
        )
        spin.pack(side=tk.LEFT, padx=(6, 0))
        spin.bind("<Return>", lambda e: self._on_n_changed())

        # -- Input grid area ---
        self.input_area = tk.Frame(self.root, bg=COLOR_BG)
        self.input_area.pack(padx=12, pady=6)
        self._build_grid()

        # -- Buttons ---
        btn_frame = tk.Frame(self.root, bg=COLOR_BG)
        btn_frame.pack(padx=12, pady=4)

        self.solve_btn = tk.Button(
            btn_frame, text="Solve", command=self._on_solve,
            bg=COLOR_BTN, fg=COLOR_BTN_FG, font=("Segoe UI", 11, "bold"),
            activebackground=COLOR_HIGHLIGHT, activeforeground="#000",
            relief=tk.FLAT, padx=16, pady=4, cursor="hand2",
        )
        self.solve_btn.pack(side=tk.LEFT, padx=4)

        self.clear_btn = tk.Button(
            btn_frame, text="Clear", command=self._on_clear,
            bg="#555", fg="#fff", font=("Segoe UI", 11),
            activebackground="#777", activeforeground="#000",
            relief=tk.FLAT, padx=16, pady=4, cursor="hand2",
        )
        self.clear_btn.pack(side=tk.LEFT, padx=4)

        # -- Solution display (canvas + controls) ---
        self.solution_area = tk.Frame(self.root, bg=COLOR_BG)
        self.solution_area.pack(fill=tk.BOTH, padx=12, pady=(4, 8))

        # Status label
        self.status_var = tk.StringVar(value="Enter the puzzle and press Solve.")
        self.status_label = tk.Label(
            self.solution_area, textvariable=self.status_var,
            bg=COLOR_BG, fg=COLOR_STATUS_FG, font=("Segoe UI", 10),
            wraplength=400, justify=tk.LEFT,
        )
        self.status_label.pack(anchor=tk.W, pady=(0, 4))

        # Optimal banner (hidden initially)
        self.optimal_banner = tk.Frame(self.solution_area, bg=COLOR_OPTIMAL_BG)
        self.optimal_banner_label = tk.Label(
            self.optimal_banner, text="", bg=COLOR_OPTIMAL_BG, fg="#fff",
            font=("Segoe UI", 10),
        )
        self.optimal_banner_label.pack(side=tk.LEFT, padx=8, pady=4)
        self.optimal_btn = tk.Button(
            self.optimal_banner, text="Show optimal", command=self._on_show_optimal,
            bg=COLOR_SOLVED, fg="#000", font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=10, pady=2, cursor="hand2",
        )
        self.optimal_btn.pack(side=tk.LEFT, padx=(0, 8), pady=4)
        # Don't pack the banner yet — shown when optimal arrives

        # Canvas for animated grid
        self.canvas_frame = tk.Frame(self.solution_area, bg=COLOR_BG)
        # packed dynamically after solve

        # Step controls
        self.step_frame = tk.Frame(self.solution_area, bg=COLOR_BG)

        self.prev_btn = tk.Button(
            self.step_frame, text="< Prev", command=self._step_prev,
            bg="#555", fg="#fff", font=("Segoe UI", 10),
            relief=tk.FLAT, padx=10, pady=2, cursor="hand2",
        )
        self.prev_btn.pack(side=tk.LEFT, padx=4)

        self.step_label_var = tk.StringVar(value="")
        tk.Label(
            self.step_frame, textvariable=self.step_label_var,
            bg=COLOR_BG, fg=COLOR_STATUS_FG, font=("Segoe UI", 10),
            width=24, anchor=tk.CENTER,
        ).pack(side=tk.LEFT, padx=4)

        self.next_btn = tk.Button(
            self.step_frame, text="Next >", command=self._step_next,
            bg="#555", fg="#fff", font=("Segoe UI", 10),
            relief=tk.FLAT, padx=10, pady=2, cursor="hand2",
        )
        self.next_btn.pack(side=tk.LEFT, padx=4)

        self.auto_btn = tk.Button(
            self.step_frame, text="Auto-play", command=self._auto_play,
            bg=COLOR_BTN, fg=COLOR_BTN_FG, font=("Segoe UI", 10),
            relief=tk.FLAT, padx=10, pady=2, cursor="hand2",
        )
        self.auto_btn.pack(side=tk.LEFT, padx=(12, 4))

    # ── Grid of entry fields ─────────────────────────────────────────

    def _build_grid(self):
        # Clear old grid
        for widget in self.input_area.winfo_children():
            widget.destroy()
        self.entries = []

        n = self.n

        # Instruction
        tk.Label(
            self.input_area,
            text=f"Type tile numbers 1\u2013{n*n - 1}. Leave one cell empty for the blank.",
            bg=COLOR_BG, fg=COLOR_STATUS_FG, font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(0, 4))

        grid = tk.Frame(self.input_area, bg=COLOR_BG)
        grid.pack()

        for r in range(n):
            row_entries = []
            for c in range(n):
                e = tk.Entry(
                    grid, width=3, justify=tk.CENTER,
                    font=("Consolas", CELL_FONT_SIZE),
                    bg=COLOR_ENTRY_BG, fg=COLOR_ENTRY_FG,
                    insertbackground=COLOR_ENTRY_FG,
                    relief=tk.FLAT, highlightthickness=2,
                    highlightbackground="#555", highlightcolor=COLOR_BTN,
                )
                e.grid(row=r, column=c, padx=2, pady=2, ipady=4)
                # Auto-advance: when user types enough digits, jump to next cell
                e.bind("<KeyRelease>", lambda ev, r=r, c=c: self._on_key(ev, r, c))
                row_entries.append(e)
            self.entries.append(row_entries)

        # Focus first cell
        self.entries[0][0].focus_set()

    def _on_key(self, event, r, c):
        """Auto-advance to the next cell after input."""
        n = self.n
        max_digits = len(str(n * n - 1))
        val = self.entries[r][c].get().strip()

        # Reset error highlight
        self.entries[r][c].configure(highlightbackground="#555")

        if len(val) >= max_digits:
            # Advance to next cell
            nc = c + 1
            nr = r
            if nc >= n:
                nc = 0
                nr += 1
            if nr < n:
                self.entries[nr][nc].focus_set()
                self.entries[nr][nc].select_range(0, tk.END)

    def _on_n_changed(self):
        try:
            new_n = self.n_var.get()
        except tk.TclError:
            return
        if new_n < MIN_N or new_n > MAX_N:
            return
        if new_n == self.n and self.entries:
            return
        self.n = new_n
        self._reset_solution_area()
        self._build_grid()

    # ── Read grid from entries ────────────────────────────────────────

    def _read_grid(self) -> list[list[int | None]] | None:
        """Parse entry fields into a puzzle grid.  Returns None on error."""
        n = self.n
        grid: list[list[int | None]] = []
        has_error = False

        for r in range(n):
            row: list[int | None] = []
            for c in range(n):
                raw = self.entries[r][c].get().strip()
                if raw == "":
                    row.append(None)
                else:
                    try:
                        val = int(raw)
                        row.append(val)
                    except ValueError:
                        self.entries[r][c].configure(highlightbackground=COLOR_ENTRY_ERR)
                        has_error = True
                        row.append(-1)  # placeholder
            grid.append(row)

        if has_error:
            self.status_var.set("Some cells have invalid values (not a number).")
            return None
        return grid

    # ── Solve ─────────────────────────────────────────────────────────

    def _on_solve(self):
        self._reset_solution_area()

        grid = self._read_grid()
        if grid is None:
            return

        try:
            result = self.result = solve(grid)
        except PuzzleError as e:
            self.status_var.set(f"Error: {e}")
            return

        if not result.moves:
            self.status_var.set("Puzzle is already solved!")
            return

        tag = "optimal" if result.is_optimal else "quick"
        self.status_var.set(
            f"Solution: {len(result.moves)} moves ({tag})"
        )

        # Setup animation state
        self.current_grid = [list(row) for row in grid]
        self.move_index = 0
        # find blank
        for r in range(self.n):
            for c in range(self.n):
                if self.current_grid[r][c] is None:
                    self.blank_pos = (r, c)
                    self.initial_blank_pos = (r, c)

        self._show_canvas()
        self._draw_grid()
        self._update_step_label()

        # If not optimal, start polling for background result
        if not result.is_optimal:
            self._poll_optimal()

    def _poll_optimal(self):
        """Check every 500ms if the background optimal solver has finished."""
        if self.result is None:
            return
        if self.result.optimal_ready:
            try:
                optimal = self.result.wait_for_optimal(timeout=0)
            except Exception:
                return
            if optimal is None:
                return
            quick_len = len(self.result.moves)
            opt_len = len(optimal.moves)
            if opt_len < quick_len:
                self.optimal_banner_label.configure(
                    text=f"Optimal found: {opt_len} moves (vs {quick_len} quick)"
                )
                self.optimal_banner.pack(fill=tk.X, pady=(0, 4), before=self.canvas_frame)
                self._optimal_result = optimal
            else:
                self.status_var.set(
                    f"Solution: {quick_len} moves (confirmed optimal)"
                )
        else:
            self._poll_id = self.root.after(500, self._poll_optimal)

    def _on_show_optimal(self):
        """Switch to the optimal solution."""
        if not hasattr(self, '_optimal_result') or self.result is None:
            return
        self.result = SolveResult(
            moves=self._optimal_result.moves,
            is_optimal=True,
            puzzle=self.result.puzzle,
        )
        self.optimal_banner.pack_forget()

        # Reset grid to initial state
        grid = self.result.puzzle
        self.current_grid = [list(row) for row in grid]
        self.move_index = 0
        for r in range(self.n):
            for c in range(self.n):
                if self.current_grid[r][c] is None:
                    self.blank_pos = (r, c)
                    self.initial_blank_pos = (r, c)

        self.status_var.set(
            f"Solution: {len(self.result.moves)} moves (optimal)"
        )
        self._draw_grid()
        self._update_step_label()

    # ── Canvas drawing ────────────────────────────────────────────────

    def _show_canvas(self):
        """Pack the canvas and step controls."""
        n = self.n
        size = n * CELL_SIZE + (n + 1) * PAD

        self.canvas_frame.pack(pady=(0, 4))

        if self.canvas is not None:
            self.canvas.destroy()
        self.canvas = tk.Canvas(
            self.canvas_frame, width=size, height=size,
            bg=COLOR_BLANK, highlightthickness=0,
        )
        self.canvas.pack()

        self.step_frame.pack(pady=(0, 4))

    def _draw_grid(self, highlight: tuple[int, int] | None = None):
        """Redraw the entire grid on the canvas."""
        if self.canvas is None:
            return
        self.canvas.delete("all")
        n = self.n

        for r in range(n):
            for c in range(n):
                x1 = PAD + c * (CELL_SIZE + PAD)
                y1 = PAD + r * (CELL_SIZE + PAD)
                x2 = x1 + CELL_SIZE
                y2 = y1 + CELL_SIZE

                val = self.current_grid[r][c]
                if val is None:
                    color = COLOR_BLANK
                elif (r, c) == highlight:
                    color = COLOR_HIGHLIGHT
                else:
                    # Check if tile is in its goal position
                    goal = build_goal(n, self.initial_blank_pos)
                    if goal[r][c] == val:
                        color = COLOR_SOLVED
                    else:
                        color = COLOR_TILE

                self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill=color, outline="", width=0,
                )
                if val is not None:
                    self.canvas.create_text(
                        (x1 + x2) // 2, (y1 + y2) // 2,
                        text=str(val), fill=COLOR_TILE_TEXT,
                        font=("Consolas", CELL_FONT_SIZE, "bold"),
                    )

    # ── Step navigation ───────────────────────────────────────────────

    def _update_step_label(self):
        if self.result is None:
            return
        total = len(self.result.moves)
        if self.move_index == 0:
            self.step_label_var.set(f"Start  ({total} moves total)")
        else:
            move = self.result.moves[self.move_index - 1]
            self.step_label_var.set(
                f"Step {self.move_index}/{total}: "
                f"tile {move['tile']} {move['direction']}"
            )

    def _apply_move(self, move: dict):
        """Apply a single move to current_grid, updating blank_pos."""
        # direction describes the TILE's movement; blank moves opposite
        tile_dir = move['direction']
        blank_dir = {'up': 'down', 'down': 'up',
                     'left': 'right', 'right': 'left'}[tile_dir]
        dr, dc = {'up': (-1, 0), 'down': (1, 0),
                  'left': (0, -1), 'right': (0, 1)}[blank_dir]
        br, bc = self.blank_pos
        nr, nc = br + dr, bc + dc
        self.current_grid[br][bc] = self.current_grid[nr][nc]
        self.current_grid[nr][nc] = None
        self.blank_pos = (nr, nc)

    def _undo_move(self, move: dict):
        """Reverse a single move."""
        # direction describes the TILE's movement.
        # To undo: the blank must move in the SAME direction as the tile
        # (since originally the blank moved opposite to tile direction).
        tile_dir = move['direction']
        dr, dc = {'up': (-1, 0), 'down': (1, 0),
                  'left': (0, -1), 'right': (0, 1)}[tile_dir]
        br, bc = self.blank_pos
        nr, nc = br + dr, bc + dc
        self.current_grid[br][bc] = self.current_grid[nr][nc]
        self.current_grid[nr][nc] = None
        self.blank_pos = (nr, nc)

    def _step_next(self):
        if self.result is None or self.move_index >= len(self.result.moves):
            return
        move = self.result.moves[self.move_index]
        self._apply_move(move)
        self.move_index += 1

        # Highlight the tile that just moved (now at the old blank position)
        # direction describes the TILE's movement; blank moved opposite
        tile_dir = move['direction']
        blank_dir = {'up': 'down', 'down': 'up',
                     'left': 'right', 'right': 'left'}[tile_dir]
        dr, dc = {'up': (-1, 0), 'down': (1, 0),
                  'left': (0, -1), 'right': (0, 1)}[blank_dir]
        br, bc = self.blank_pos
        # The tile moved INTO (br - dr, bc - dc) — the old blank position
        highlight = (br - dr, bc - dc)
        self._draw_grid(highlight=highlight)
        self._update_step_label()

    def _step_prev(self):
        if self.result is None or self.move_index <= 0:
            return
        self.move_index -= 1
        move = self.result.moves[self.move_index]
        self._undo_move(move)
        self._draw_grid()
        self._update_step_label()

    def _auto_play(self):
        """Animate all remaining moves."""
        if self.animating:
            self.animating = False  # stop
            self.auto_btn.configure(text="Auto-play")
            return

        if self.result is None or self.move_index >= len(self.result.moves):
            return

        self.animating = True
        self.auto_btn.configure(text="Stop")
        self._auto_step()

    def _auto_step(self):
        if not self.animating:
            return
        if self.result is None or self.move_index >= len(self.result.moves):
            self.animating = False
            self.auto_btn.configure(text="Auto-play")
            return
        self._step_next()
        delay = max(100, 600 - self.n * 80)  # faster for bigger grids
        self.root.after(delay, self._auto_step)

    # ── Clear / reset ─────────────────────────────────────────────────

    def _on_clear(self):
        self._reset_solution_area()
        for r in range(self.n):
            for c in range(self.n):
                self.entries[r][c].delete(0, tk.END)
                self.entries[r][c].configure(highlightbackground="#555")
        self.entries[0][0].focus_set()
        self.status_var.set("Enter the puzzle and press Solve.")

    def _reset_solution_area(self):
        self.animating = False
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None
        self.result = None
        self.optimal_banner.pack_forget()
        self.canvas_frame.pack_forget()
        self.step_frame.pack_forget()
        if self.canvas is not None:
            self.canvas.destroy()
            self.canvas = None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    root = tk.Tk()
    app = PuzzleSolverApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
