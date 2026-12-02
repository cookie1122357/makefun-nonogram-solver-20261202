# Nonogram solver

Exact line solver (forward/backward DP over block boundaries, deriving every
cell all placements agree on) run to a fixed point with a dirty-line queue,
plus probing (try the most constrained cells both ways with a full
propagation on a copy) and depth-first search that branches on the line with
the fewest feasible placements, black first on the cell the placements split
most evenly.

Deterministic: no clock, no randomness. Work is budgeted by search nodes
(2,000,000 across the 10-puzzle set, allocated by puzzle area, smallest
first, unspent budget banks forward, no puzzle takes more than half), never
by wall time, so two runs are byte-identical.

Run: `node main.ts` reads `/input/<id>/puzzle.txt` for `i001`..`i010` and
writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories for
local testing. Node 22, no dependencies.
