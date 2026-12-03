# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Li758258/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Li758258/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram solver in a single TypeScript file (`main.ts`, Node 22, no dependencies). It solves a set of 10 puzzles — up to 70×70 — inside a 60-second wall-clock budget.

## How it works

1. **Exact line solving** — each row/column is solved by a prefix/suffix dynamic program over its block placements; the intersection of all placements gives forced cells. A dirty-line queue propagates to a fixed point.
2. **Probing** — every unknown cell is tried both ways; a contradiction rules out a value, agreement between the two trials fixes a cell.
3. **Belief propagation + agreement decimation** — row/column factors exchange cavity messages (damped log-odds, forward/backward DP over placements); cells on which the row and column factors independently agree are fixed. Each batch is probe-verified, and a batch that probing proves wrong is cut back to its largest passing prefix.
4. **Exact finish** — the residual core is closed by depth-first search (plain DFS first; probing at the root only if plain DFS runs out of budget). Only when that fails does the search branch on the most certain cell.

All cutoffs are counts of work (line solves, BP sweeps), never the wall clock, so two runs of the same input write byte-identical output. A puzzle left unsolved when its work budget is spent is answered with its partial grid, unknown cells written empty, so the answer is always in the required format.

## Input / output

- Input: `/input/<id>/puzzle.txt` — `"<width> <height>"`, then one line of block lengths per row (top to bottom), then one per column (left to right); an empty line's clue is `0`.
- Output: `/output/<id>/solution.txt` — one line per row, `#` filled, `.` empty.

```sh
node main.ts   # reads /input, writes /output
```

## Local verification

- Kit `grade-local` (`--driver process`): **1,000,000** on the practice set (10/10), slowest execution 15.3 s of the 60 s wall budget, L1 regrade reproduced byte for byte.
- Fresh sets drawn with the kit generator (same distribution as the finals set): 1,000,000 / 900,000 / 800,000 / 700,000 across four seeds, slowest run ~24 s.

---

<sub>Entered on [make.fun](https://make.fun/?ref=73q4gb35&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
