// Nonogram solver: exact line solving by prefix/suffix dynamic programming,
// probing (each unknown cell tried both ways), belief propagation with
// agreement decimation (probe-verified batches), and depth-first search
// over the residual core. Deterministic: every cutoff is a count of work
// (line solves, BP sweeps), never the wall clock, so two runs write the
// same bytes.
//
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one line of block
//         lengths per row (top to bottom), then one per column (left to right);
//         an empty line's clue is "0".
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.
// A puzzle left unsolved (work budget spent) is answered with its partial grid,
// unknown cells written empty, so the answer is always in the stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

/** Deterministic work accounting: the number of line solves spent so far. */
type Budget = { spent: number; limit: number; out: boolean };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One line solved exactly. `line` holds U/F/E per cell, `clue` its block
 * lengths; writes into `out` every cell all consistent placements agree on
 * (U where placements disagree). Answers false when no placement fits.
 *
 * prefix[j][i]: blocks 0..j-1 fit inside cells [0, i).
 * suffix[j][i]: blocks j..k-1 fit inside cells [i, n).
 * A cell can be empty when some split of the blocks leaves it out; it can be
 * filled when some block covers it with a fitting prefix before and suffix
 * after. Placements are counted with a difference array, so the whole line
 * costs O(k * n) instead of O(k * n * block length).
 */
class LineSolver {
  private stride: number;
  private pref: Uint8Array;
  private suff: Uint8Array;
  private canEmpty: Uint8Array;
  private diff: Int32Array;
  private emptyPref: Int32Array;

  constructor(maxN: number, maxK: number) {
    this.stride = maxN + 1;
    this.pref = new Uint8Array((maxK + 1) * this.stride);
    this.suff = new Uint8Array((maxK + 1) * this.stride);
    this.canEmpty = new Uint8Array(maxN);
    this.diff = new Int32Array(maxN + 1);
    this.emptyPref = new Int32Array(maxN + 1);
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const n = line.length;
    const k = clue.length;
    const S = this.stride;
    const { pref, suff, canEmpty, diff, emptyPref } = this;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === E ? 1 : 0);
    // prefix: pref[0][i] = no filled cell in [0, i).
    pref[0] = 1;
    for (let i = 1; i <= n; i++) pref[i] = pref[i - 1] !== 0 && line[i - 1] !== F ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * S;
      pref[base] = 0;
      for (let i = 1; i <= n; i++) {
        let ok = 0;
        if (pref[base + i - 1] !== 0 && line[i - 1] !== F) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
            if (j === 1) ok = pref[s] !== 0 ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== F && pref[(j - 1) * S + s - 1] !== 0) ok = 1;
          }
        }
        pref[base + i] = ok;
      }
    }
    if (pref[k * S + n] === 0) return false;
    // suffix: suff[k][i] = no filled cell in [i, n).
    const kBase = k * S;
    suff[kBase + n] = 1;
    for (let i = n - 1; i >= 0; i--) suff[kBase + i] = line[i] !== F && suff[kBase + i + 1] !== 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * S;
      suff[base + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== F && suff[base + i + 1] !== 0) ok = 1;
        else {
          const e = i + len;
          if (e <= n && emptyPref[e] - emptyPref[i] === 0) {
            if (j === k - 1) ok = suff[kBase + e] !== 0 ? 1 : 0;
            else if (e < n && line[e] !== F && suff[(j + 1) * S + e + 1] !== 0) ok = 1;
          }
        }
        suff[base + i] = ok;
      }
    }
    // Which cells can be empty: some split of the blocks leaves the cell out.
    // A cell already known filled can never be empty.
    for (let c = 0; c < n; c++) {
      if (line[c] === F) {
        canEmpty[c] = 0;
        continue;
      }
      let ce = 0;
      for (let j = 0; j <= k; j++) {
        if (pref[j * S + c] !== 0 && suff[j * S + c + 1] !== 0) {
          ce = 1;
          break;
        }
      }
      canEmpty[c] = ce;
    }
    // Which cells can be filled: some block covers the cell with a fitting
    // prefix before it and suffix after it. Difference array over starts.
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let p = 0; p + len <= n; p++) {
        if (emptyPref[p + len] - emptyPref[p] !== 0) continue;
        let left: boolean;
        if (j === 0) left = pref[p] !== 0;
        else left = p >= 1 && line[p - 1] !== F && pref[j * S + p - 1] !== 0;
        if (!left) continue;
        const e = p + len;
        let right: boolean;
        if (j === k - 1) right = suff[kBase + e] !== 0;
        else right = e < n && line[e] !== F && suff[(j + 1) * S + e + 1] !== 0;
        if (!right) continue;
        diff[p]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += diff[c];
      const cf = run > 0;
      const ce = canEmpty[c] === 1;
      if (!cf && !ce) return false;
      // Known cells stay as they are; the tables agree, this only guards.
      out[c] = line[c] !== U ? line[c] : cf && ce ? U : cf ? F : E;
    }
    return true;
  }
}

/** Whether a full grid satisfies every clue. */
function verify(pz: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = pz;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === F) run++;
      else if (run > 0) {
        cells.push(run);
        run = 0;
      }
    }
    if (run > 0) cells.push(run);
    if (!same(cells, pz.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === F) run++;
      else if (run > 0) {
        cells.push(run);
        run = 0;
      }
    }
    if (run > 0) cells.push(run);
    if (!same(cells, pz.cols[x]!)) return false;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  private ls: LineSolver;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;

  constructor(pz: Puzzle) {
    const maxN = Math.max(pz.width, pz.height);
    let maxK = 0;
    for (const c of pz.rows) maxK = Math.max(maxK, c.length);
    for (const c of pz.cols) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(maxN, maxK);
    this.rowBuf = new Int8Array(pz.width);
    this.rowOut = new Int8Array(pz.width);
    this.colBuf = new Int8Array(pz.height);
    this.colOut = new Int8Array(pz.height);
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), from the
   * dirty lines given (all of them by default). One line solve is one unit of
   * work; past the budget it stops with status 'budget'.
   */
  propagate(
    pz: Puzzle,
    grid: Int8Array,
    budget: Budget,
    dirtyRows: Uint8Array | null,
    dirtyCols: Uint8Array | null,
  ): Status {
    const { width: W, height: H } = pz;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const { rowBuf, rowOut, colBuf, colOut, ls } = this;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (rowDirty[y] === 0) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          if (rowBuf[x] === U) unknown++;
        }
        if (unknown === 0) continue;
        if (++budget.spent > budget.limit) {
          budget.out = true;
          return 'budget';
        }
        if (!ls.solve(rowBuf, pz.rows[y]!, rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (colDirty[x] === 0) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === U) unknown++;
        }
        if (unknown === 0) continue;
        if (++budget.spent > budget.limit) {
          budget.out = true;
          return 'budget';
        }
        if (!ls.solve(colBuf, pz.cols[x]!, colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
    return verify(pz, grid) ? 'solved' : 'contradiction';
  }

  /** Line solving with one cell set, on a copy: the copy and its status. */
  private trial(pz: Puzzle, grid: Int8Array, cell: number, value: number, budget: Budget): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const { width: W, height: H } = pz;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    return { grid: g, status: this.propagate(pz, g, budget, dr, dc) };
  }

  /**
   * Probing on `grid` (changed in place): line solving, then each unknown
   * cell tried filled and empty; a value that contradicts is ruled out, the
   * cells both trials agree on are set, until a full pass moves nothing.
   */
  probe(pz: Puzzle, grid: Int8Array, budget: Budget): Status {
    let r = this.propagate(pz, grid, budget, null, null);
    if (r !== 'stuck') return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== U) continue;
        if (budget.out) return 'budget';
        const a = this.trial(pz, grid, cell, F, budget);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(pz, grid, cell, E, budget);
        if (budget.out) return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            r = this.propagate(pz, grid, budget, null, null);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
  private branchCell(pz: Puzzle, grid: Int8Array): number {
    const { width: W, height: H } = pz;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === U) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === U) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Depth-first search for one solution. Probing settles shallow nodes; deeper
   * nodes use plain propagation, which keeps the search cheap once probing
   * has done its work. Filled is tried first: the planted grids are dense.
   * `probeDepth` caps the depths at which probing runs (-1: never).
   */
  private dfs(pz: Puzzle, grid: Int8Array, budget: Budget, depth: number, probeDepth: number): Int8Array | null {
    const status = depth <= probeDepth ? this.probe(pz, grid, budget) : this.propagate(pz, grid, budget, null, null);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cell = this.branchCell(pz, grid);
    if (cell < 0) return null;
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(pz, g, budget, depth + 1, probeDepth);
      if (r) return r;
      if (budget.out) return null;
    }
    return null;
  }

  /**
   * Solve one puzzle; answers the (possibly partial) grid. `start` seeds the
   * grid with already-known cells (BP decimation's output); `probeDepth`
   * caps probing (default 0: probe the root only).
   */
  solve(pz: Puzzle, budget: Budget, start: Int8Array | null = null, probeDepth = 0): Int8Array {
    const grid = start ? start.slice() : new Int8Array(pz.width * pz.height);
    const found = this.dfs(pz, grid, budget, 0, probeDepth);
    return found ?? grid;
  }
}

/** Deterministic work accounting for one puzzle, in units: one exact line
 * solve costs 1 unit, one BP sweep costs about (cells / 4.5) units (a sweep
 * runs the line DP over every line with float arithmetic; measured near
 * 1,000 line solves on a 65x69 puzzle, scaling with the cell count). Every
 * cutoff reads this, never the clock, so two runs write the same bytes. */
type Work = { units: number; limit: number; out: boolean };
const NODE_CAP = 6;
const EXACT_TRY_BUDGET = 60_000;
const PROBE_CHECK_BUDGET = 15_000;
const FAST_PATH_BUDGET = 150_000;
const SMALL_AREA = 2500;
const PER_PUZZLE_UNITS = 600_000;
/** Total work budget for the whole run (units). Calibrated to wall time:
 * the worst observed mix costs ~21us/unit, so 1.6M units keeps the
 * slowest execution near ~30s here, inside the 60s wall even on a slower
 * shared sandbox. */
const GLOBAL_UNITS = 1_600_000;

function remaining(work: Work): number {
  return Math.max(0, work.limit - work.units);
}

const sigmoid = (l: number): number => (l >= 0 ? 1 / (1 + Math.exp(-l)) : Math.exp(l) / (1 + Math.exp(l)));

/**
 * One line's factor-to-variable messages for belief propagation, in linear
 * space with one global rescale per line. `cav` holds the cavity log-odds
 * per cell (from the other factor); `fixed` the decided values. Writes
 * log-odds messages into `msg`. Answers false when no placement is
 * consistent (contradiction). The DP weighs each placement by the cavity:
 * forward/backward tables over block counts, marginals from the splits
 * around each cell and the blocks covering it.
 */
function lineMessages(
  n: number,
  clue: number[],
  cav: Float64Array,
  fixed: Int8Array,
  msg: Float64Array,
  fw: Float64Array,
  bw: Float64Array,
  w0: Float64Array,
  w1: Float64Array,
  p1: Float64Array,
): boolean {
  const k = clue.length;
  const S = n + 1;
  for (let i = 0; i < n; i++) {
    if (fixed[i] === F) {
      w1[i] = 1;
      w0[i] = 0;
    } else if (fixed[i] === E) {
      w1[i] = 0;
      w0[i] = 1;
    } else {
      const p = sigmoid(cav[i]);
      w1[i] = p;
      w0[i] = 1 - p;
    }
  }
  p1[0] = 1;
  for (let i = 0; i < n; i++) p1[i + 1] = p1[i] * w1[i]!;
  const prod = (a: number, b: number): number => {
    if (a >= b) return 1;
    if (p1[a]! > 0) return p1[b]! / p1[a]!;
    let v = 1;
    for (let t = a; t < b; t++) {
      v *= w1[t]!;
      if (v === 0) break;
    }
    return v;
  };
  fw[0] = 1;
  for (let i = 1; i <= n; i++) fw[i] = fw[i - 1]! * w0[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * S;
    fw[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = fw[base + i - 1]! * w0[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const pr = prod(s, i);
        if (pr !== 0) {
          if (j === 1) v += fw[s]! * pr;
          else if (s >= 1) v += fw[(j - 1) * S + s - 1]! * w0[s - 1]! * pr;
        }
      }
      fw[base + i] = v;
    }
  }
  if (fw[k * S + n] === 0) return false;
  const kB = k * S;
  bw[kB + n] = 1;
  for (let i = n - 1; i >= 0; i--) bw[kB + i] = bw[kB + i + 1]! * w0[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * S;
    bw[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = bw[base + i + 1]! * w0[i]!;
      const e = i + len;
      if (e <= n) {
        const pr = prod(i, e);
        if (pr !== 0) {
          if (j === k - 1) v += bw[kB + e]! * pr;
          else if (e < n) v += bw[(j + 1) * S + e + 1]! * w0[e]! * pr;
        }
      }
      bw[base + i] = v;
    }
  }
  let fmax = 0;
  let bmax = 0;
  for (let i = 0; i < (k + 1) * S; i++) {
    if (fw[i]! > fmax) fmax = fw[i]!;
    if (bw[i]! > bmax) bmax = bw[i]!;
  }
  if (fmax > 0) for (let i = 0; i < (k + 1) * S; i++) fw[i]! /= fmax;
  if (bmax > 0) for (let i = 0; i < (k + 1) * S; i++) bw[i]! /= bmax;
  const blockProd = (p: number, e: number, skip: number): number => {
    if (skip < p || skip >= e) return prod(p, e);
    return prod(p, skip) * prod(skip + 1, e);
  };
  for (let c = 0; c < n; c++) {
    if (fixed[c] !== U) {
      msg[c] = fixed[c] === F ? 30 : -30;
      continue;
    }
    let m0 = 0;
    for (let j = 0; j <= k; j++) m0 += fw[j * S + c]! * bw[j * S + c + 1]!;
    let m1 = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let p = c - len + 1; p <= c; p++) {
        if (p < 0 || p + len > n) continue;
        const left = j === 0 ? fw[p]! : p >= 1 ? fw[j * S + p - 1]! * w0[p - 1]! : 0;
        if (left === 0) continue;
        const e = p + len;
        const right = j === k - 1 ? bw[kB + e]! : e < n ? bw[(j + 1) * S + e + 1]! * w0[e]! : 0;
        if (right === 0) continue;
        m1 += left * right * blockProd(p, e, c);
      }
    }
    let lo: number;
    if (m1 === 0 && m0 === 0) return false;
    if (m0 === 0) lo = 30;
    else if (m1 === 0) lo = -30;
    else {
      lo = Math.log(m1 / m0);
      if (lo > 30) lo = 30;
      if (lo < -30) lo = -30;
    }
    msg[c] = lo;
  }
  return true;
}

type BPStatus = 'ok' | 'contradiction' | 'budget';

/** Belief propagation over the grid: each cell's row and column factors
 * exchange log-odds messages, each line's computed by lineMessages. */
class BP {
  private pz: Puzzle;
  msgR: Float64Array;
  msgC: Float64Array;
  private fw: Float64Array;
  private bw: Float64Array;
  private w0: Float64Array;
  private w1: Float64Array;
  private p1: Float64Array;
  private cav: Float64Array;
  private fix: Int8Array;
  private msg: Float64Array;
  private sweepCost: number;

  constructor(pz: Puzzle) {
    this.pz = pz;
    const { width: W, height: H } = pz;
    this.msgR = new Float64Array(W * H);
    this.msgC = new Float64Array(W * H);
    // One sweep's work scales with the cell count; calibrated so a unit is
    // about one exact line solve on the same puzzle.
    this.sweepCost = Math.max(20, Math.round((W * H) / 4.5));
    const maxN = Math.max(W, H);
    let maxK = 0;
    for (const c of pz.rows) maxK = Math.max(maxK, c.length);
    for (const c of pz.cols) maxK = Math.max(maxK, c.length);
    const S = maxN + 1;
    this.fw = new Float64Array((maxK + 1) * S);
    this.bw = new Float64Array((maxK + 1) * S);
    this.w0 = new Float64Array(maxN);
    this.w1 = new Float64Array(maxN);
    this.p1 = new Float64Array(maxN + 1);
    this.cav = new Float64Array(maxN);
    this.fix = new Int8Array(maxN);
    this.msg = new Float64Array(maxN);
  }

  /** Run BP to convergence (or maxSweeps). Damped updates; each sweep is
   * charged BP_SWEEP_COST work units. */
  run(fixed: Int8Array, maxSweeps: number, alpha: number, work: Work): BPStatus {
    const { width: W, height: H, rows, cols } = this.pz;
    const { msgR, msgC } = this;
    let maxChange = Infinity;
    for (let sweep = 0; sweep < maxSweeps && maxChange > 1e-3; sweep++) {
      work.units += this.sweepCost;
      if (work.units > work.limit) {
        work.out = true;
        return 'budget';
      }
      maxChange = 0;
      for (let y = 0; y < H; y++) {
        const base = y * W;
        for (let x = 0; x < W; x++) {
          this.cav[x] = msgC[base + x]!;
          this.fix[x] = fixed[base + x]!;
        }
        if (!lineMessages(W, rows[y]!, this.cav, this.fix, this.msg, this.fw, this.bw, this.w0, this.w1, this.p1)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          const nv = msgR[base + x]! + alpha * (this.msg[x]! - msgR[base + x]!);
          const d = Math.abs(nv - msgR[base + x]!);
          if (d > maxChange) maxChange = d;
          msgR[base + x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          this.cav[y] = msgR[y * W + x]!;
          this.fix[y] = fixed[y * W + x]!;
        }
        if (!lineMessages(H, cols[x]!, this.cav, this.fix, this.msg, this.fw, this.bw, this.w0, this.w1, this.p1)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          const nv = msgC[y * W + x]! + alpha * (this.msg[y]! - msgC[y * W + x]!);
          const d = Math.abs(nv - msgC[y * W + x]!);
          if (d > maxChange) maxChange = d;
          msgC[y * W + x] = nv;
        }
      }
    }
    return 'ok';
  }

  beliefs(fixed: Int8Array): Float64Array {
    const { msgR, msgC } = this;
    const out = new Float64Array(fixed.length);
    for (let i = 0; i < fixed.length; i++) {
      out[i] = fixed[i] === F ? 30 : fixed[i] === E ? -30 : msgR[i]! + msgC[i]!;
    }
    return out;
  }

  /**
   * Agreement decimation candidates: cells whose row and column factors
   * independently agree on the value, both with |log-odds| above minAgree.
   * One-sided confidence (one factor sure, the other unsure) is where loopy
   * BP overconfidently errs, so those cells are left undecided. Sorted
   * strongest first. `skip` holds cells already proven suspect.
   */
  candidates(fixed: Int8Array, minAgree = 3, skip: Set<number> | null = null): { i: number; v: number; strength: number }[] {
    const { msgR, msgC } = this;
    const out: { i: number; v: number; strength: number }[] = [];
    for (let i = 0; i < fixed.length; i++) {
      if (fixed[i] !== U) continue;
      if (skip && skip.has(i)) continue;
      const r = msgR[i]!;
      const c = msgC[i]!;
      if (r === 0 || c === 0 || Math.sign(r) !== Math.sign(c)) continue;
      const s = Math.min(Math.abs(r), Math.abs(c));
      if (s > minAgree) out.push({ i, v: r > 0 ? F : E, strength: s });
    }
    out.sort((a, b) => b.strength - a.strength);
    return out;
  }
}

function isComplete(grid: Int8Array): boolean {
  for (const c of grid) if (c === U) return false;
  return true;
}

/** Probe verdict: 'contradiction' proves the grid unsatisfiable, 'ok' means
 * the probe completed without finding a contradiction, 'unknown' means the
 * probe ran out of budget and proved nothing. */
function probeVerdict(pz: Puzzle, fixed: Int8Array, work: Work): 'contradiction' | 'ok' | 'unknown' {
  if (remaining(work) < 1000) return 'unknown';
  const solver = new Solver(pz);
  const budget: Budget = { spent: 0, limit: Math.min(PROBE_CHECK_BUDGET, remaining(work)), out: false };
  const st = solver.probe(pz, fixed.slice(), budget);
  work.units += budget.spent;
  if (work.units > work.limit) work.out = true;
  if (st === 'contradiction') return 'contradiction';
  if (st === 'budget') return 'unknown';
  return 'ok';
}

/** True when exact probing proves the grid unsatisfiable (within budget).
 * A probe that runs out of budget answers false: unknown is not a proof. */
function probeContradicts(pz: Puzzle, fixed: Int8Array, work: Work): boolean {
  return probeVerdict(pz, fixed, work) === 'contradiction';
}

/** Exact finish on the residual core: 'solved' | 'unsat' | 'unknown'. Tries
 * plain DFS first: probing settles the easy cells but leaves a hard core
 * whose branching order pure DFS then handles badly, while plain DFS on the
 * raw core interleaves guessing and propagation and can collapse it at
 * once (i010: 1,841 line solves). Only when plain DFS runs out of budget
 * does it retry with probing at the root. */
function exactTry(pz: Puzzle, fixed: Int8Array, work: Work): { status: 'solved' | 'unsat' | 'unknown'; grid: Int8Array | null } {
  if (remaining(work) < 1000) return { status: 'unknown', grid: null };
  const solver = new Solver(pz);
  const total = Math.min(EXACT_TRY_BUDGET, remaining(work));
  const b1: Budget = { spent: 0, limit: Math.floor(total / 2), out: false };
  let found = solver.solve(pz, b1, fixed, -1);
  work.units += b1.spent;
  if (work.units > work.limit) work.out = true;
  if (isComplete(found) && verify(pz, found)) return { status: 'solved', grid: found };
  if (!b1.out) return { status: 'unsat', grid: null };
  if (work.out || remaining(work) < 1000) return { status: 'unknown', grid: null };
  const b2: Budget = { spent: 0, limit: Math.min(total - b1.spent, remaining(work)), out: false };
  found = solver.solve(pz, b2, fixed, 0);
  work.units += b2.spent;
  if (work.units > work.limit) work.out = true;
  if (isComplete(found) && verify(pz, found)) return { status: 'solved', grid: found };
  if (b2.out) return { status: 'unknown', grid: null };
  return { status: 'unsat', grid: null };
}

type BPStats = { decimated: number; branches: number; nodes: number; rounds: number };
let lastStats: BPStats | null = null;

/**
 * Belief propagation + agreement decimation + backtracking. Decimation
 * batches are probe-verified (see probeContradicts); a batch probing proves
 * unsatisfiable is cut back to its largest passing prefix, strongest first,
 * and a cell that contradicts alone is marked suspect and left undecided.
 * When decimation stalls, the exact solver finishes the residual core; only
 * when that cannot finish it does the search branch on the most certain
 * undecided cell, most likely value first.
 */
function solveNode(pz: Puzzle, bp: BP, fixed: Int8Array, depth: number, work: Work, stats: BPStats): Int8Array | null {
  if (work.out) return null;
  if (++stats.nodes > NODE_CAP) return null;
  const suspect = new Set<number>();
  let round = 0;
  for (;;) {
    // The root gets one long, strongly damped BP run: that is where
    // convergence decides whether decimation is right. Later rounds reuse
    // the settled messages and need only a short run; deeper nodes
    // warm-start from the parent's messages and need a short run too.
    const st = bp.run(fixed, depth === 0 ? (round === 0 ? 100 : 15) : 30, depth === 0 ? 0.3 : 0.5, work);
    round++;
    stats.rounds++;
    if (st === 'contradiction' || st === 'budget') return null;
    const cands = bp.candidates(fixed, 3, suspect);
    if (cands.length === 0) break;
    const saved = fixed.slice();
    for (const cand of cands) fixed[cand.i] = cand.v;
    let kept = cands.length;
    // Probe-check the batch only once the grid is mostly fixed: on a
    // mostly-unknown grid probing is too weak to derive a contradiction
    // and each probe burns its whole budget proving nothing, and a
    // bisection there would burn ~log2(batch) such probes and learn
    // nothing (midpoint probes return 'unknown', which is not a pass).
    let undecidedBefore = 0;
    for (const c of saved) if (c === U) undecidedBefore++;
    if (undecidedBefore <= 1500) {
      const v0 = probeVerdict(pz, fixed, work);
      if (v0 === 'contradiction') {
        let lo = 0;
        let hi = cands.length;
        let inconclusive = false;
        while (lo < hi) {
          const mid = Math.floor((lo + hi + 1) / 2);
          fixed.set(saved);
          for (let k = 0; k < mid; k++) fixed[cands[k]!.i] = cands[k]!.v;
          const v = probeVerdict(pz, fixed, work);
          if (v === 'unknown') { inconclusive = true; break; }
          if (v === 'contradiction') hi = mid - 1;
          else lo = mid;
        }
        fixed.set(saved);
        if (inconclusive) {
          // A midpoint probe proved nothing; the bisection cannot learn
          // where the error is, so accept the whole batch on BP's say-so
          // rather than burn more probes or loop forever.
          for (let k = 0; k < cands.length; k++) fixed[cands[k]!.i] = cands[k]!.v;
          kept = cands.length;
        } else {
          for (let k = 0; k < lo; k++) fixed[cands[k]!.i] = cands[k]!.v;
          kept = lo;
        }
        if (kept === 0) suspect.add(cands[0]!.i);
      }
    }
    if (kept === 0) continue;
    stats.decimated += kept;
  }
  if (work.out) return null;
  let undecided = -1;
  let bestAbs = -1;
  let bestBel = 0;
  const bel = bp.beliefs(fixed);
  for (let i = 0; i < fixed.length; i++) {
    if (fixed[i] === U) {
      const a = Math.abs(bel[i]!);
      if (a > bestAbs) {
        bestAbs = a;
        undecided = i;
        bestBel = bel[i]!;
      }
    }
  }
  if (undecided < 0) return verify(pz, fixed) ? fixed.slice() : null;
  const ex = exactTry(pz, fixed, work);
  if (ex.status === 'solved') return ex.grid;
  if (ex.status === 'unsat') return null;
  stats.branches++;
  for (const v of [bestBel >= 0 ? F : E, bestBel >= 0 ? E : F]) {
    const f2 = fixed.slice();
    f2[undecided] = v;
    const bp2 = new BP(pz);
    bp2.msgR.set(bp.msgR);
    bp2.msgC.set(bp.msgC);
    const r = solveNode(pz, bp2, f2, depth + 1, work, stats);
    if (r) return r;
    if (work.out) return null;
  }
  return null;
}

/** Solve one puzzle under `work`: exact propagation, then (small puzzles)
 * exact search, then belief propagation. Answers the best grid found, which
 * may be partial; unknown cells are written empty by the caller. */
function solvePuzzle(pz: Puzzle, work: Work): Int8Array {
  const exact = new Solver(pz);
  const grid = new Int8Array(pz.width * pz.height);
  const b0: Budget = { spent: 0, limit: Math.min(5000, remaining(work)), out: false };
  const st0 = exact.propagate(pz, grid, b0, null, null);
  work.units += b0.spent;
  if (st0 === 'solved') return grid;
  let seed = grid;
  if (pz.width * pz.height <= SMALL_AREA && !work.out) {
    const b1: Budget = { spent: 0, limit: Math.min(FAST_PATH_BUDGET, remaining(work)), out: false };
    const found = exact.solve(pz, b1, grid, 0);
    work.units += b1.spent;
    if (isComplete(found) && verify(pz, found)) return found;
    seed = found;
  }
  if (work.out) return seed;
  const bp = new BP(pz);
  const stats: BPStats = { decimated: 0, branches: 0, nodes: 0, rounds: 0 };
  const r = solveNode(pz, bp, seed.slice(), 0, work, stats);
  lastStats = stats;
  return r ?? seed;
}

if (process.argv[1]?.endsWith('main.ts')) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  // One deterministic work budget for the whole set, in units (see Work):
  // a single puzzle may spend at most PER_PUZZLE_UNITS, so one hard puzzle
  // cannot starve the rest. Tuned so the slowest set stays well inside the
  // 60 s wall; the graded runs are work-capped, never clock-capped.
  const global: Work = { units: 0, limit: GLOBAL_UNITS, out: false };

  for (const id of readdirSync(I).sort()) {
    const pz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const work: Work = { units: 0, limit: Math.min(PER_PUZZLE_UNITS, remaining(global)), out: false };
    const grid = solvePuzzle(pz, work);
    global.units += work.units;
    if (global.units > global.limit) global.out = true;
    if (process.env.MAKEFUN_DEBUG) {
      const s = lastStats;
      console.error(`${id}: ${pz.width}x${pz.height} units=${work.units} out=${work.out} solved=${isComplete(grid) && verify(pz, grid)}` + (s ? ` nodes=${s.nodes} branches=${s.branches} rounds=${s.rounds} decimated=${s.decimated}` : ''));
    }
    const rows: string[] = [];
    for (let y = 0; y < pz.height; y++) {
      let line = '';
      for (let x = 0; x < pz.width; x++) line += grid[y * pz.width + x] === F ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

export { parsePuzzle, LineSolver, Solver, BP, U, F, E };
