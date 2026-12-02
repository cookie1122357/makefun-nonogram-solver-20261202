// Nonogram solver: exact line DP to a fixed point, full probing, lookahead
// branching, then depth-first search. Deterministic: no clock, no randomness,
// no environment reads except the input/output directories (same as the kit
// starter). Work is budgeted by line solves, never by wall time, so two runs
// are byte-identical.
//
// Cell values: 0 = unknown, 1 = filled ('#'), 2 = empty ('.').
//
// Why this shape: on random ~50%-density puzzles line solving alone stalls
// almost immediately on the 60-70 boards, and single-cell probes almost
// never contradict there. What works is: (a) seeded propagation, so a trial
// that changes one cell only re-solves the lines it can touch; (b) full
// probing at the root, which collapses the 40-50 boards (a probe pass there
// settles all but a couple dozen cells); (c) lookahead branching deeper,
// trying a few candidate cells both ways and branching on the one whose
// trials force the most.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const BLACK = 1;
const WHITE = 2;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budget across the whole 10-puzzle set, in line solves.
// Tuned empirically on the practice set; see STATUS.md.
const TOTAL_WORK_BUDGET = 700000;
// No single puzzle may take more than this share of the total budget.
const MAX_SINGLE_SHARE = 0.5;
// Work a root probe may spend on one puzzle (a full probe pass on a 60-70
// board costs ~40k; the 40-50 boards collapse for ~75k).
const PROBE_WORK_CAP = 300000;
const PROBE_MAX_PASSES = 20;
// Candidate cells tried both ways at each search node before branching.
const LOOKAHEAD_CANDIDATES = 6;

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const head = (lines[0] ?? '').trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const readClue = (s: string): number[] => {
    const t = (s ?? '0').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(readClue(lines[1 + y] ?? '0'));
  for (let x = 0; x < w; x++) cols.push(readClue(lines[1 + h + x] ?? '0'));
  return { id, w, h, rows, cols };
}

/**
 * Exact line solver with reusable scratch. solve() derives every cell that
 * all placements of the clue agree on (forward/backward DP over block
 * boundaries), or reports a contradiction. countPlacements() counts the
 * feasible placements of a line, capped.
 */
class LineSolver {
  fwd: Int32Array;
  bwd: Int32Array;
  preB: Int32Array;
  preW: Int32Array;
  fillMark: Int32Array;
  canWhite: Uint8Array;

  constructor(maxL: number, maxK: number) {
    const n = (maxK + 1) * (maxL + 1);
    this.fwd = new Int32Array(n);
    this.bwd = new Int32Array(n);
    this.preB = new Int32Array(maxL + 1);
    this.preW = new Int32Array(maxL + 1);
    this.fillMark = new Int32Array(maxL + 1);
    this.canWhite = new Uint8Array(maxL);
  }

  private prefix(cells: Uint8Array, L: number): void {
    const preB = this.preB;
    const preW = this.preW;
    preB[0] = 0;
    preW[0] = 0;
    for (let i = 0; i < L; i++) {
      preB[i + 1] = preB[i] + (cells[i] === BLACK ? 1 : 0);
      preW[i + 1] = preW[i] + (cells[i] === WHITE ? 1 : 0);
    }
  }

  /** Derive forced cells of `cells` (length L) under `clue` into `out`. False on contradiction. */
  solve(cells: Uint8Array, L: number, clue: number[], out: Uint8Array): boolean {
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // Scratch is reused across calls: clear it, since edge entries
    // (fwd[j][0], bwd[j][L]) are read but never written below.
    fwd.fill(0);
    bwd.fill(0);
    this.prefix(cells, L);
    const preB = this.preB;
    const preW = this.preW;
    // fwd[j][i]: blocks 0..j-1 fit in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = preB[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (cells[i - 1] !== BLACK && fwd[base + i - 1] === 1) {
          ok = 1;
        } else {
          const s = i - len;
          if (s >= 0 && preW[i] - preW[s] === 0) {
            if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
            else if (s >= 1 && cells[s - 1] !== BLACK && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W1 + i] = preB[L] - preB[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W1;
      const next = (j + 1) * W1;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (cells[i] !== BLACK && bwd[base + i + 1] === 1) {
          ok = 1;
        } else {
          const e = i + len;
          if (e <= L && preW[e] - preW[i] === 0) {
            if (j === k - 1) ok = bwd[k * W1 + e] === 1 ? 1 : 0;
            else if (e < L && cells[e] !== BLACK && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // canWhite[c]: some split of the blocks leaves cell c empty.
    for (let c = 0; c < L; c++) {
      let cw = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) {
          cw = 1;
          break;
        }
      }
      this.canWhite[c] = cw;
    }
    // canBlack via a difference array over every feasible block placement.
    this.fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (preW[s + len] - preW[s] !== 0) continue;
        let left: number;
        if (j === 0) left = fwd[s];
        else left = s >= 1 && cells[s - 1] !== BLACK ? fwd[j * W1 + s - 1] : 0;
        if (left !== 1) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = bwd[k * W1 + e];
        else right = e < L && cells[e] !== BLACK ? bwd[(j + 1) * W1 + e + 1] : 0;
        if (right !== 1) continue;
        this.fillMark[s]++;
        this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c];
      const cb = run > 0;
      const cw = this.canWhite[c] === 1;
      if (!cb && !cw) return false;
      if (cells[c] === BLACK && !cb) return false;
      if (cells[c] === WHITE && !cw) return false;
      out[c] = cells[c] !== UNKNOWN ? cells[c] : cb && cw ? UNKNOWN : cb ? BLACK : WHITE;
    }
    return true;
  }

  /** Number of feasible placements of the clue on this line, capped at cap+1. */
  countPlacements(cells: Uint8Array, L: number, clue: number[], cap: number): number {
    const k = clue.length;
    const W1 = L + 1;
    const f = this.fwd;
    f.fill(0);
    this.prefix(cells, L);
    const preB = this.preB;
    const preW = this.preW;
    const LIM = cap + 1;
    for (let i = 0; i <= L; i++) f[i] = preB[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      f[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (cells[i - 1] !== BLACK) v = f[base + i - 1];
        const s = i - len;
        if (s >= 0 && preW[i] - preW[s] === 0) {
          let add = 0;
          if (j === 1) add = f[s];
          else if (s >= 1 && cells[s - 1] !== BLACK) add = f[prev + s - 1];
          v += add;
          if (v > LIM) v = LIM;
        }
        f[base + i] = v;
      }
    }
    return f[k * W1 + L];
  }
}

type PropStatus = 'solved' | 'stuck' | 'contradiction';

class PuzzleSolver {
  puzzle: Puzzle;
  ls: LineSolver;
  grid: Uint8Array;
  work = 0;
  nodes = 0;
  probes = 0;
  workBudget = 0;
  aborted = false;
  solved = false;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  private buf: Uint8Array;
  private out: Uint8Array;

  constructor(puzzle: Puzzle) {
    this.puzzle = puzzle;
    const maxL = Math.max(puzzle.w, puzzle.h);
    let maxK = 0;
    for (const c of puzzle.rows) maxK = Math.max(maxK, c.length);
    for (const c of puzzle.cols) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(maxL, maxK);
    this.grid = new Uint8Array(puzzle.w * puzzle.h);
    this.rowDirty = new Uint8Array(puzzle.h);
    this.colDirty = new Uint8Array(puzzle.w);
    this.buf = new Uint8Array(maxL);
    this.out = new Uint8Array(maxL);
  }

  /**
   * Line-solve to a fixed point. Mutates `grid`. With no seed every line
   * starts dirty; with a seed (the row/col of one changed cell) only those
   * two lines do, so a trial costs ~2 line solves when nothing cascades.
   */
  propagate(grid: Uint8Array, seedRow = -1, seedCol = -1): PropStatus {
    const { w, h, rows, cols } = this.puzzle;
    const ls = this.ls;
    const buf = this.buf;
    const out = this.out;
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
    if (seedRow < 0) {
      this.rowDirty.fill(1);
      this.colDirty.fill(1);
    } else {
      this.rowDirty[seedRow] = 1;
      this.colDirty[seedCol] = 1;
    }
    for (;;) {
      let changed = false;
      for (let y = 0; y < h; y++) {
        if (this.rowDirty[y] !== 1) continue;
        this.rowDirty[y] = 0;
        const base = y * w;
        let unknown = 0;
        for (let x = 0; x < w; x++) {
          buf[x] = grid[base + x];
          if (buf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work++;
        if (!ls.solve(buf, w, rows[y], out)) return 'contradiction';
        for (let x = 0; x < w; x++) {
          if (out[x] !== buf[x] && out[x] !== UNKNOWN) {
            grid[base + x] = out[x];
            this.colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < w; x++) {
        if (this.colDirty[x] !== 1) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < h; y++) {
          buf[y] = grid[y * w + x];
          if (buf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work++;
        if (!ls.solve(buf, h, cols[x], out)) return 'contradiction';
        for (let y = 0; y < h; y++) {
          if (out[y] !== buf[y] && out[y] !== UNKNOWN) {
            grid[y * w + x] = out[y];
            this.rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  private verify(grid: Uint8Array): boolean {
    const { w, h, rows, cols } = this.puzzle;
    for (let y = 0; y < h; y++) {
      if (!this.lineMatches(grid, y * w, 1, w, rows[y])) return false;
    }
    for (let x = 0; x < w; x++) {
      if (!this.lineMatches(grid, x, w, h, cols[x])) return false;
    }
    return true;
  }

  private lineMatches(grid: Uint8Array, start: number, step: number, L: number, clue: number[]): boolean {
    let j = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      if (grid[start + i * step] === BLACK) {
        run++;
      } else if (run > 0) {
        if (j >= clue.length || clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  }

  /** One trial: copy, set one cell, seeded propagation. Returns the trial grid and its status. */
  private trial(grid: Uint8Array, cell: number, value: number): { status: PropStatus; grid: Uint8Array } {
    const { w } = this.puzzle;
    const t = grid.slice();
    t[cell] = value;
    const st = this.propagate(t, (cell / w) | 0, cell % w);
    return { status: st, grid: t };
  }

  private countUnknown(grid: Uint8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /**
   * Full probing: every unknown cell tried both ways (seeded trials). A
   * value that contradicts commits the other value, importing the whole
   * propagated trial grid; cells both trials agree on are set. Repeats
   * while a pass moves something. Returns 'abort' past the probe work cap.
   */
  private probeFull(grid: Uint8Array): PropStatus | 'abort' {
    const startWork = this.work;
    // Probing never spends more than its own cap or the puzzle's budget.
    const probeCap = Math.min(PROBE_WORK_CAP, Math.max(0, this.workBudget - startWork));
    let st = this.propagate(grid);
    if (st !== 'stuck') return st;
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.work - startWork > probeCap) return 'abort';
        if (grid[cell] !== UNKNOWN) continue;
        this.probes++;
        const a = this.trial(grid, cell, BLACK);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        this.probes++;
        const b = this.trial(grid, cell, WHITE);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            st = this.propagate(grid);
            if (st !== 'stuck') return st;
          }
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  /**
   * The most constrained line: fewest unknown cells, then fewest feasible
   * placements (capped). Returns its undecided flat cell indices.
   */
  private constrainedLineCells(grid: Uint8Array): number[] {
    const { w, h, rows, cols } = this.puzzle;
    const ls = this.ls;
    const buf = this.buf;
    let bestUnknown = 1e9;
    for (let y = 0; y < h; y++) {
      let n = 0;
      const base = y * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) bestUnknown = n;
    }
    for (let x = 0; x < w; x++) {
      let n = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) bestUnknown = n;
    }
    if (bestUnknown === 1e9) return [];
    let bestIsRow = true;
    let bestIndex = -1;
    let bestPlacements = 1e9;
    const consider = (isRow: boolean, index: number, L: number, clue: number[], get: (i: number) => number): void => {
      let n = 0;
      for (let i = 0; i < L; i++) if (get(i) === UNKNOWN) n++;
      if (n === 0 || n > bestUnknown + 1) return;
      for (let i = 0; i < L; i++) buf[i] = get(i);
      this.work++;
      const c = ls.countPlacements(buf, L, clue, 8);
      if (c < bestPlacements) {
        bestPlacements = c;
        bestIsRow = isRow;
        bestIndex = index;
      }
    };
    for (let y = 0; y < h; y++) consider(true, y, w, rows[y], (i) => grid[y * w + i]);
    for (let x = 0; x < w; x++) consider(false, x, h, cols[x], (i) => grid[i * w + x]);
    if (bestIndex < 0) return [];
    const cells: number[] = [];
    if (bestIsRow) {
      for (let x = 0; x < w; x++) if (grid[bestIndex * w + x] === UNKNOWN) cells.push(bestIndex * w + x);
    } else {
      for (let y = 0; y < h; y++) if (grid[y * w + bestIndex] === UNKNOWN) cells.push(y * w + bestIndex);
    }
    return cells;
  }

  /**
   * Lookahead: try the first few undecided cells of the most constrained
   * line both ways with seeded trials. A contradiction commits the opposite
   * value. Otherwise returns the cell whose trials forced the most (the
   * minimum over the two values), and the value to try first.
   */
  private lookahead(
    grid: Uint8Array,
  ): { status: 'branch'; cell: number; first: number } | { status: PropStatus | 'abort' | 'committed' | 'none' } {
    const cells = this.constrainedLineCells(grid);
    if (cells.length === 0) return { status: 'none' };
    const base = this.countUnknown(grid);
    let bestCell = -1;
    let bestFirst = BLACK;
    let bestScore = -1;
    const tried = cells.slice(0, LOOKAHEAD_CANDIDATES);
    for (const cell of tried) {
      if (this.work > this.workBudget) return { status: 'abort' };
      let forcedBlack = -1;
      let forcedWhite = -1;
      let trialBlack: Uint8Array | null = null;
      let trialWhite: Uint8Array | null = null;
      for (const v of [BLACK, WHITE]) {
        this.probes++;
        const t = this.trial(grid, cell, v);
        if (t.status === 'solved') {
          grid.set(t.grid);
          return { status: 'solved' };
        }
        if (t.status === 'contradiction') {
          grid[cell] = v === BLACK ? WHITE : BLACK;
          return { status: 'committed' };
        }
        const forced = base - this.countUnknown(t.grid);
        if (v === BLACK) {
          forcedBlack = forced;
          trialBlack = t.grid;
        } else {
          forcedWhite = forced;
          trialWhite = t.grid;
        }
      }
      // Agreement: cells both trials set the same way are forced.
      if (trialBlack !== null && trialWhite !== null) {
        let agreed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trialBlack[i] !== UNKNOWN && trialBlack[i] === trialWhite[i]) {
            grid[i] = trialBlack[i];
            agreed = true;
          }
        }
        if (agreed) return { status: 'committed' };
      }
      const score = Math.min(forcedBlack, forcedWhite);
      if (score > bestScore) {
        bestScore = score;
        bestCell = cell;
        // Try first the value whose trial forced more cells.
        bestFirst = forcedBlack >= forcedWhite ? BLACK : WHITE;
      }
    }
    if (bestCell < 0) return { status: 'none' };
    return { status: 'branch', cell: bestCell, first: bestFirst };
  }

  /** Depth-first search. Returns 'solved' / 'contradiction' / 'abort'. */
  private visit(grid: Uint8Array, depth: number): PropStatus | 'abort' {
    this.nodes++;
    if (this.work > this.workBudget) return 'abort';
    let st = this.propagate(grid);
    if (st !== 'stuck') return st;
    if (depth === 0) {
      const pr = this.probeFull(grid);
      if (pr === 'abort') {
        // Probing ran past its cap: fall through to search with what it settled.
        if (this.work > this.workBudget) return 'abort';
        st = this.propagate(grid);
        if (st !== 'stuck') return st;
      } else if (pr !== 'stuck') {
        return pr;
      }
    }
    for (;;) {
      const la = this.lookahead(grid);
      if (la.status === 'committed') {
        st = this.propagate(grid);
        if (st !== 'stuck') return st;
        continue;
      }
      if (la.status === 'branch') {
        const other = la.first === BLACK ? WHITE : BLACK;
        for (const v of [la.first, other]) {
          const child = grid.slice();
          child[la.cell] = v;
          const r = this.visit(child, depth + 1);
          if (r === 'solved') {
            grid.set(child);
            return 'solved';
          }
          if (r === 'abort') return 'abort';
        }
        return 'contradiction';
      }
      if (la.status === 'solved' || la.status === 'contradiction' || la.status === 'abort') return la.status;
      return 'contradiction';
    }
  }

  /** Solve with a work budget (line solves). Returns true when solved. */
  run(workBudget: number): boolean {
    this.workBudget = workBudget;
    this.work = 0;
    this.nodes = 0;
    this.probes = 0;
    this.aborted = false;
    const r = this.visit(this.grid, 0);
    if (r === 'abort') this.aborted = true;
    this.solved = r === 'solved';
    return this.solved;
  }
}

function gridText(puzzle: Puzzle, grid: Uint8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puzzle.h; y++) {
    let row = '';
    for (let x = 0; x < puzzle.w; x++) {
      row += grid[y * puzzle.w + x] === BLACK ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  const puzzles = ids.map((id) => parsePuzzle(id, readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')));
  // Smallest first, so unspent budget banks to the big puzzles.
  puzzles.sort((a, b) => a.w * a.h - b.w * b.h || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  let remainingBudget = TOTAL_WORK_BUDGET;
  for (const p of puzzles) {
    // Each puzzle may take up to 30% of the remaining budget (capped at half
    // the total), so a medium puzzle is never starved by the big ones that
    // come after it; unspent budget banks forward.
    const cap = Math.min(Math.floor(remainingBudget * 0.3), Math.floor(TOTAL_WORK_BUDGET * MAX_SINGLE_SHARE));
    const solver = new PuzzleSolver(p);
    const solved = solver.run(cap);
    remainingBudget -= solver.work;
    mkdirSync(join(OUTPUT, p.id), { recursive: true });
    writeFileSync(join(OUTPUT, p.id, 'solution.txt'), gridText(p, solver.grid));
    console.error(
      `${p.id} ${p.w}x${p.h} ${solved ? 'solved' : solver.aborted ? 'ABORTED-budget' : 'UNSOLVED'} ` +
        `work=${solver.work} nodes=${solver.nodes} probes=${solver.probes} cap=${cap}`,
    );
  }
}

main();
