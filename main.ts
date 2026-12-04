// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers ten puzzles in a single run inside a 60 s wall
// budget. Method, in order of strength:
//   1. exact line solving (forward/backward DP over block placements) to
//      a fixed point over rows and columns;
//   2. failed-literal probing: every unknown cell tried both ways, a value
//      that contradicts is ruled out, agreements of both trials are kept;
//   3. depth-first search branching on the placements of the most
//      constrained line (falling back to a single cell when a line has too
//      many placements), with line solving after every guess.
// Every budget is counted in work (line solves / search nodes), never in
// wall-clock time, and every choice order is fixed, so two runs write the
// same bytes. A puzzle that resists the search still gets a well-formed
// grid written out (unknowns as '.'), so no instance is ever unanswered.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): Clue => {
    const t = (s ?? '').trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/**
 * Exact line solver, with reusable scratch buffers. Given one line (cells
 * 0 unknown / 1 filled / 2 empty) and its clue, writes into `out` the
 * cells every completion consistent with the clue agrees on, leaving the
 * rest unknown. Answers false when no completion exists at all.
 *
 * Two tables drive it: pref[b][i] says the first b blocks fit inside the
 * first i cells, suff[b][i] says blocks b..k-1 fit from cell i onward.
 * A cell can be empty when some split of the blocks fits around it, and
 * can be filled when some block placement covers it; both are read off
 * the tables, so no placement is ever enumerated here.
 */
class LineWorker {
  private pref: Uint8Array;
  private suff: Uint8Array;
  private emptyPref: Int32Array;
  private filledPref: Int32Array;
  private diff: Int32Array;
  private canEmpty: Uint8Array;

  constructor(maxLen: number) {
    const kMax = Math.ceil(maxLen / 2) + 1;
    const stride = maxLen + 1;
    this.pref = new Uint8Array((kMax + 1) * stride);
    this.suff = new Uint8Array((kMax + 1) * stride);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.diff = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
  }

  solve(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { pref, suff, emptyPref, filledPref } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledPref[b] - filledPref[a] === 0;

    // pref[0][i]: no filled cell in the first i cells.
    for (let i = 0; i <= L; i++) pref[i] = noFilled(0, i) ? 1 : 0;
    for (let b = 1; b <= k; b++) {
      const len = clue[b - 1]!;
      const row = b * W1;
      const prev = (b - 1) * W1;
      pref[row] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = line[i - 1] !== FILLED && pref[row + i - 1] === 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (s === 0) ok = b === 1;
            else if (line[s - 1] !== FILLED && pref[prev + s - 1] === 1) ok = true;
          }
        }
        pref[row + i] = ok ? 1 : 0;
      }
    }
    if (pref[k * W1 + L] !== 1) return false;

    // suff[k][i]: no filled cell from i onward.
    for (let i = 0; i <= L; i++) suff[k * W1 + i] = noFilled(i, L) ? 1 : 0;
    for (let b = k - 1; b >= 0; b--) {
      const len = clue[b]!;
      const row = b * W1;
      const next = (b + 1) * W1;
      suff[row + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && suff[row + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (e === L) ok = b === k - 1;
            else if (line[e] !== FILLED && suff[next + e + 1] === 1) ok = true;
          }
        }
        suff[row + i] = ok ? 1 : 0;
      }
    }

    // A cell can be empty when some block split fits around it.
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let b = 0; b <= k; b++) {
        if (pref[b * W1 + c] === 1 && suff[b * W1 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      this.canEmpty[c] = e;
    }
    // A cell can be filled when some block placement covers it. Valid
    // starts are collected first, then painted with a difference array.
    this.diff.fill(0, 0, L + 1);
    for (let b = 0; b < k; b++) {
      const len = clue[b]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const leftOk = s === 0 ? b === 0 : line[s - 1] !== FILLED && pref[b * W1 + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + len;
        const rightOk = e === L ? b === k - 1 : line[e] !== FILLED && suff[(b + 1) * W1 + e + 1] === 1;
        if (!rightOk) continue;
        this.diff[s]++;
        this.diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.diff[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = line[c] !== UNKNOWN ? line[c] : f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

/** The clues of one line of a solved grid (filled runs, in order). */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: Clue): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Whether a fully assigned line matches its clue exactly (no DP). */
function lineMatches(line: Int8Array, clue: Clue): boolean {
  let b = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return false;
      b++;
      run = 0;
    }
  }
  if (run > 0) {
    if (b >= clue.length || clue[b] !== run) return false;
    b++;
  }
  return b === clue.length;
}

type Status = 'solved' | 'stuck' | 'contradiction';

/**
 * Tuning for the light probe that runs at every search node (see dfs):
 * it only runs once the grid is this determined, tries at most this many
 * of the most constrained cells, and may spend at most this many extra
 * line solves at one node. Calibrated on the practice set: the 44x43
 * puzzle reaches the search with ~800 unknowns and the node probe is
 * what cracks it, while the loose 60-70 puzzles sit near 4,400 unknowns
 * where probing never contradicts and only burns wall budget.
 */
const NODE_PROBE_UNKNOWN_LIMIT = 1800;
const NODE_PROBE_MAX_CELLS = 150;
const NODE_PROBE_WORK_ALLOWANCE = 4000;

/**
 * The solver for one puzzle. Holds the grid and reusable line buffers;
 * `work` counts every line solve, which is the deterministic budget
 * currency (never wall-clock time).
 */
class Solver {
  readonly puzzle: Puzzle;
  readonly W: number;
  readonly H: number;
  grid: Int8Array;
  work = 0;
  private worker: LineWorker;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;

  constructor(puzzle: Puzzle) {
    this.puzzle = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.grid = new Int8Array(this.W * this.H);
    this.worker = new LineWorker(Math.max(this.W, this.H));
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  /** Whether a fully assigned grid satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!sameClue(lineClue(col), cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point. Only lines flagged dirty are solved;
   * a line that gains a cell flags the crossing lines dirty. Stops early
   * on contradiction or when the work budget is spent (reported as stuck).
   */
  propagate(grid: Int8Array, budget: number, rowDirty?: Uint8Array, colDirty?: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const rd = rowDirty ?? new Uint8Array(H).fill(1);
    const cd = colDirty ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        // A fully known line is never re-solved, but it must still match
        // its clue: a branch can complete a line wrongly, and catching
        // that here prunes the search instead of hiding it till the end.
        if (unknown === 0) {
          if (!lineMatches(this.rowBuf, rows[y]!)) return 'contradiction';
          continue;
        }
        if (++this.work > budget) return 'stuck';
        if (!this.worker.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            cd[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineMatches(this.colBuf, cols[x]!)) return 'contradiction';
          continue;
        }
        if (++this.work > budget) return 'stuck';
        if (!this.worker.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rd[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /**
   * Failed-literal probing. Each unknown cell is tried filled and empty
   * on a copy; a value that contradicts is ruled out, and the cells both
   * trials agree on are kept. Passes repeat while anything moves, within
   * the work budget. Cells are tried most-constrained first: fewest
   * unknowns in their row plus column.
   *
   * Options tune it for its two uses: the root probe before the search
   * (many cells, several passes, agreements kept across the whole grid)
   * and the light probe inside the search (few cells, one pass, only the
   * tried cell's row and column, no fresh full propagation first since
   * the node is already at a fixed point).
   */
  probe(
    grid: Int8Array,
    budget: number,
    opts: { maxCells?: number; maxPasses?: number; fullIntersect?: boolean; skipInitial?: boolean } = {},
  ): Status {
    const { width: W, height: H } = this.puzzle;
    const maxCells = opts.maxCells ?? 600;
    const maxPasses = opts.maxPasses ?? 3;
    const fullIntersect = opts.fullIntersect ?? false;
    if (!opts.skipInitial) {
      const st = this.propagate(grid, budget);
      if (st !== 'stuck') return st;
    }
    // At most a few passes, and only the most constrained cells a pass:
    // probing every unknown cell of a 60x70 puzzle would cost more than
    // the whole set's wall budget allows.
    for (let pass = 0; pass < maxPasses; pass++) {
      // Rank unknown cells by how constrained their crossing lines are.
      const rowUnk = new Int32Array(H);
      const colUnk = new Int32Array(W);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
          rowUnk[y]++;
          colUnk[x]++;
        }
      const cells: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      cells.sort((a, b) => {
        const sa = rowUnk[(a / W) | 0]! + colUnk[a % W]!;
        const sb = rowUnk[(b / W) | 0]! + colUnk[b % W]!;
        return sa - sb || a - b;
      });
      let moved = false;
      const passRd = new Uint8Array(H);
      const passCd = new Uint8Array(W);
      for (const cell of cells.slice(0, maxCells)) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= budget) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        const trials: { grid: Int8Array; status: Status }[] = [];
        for (const v of [FILLED, EMPTY] as const) {
          const g = grid.slice();
          g[cell] = v;
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          rd[y] = 1;
          cd[x] = 1;
          trials.push({ grid: g, status: this.propagate(g, budget, rd, cd) });
          if (this.work >= budget) return 'stuck';
        }
        const [a, b] = trials as [{ grid: Int8Array; status: Status }, { grid: Int8Array; status: Status }];
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction') {
          grid[cell] = EMPTY;
          passRd[y] = 1;
          passCd[x] = 1;
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          rd[y] = 1;
          cd[x] = 1;
          const r = this.propagate(grid, budget, rd, cd);
          if (r !== 'stuck') return r;
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          grid[cell] = FILLED;
          passRd[y] = 1;
          passCd[x] = 1;
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          rd[y] = 1;
          cd[x] = 1;
          const r = this.propagate(grid, budget, rd, cd);
          if (r !== 'stuck') return r;
          moved = true;
          continue;
        }
        // Both trials live: keep what they agree on. The tried cell's
        // row and column always; the whole grid when asked (the root
        // probe), since a trial can settle a cell far from the probe.
        let agreed = false;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[y] = 1;
        cd[x] = 1;
        for (let xx = 0; xx < W; xx++) {
          const i = y * W + xx;
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            cd[xx] = 1;
            passCd[xx] = 1;
            agreed = true;
          }
        }
        for (let yy = 0; yy < H; yy++) {
          const i = yy * W + x;
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            rd[yy] = 1;
            passRd[yy] = 1;
            agreed = true;
          }
        }
        if (fullIntersect) {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              rd[(i / W) | 0] = 1;
              cd[i % W] = 1;
              passRd[(i / W) | 0] = 1;
              passCd[i % W] = 1;
              agreed = true;
            }
          }
        }
        if (agreed) {
          const r = this.propagate(grid, budget, rd, cd);
          if (r !== 'stuck') return r;
          moved = true;
        }
      }
      if (!moved) break;
      const st = this.propagate(grid, budget, passRd, passCd);
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  /**
   * Every full assignment of one line consistent with its clue and its
   * known cells, up to `cap` of them; null when there are more than cap.
   * Recursive placement of blocks left to right, pruned by known cells.
   */
  placements(line: Int8Array, clue: Clue, cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L);
    const rec = (b: number, pos: number): boolean => {
      if (out.length > cap) return false;
      if (b === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
        for (let i = pos; i < L; i++) cur[i] = EMPTY;
        out.push(cur.slice());
        return out.length <= cap;
      }
      if (b > 0 && line[pos - 1] === FILLED) return true; // separator blocked
      const len = clue[b]!;
      for (let s = pos; s + len <= L; s++) {
        let blocked = false;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) {
          blocked = true;
          break;
        }
        if (blocked) break; // a filled cell before s can never be emptied
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) {
          blocked = true;
          break;
        }
        if (blocked) continue;
        for (let i = pos; i < s; i++) cur[i] = EMPTY;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        if (s + len < L) cur[s + len] = EMPTY;
        if (!rec(b + 1, s + len + 1)) return false;
      }
      return true;
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  /**
   * Depth-first search. At each node, propagate, then branch on the
   * line (row or column) with the fewest unknown cells: if it has few
   * enough placements, try each placement in turn; otherwise try the
   * line's first unknown cell filled, then empty. Node budget is counted
   * in visited nodes, so the search is fully deterministic.
   */
  dfs(start: Int8Array, nodeBudget: number, lineBudget: number): Int8Array | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    let nodes = 0;
    let exhausted = false;
    let solution: Int8Array | null = null;
    const visit = (grid: Int8Array, depth: number, rd: Uint8Array, cd: Uint8Array): boolean => {
      if (solution || exhausted) return false;
      if (++nodes > nodeBudget) {
        exhausted = true;
        return false;
      }
      // Only the lines the branch touched (plus whatever they cascade
      // into) are re-solved: a full re-solve at every node is what made
      // the first version crawl.
      const st = this.propagate(grid, lineBudget, rd, cd);
      if (st === 'contradiction') return false;
      if (st === 'solved') {
        solution = grid;
        return true;
      }
      // Line budget spent: propagation can no longer move, so guessing
      // on would be blind; stop the search rather than burn nodes.
      if (this.work >= lineBudget) {
        exhausted = true;
        return false;
      }
      // Probe lightly at every node, but only once the grid is fairly
      // determined: on a loose 60x70 grid with ~4,400 unknowns the
      // trials almost never contradict, so probing there only burns the
      // set's wall budget. (i005 reaches this point with ~800 unknown.)
      let unk = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
      if (unk <= NODE_PROBE_UNKNOWN_LIMIT) {
        const pr = this.probe(grid, this.work + NODE_PROBE_WORK_ALLOWANCE, {
          maxCells: NODE_PROBE_MAX_CELLS,
          maxPasses: 1,
          skipInitial: true,
        });
        if (pr === 'solved') {
          solution = grid;
          return true;
        }
        if (pr === 'contradiction') return false;
        if (this.work >= lineBudget) {
          exhausted = true;
          return false;
        }
      }
      // Most-constrained line, rows first on ties.
      let bestIsRow = true;
      let bestIdx = -1;
      let bestUnk = Infinity;
      for (let y = 0; y < H; y++) {
        let n = 0;
        let first = -1;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = x;
        }
        if (n > 0 && n < bestUnk) {
          bestUnk = n;
          bestIdx = y;
          bestIsRow = true;
        }
      }
      for (let x = 0; x < W; x++) {
        let n = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
        if (n > 0 && n < bestUnk) {
          bestUnk = n;
          bestIdx = x;
          bestIsRow = false;
        }
      }
      if (bestIdx < 0) return false;
      if (bestUnk <= 16) {
        const line = bestIsRow
          ? grid.subarray(bestIdx * W, (bestIdx + 1) * W)
          : (() => {
              const c = new Int8Array(H);
              for (let y = 0; y < H; y++) c[y] = grid[y * W + bestIdx]!;
              return c;
            })();
        const clue = bestIsRow ? rows[bestIdx]! : cols[bestIdx]!;
        const pls = this.placements(line, clue, 96);
        if (pls && pls.length >= 1) {
          for (const p of pls) {
            const g = grid.slice();
            const rd = new Uint8Array(H);
            const cd = new Uint8Array(W);
            if (bestIsRow) {
              rd[bestIdx] = 1;
              for (let x = 0; x < W; x++) {
                if (p[x] !== grid[bestIdx * W + x]) cd[x] = 1;
                g[bestIdx * W + x] = p[x]!;
              }
            } else {
              cd[bestIdx] = 1;
              for (let y = 0; y < H; y++) {
                if (p[y] !== grid[y * W + bestIdx]) rd[y] = 1;
                g[y * W + bestIdx] = p[y]!;
              }
            }
            if (visit(g, depth + 1, rd, cd)) return true;
            if (solution || exhausted) return false;
          }
          return false;
        }
      }
      // Single-cell branch on the first unknown of that line.
      let cell = -1;
      if (bestIsRow) {
        for (let x = 0; x < W; x++) if (grid[bestIdx * W + x] === UNKNOWN) {
          cell = bestIdx * W + x;
          break;
        }
      } else {
        for (let y = 0; y < H; y++) if (grid[y * W + bestIdx] === UNKNOWN) {
          cell = y * W + bestIdx;
          break;
        }
      }
      for (const v of [FILLED, EMPTY] as const) {
        const g = grid.slice();
        g[cell] = v;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[(cell / W) | 0] = 1;
        cd[cell % W] = 1;
        if (visit(g, depth + 1, rd, cd)) return true;
        if (solution || exhausted) return false;
      }
      return false;
    };
    visit(start, 0, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    return solution;
  }
}

/**
 * Solve one puzzle: line solving, then probing, then search. Budgets
 * scale with puzzle size (cells), never with the clock. A puzzle that
 * resists everything still returns its partial grid, so the caller always
 * writes a well-formed answer.
 */
function solvePuzzle(puzzle: Puzzle): Int8Array {
  const solver = new Solver(puzzle);
  const cells = puzzle.width * puzzle.height;
  // Budgets scale with size, and the biggest tier gets a deliberately
  // tight cap: on the practice set the 60-70 puzzles never solve with
  // this method even at 6x the work, so letting them burn the set's
  // whole 60 s wall budget would only endanger the puzzles that do
  // solve — and the final set is a new draw, so the margin matters.
  // The 40-50 tier keeps the full budget (i005 needs ~64k work).
  const big = cells > 2200;
  const probeCap = big ? 6000 + 4 * cells : 20000 + 15 * cells;
  const dfsLineCap = big ? probeCap + 15000 : probeCap + 60000;
  const nodeBudget = big ? 700 + Math.floor(cells / 8) : 2000 + Math.floor(cells / 2);
  const grid = solver.grid;
  const dbg = process.env.NG_DEBUG === '1';
  let st = solver.propagate(grid, probeCap);
  if (dbg) console.error(`probeCap=${probeCap} after propagate: ${st} unk=${solver.unknownCount()} work=${solver.work}`);
  if (st === 'solved') return grid;
  if (st === 'stuck') {
    st = solver.probe(grid, probeCap, { maxCells: 1500, maxPasses: 4, fullIntersect: true });
    if (dbg) console.error(`after probe: ${st} unk=${solver.unknownCount()} work=${solver.work}`);
    if (st === 'solved') return grid;
    if (st === 'stuck') {
      const sol = solver.dfs(grid, nodeBudget, dfsLineCap);
      if (dbg) console.error(`after dfs: ${sol ? 'solved' : 'failed'} work=${solver.work}`);
      if (sol) return sol;
    }
  }
  return grid;
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT)
  .sort()
  .filter((id) => {
    try {
      return statSync(join(INPUT, id, 'puzzle.txt')).isFile();
    } catch {
      return false;
    }
  });

for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
