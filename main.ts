// Nonogram solver for make.fun "nonogram-solver-01".
// Exact line solving (forward/backward DP over clue blocks) with
// dirty-line propagation, belief propagation over the row/column
// factor graph to score cells, confidence-guided depth-first search,
// failed-literal probing and independent-component splitting in the
// endgame. Fully deterministic: no clock reads, no randomness; all
// budgets are work counters (line-DP counts).

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (deterministic counters, tuned so the whole set finishes
// well inside the 60 s wall budget on one CPU).
let WORK_PER_CELL = 260; // line-DP budget per grid cell, per puzzle
let PROBE_CANDIDATES = 24; // max cells probed per probing round
let BATCH_SIZE = 1; // cells fixed per search node (batch branching)
let BP_NODE_ROUNDS = 3; // belief-propagation rounds per search node
let GLOBAL_WORK_CAP = 1600000; // total line-DP budget across all puzzles

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Build the block automaton for one clue. States are (block j, run r)
// with 0 <= r <= blocks[j], plus a final state (k, 0). Transitions for
// placing FILLED / EMPTY are precomputed once per line.
function buildAutomaton(blocks) {
  const k = blocks.length;
  const offset = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) offset[j + 1] = offset[j] + blocks[j] + 1;
  const S = offset[k] + 1;
  const transFill = new Int32Array(S).fill(-1);
  const transEmpty = new Int32Array(S).fill(-1);
  for (let j = 0; j < k; j++) {
    for (let r = 0; r <= blocks[j]; r++) {
      const s = offset[j] + r;
      if (r < blocks[j]) transFill[s] = offset[j] + r + 1;
      if (r === 0) transEmpty[s] = offset[j];
      else if (r === blocks[j]) transEmpty[s] = j + 1 < k ? offset[j + 1] : offset[k];
    }
  }
  transEmpty[offset[k]] = offset[k];
  const accepting = new Uint8Array(S);
  accepting[offset[k]] = 1;
  if (k > 0) accepting[offset[k - 1] + blocks[k - 1]] = 1;
  return { S, transFill, transEmpty, accepting, start: 0 };
}

// Exact line solver with typed-array forward/backward DP over flat
// scratch buffers (fwd/bwd are Uint8Array((n+1)*S), reused across calls).
// Only states reachable at each position are iterated (active lists in
// scratch.act / scratch.actN). Returns null on contradiction, else
// scratch with canFill/canEmpty filled.
function solveLine(auto, cells, n, scratch) {
  const { S, transFill, transEmpty, accepting, start } = auto;
  const fwd = scratch.fwd;
  const bwd = scratch.bwd;
  const act = scratch.act;
  const actN = scratch.actN;
  fwd.fill(0, 0, (n + 1) * S);
  fwd[start] = 1;
  act[0] = start;
  actN[0] = 1;
  for (let i = 0; i < n; i++) {
    const curOff = i * S;
    const nextOff = (i + 1) * S;
    const c = cells[i];
    let m = 0;
    const cnt = actN[i];
    for (let a = 0; a < cnt; a++) {
      const s = act[curOff + a];
      if (c !== EMPTY) {
        const t = transFill[s];
        if (t >= 0 && !fwd[nextOff + t]) { fwd[nextOff + t] = 1; act[nextOff + m++] = t; }
      }
      if (c !== FILLED) {
        const t = transEmpty[s];
        if (t >= 0 && !fwd[nextOff + t]) { fwd[nextOff + t] = 1; act[nextOff + m++] = t; }
      }
    }
    if (m === 0) return null;
    actN[i + 1] = m;
  }
  const lastOff = n * S;
  let anyAccept = false;
  for (let a = 0; a < actN[n]; a++) if (accepting[act[lastOff + a]]) { anyAccept = true; break; }
  if (!anyAccept) return null;

  bwd.fill(0, 0, (n + 1) * S);
  for (let a = 0; a < actN[n]; a++) {
    const s = act[lastOff + a];
    if (accepting[s]) bwd[lastOff + s] = 1;
  }
  for (let i = n - 1; i >= 0; i--) {
    const off = i * S;
    const bnOff = (i + 1) * S;
    const c = cells[i];
    for (let a = 0; a < actN[i]; a++) {
      const s = act[off + a];
      if (c !== EMPTY) {
        const t = transFill[s];
        if (t >= 0 && bwd[bnOff + t]) { bwd[off + s] = 1; continue; }
      }
      if (c !== FILLED) {
        const t = transEmpty[s];
        if (t >= 0 && bwd[bnOff + t]) bwd[off + s] = 1;
      }
    }
  }

  const canFill = scratch.canFill;
  const canEmpty = scratch.canEmpty;
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    const off = i * S;
    const bnOff = (i + 1) * S;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[off + a];
      if (!bwd[off + s]) continue;
      if (c !== EMPTY && !canFill[i]) {
        const t = transFill[s];
        if (t >= 0 && bwd[bnOff + t]) canFill[i] = 1;
      }
      if (c !== FILLED && !canEmpty[i]) {
        const t = transEmpty[s];
        if (t >= 0 && bwd[bnOff + t]) canEmpty[i] = 1;
      }
      if (canFill[i] && canEmpty[i]) break;
    }
  }
  return scratch;
}

// Verify a fully determined line against its clue in O(n).
function verifyLine(auto, cells, n) {
  const { transFill, transEmpty, accepting, start } = auto;
  let s = start;
  for (let i = 0; i < n; i++) {
    s = cells[i] === FILLED ? transFill[s] : transEmpty[s];
    if (s < 0) return false;
  }
  return accepting[s] === 1;
}

const clampP = (p) => Math.min(1 - 1e-6, Math.max(1e-6, p));
const oddsOf = (p) => p / (1 - p);
const probOf = (o) => o / (1 + o);

// Weighted posterior: w[i] is the prior P(fill) for unknown cells.
// Returns posterior P(fill) per cell (scratch.prob), or null when the
// total weight of valid arrangements is 0.
function weightedPosterior(auto, cells, w, n, scratch) {
  const { S, transFill, transEmpty, accepting, start } = auto;
  const fwd = scratch.fwdC;
  const bwd = scratch.bwdC;
  const act = scratch.act;
  const actN = scratch.actN;
  const seen = scratch.seen;
  fwd.fill(0, 0, (n + 1) * S);
  fwd[start] = 1;
  act[0] = start;
  actN[0] = 1;
  for (let i = 0; i < n; i++) {
    const curOff = i * S;
    const nextOff = (i + 1) * S;
    const c = cells[i];
    const wf = c === FILLED ? 1 : c === EMPTY ? 0 : w[i];
    const we = c === FILLED ? 0 : c === EMPTY ? 1 : 1 - w[i];
    let m = 0;
    const cnt = actN[i];
    for (let a = 0; a < cnt; a++) {
      const s = act[curOff + a];
      const v = fwd[curOff + s];
      if (v === 0) continue;
      if (wf > 0) {
        const t = transFill[s];
        if (t >= 0) {
          if (fwd[nextOff + t] === 0 && !seen[t]) { seen[t] = 1; act[nextOff + m++] = t; }
          fwd[nextOff + t] += v * wf;
        }
      }
      if (we > 0) {
        const t = transEmpty[s];
        if (t >= 0) {
          if (fwd[nextOff + t] === 0 && !seen[t]) { seen[t] = 1; act[nextOff + m++] = t; }
          fwd[nextOff + t] += v * we;
        }
      }
    }
    for (let a = 0; a < m; a++) seen[act[nextOff + a]] = 0;
    actN[i + 1] = m;
    if (m === 0) return null;
  }
  const lastOff = n * S;
  let total = 0;
  for (let a = 0; a < actN[n]; a++) {
    const s = act[lastOff + a];
    if (accepting[s]) total += fwd[lastOff + s];
  }
  if (total === 0) return null;
  bwd.fill(0, 0, (n + 1) * S);
  for (let a = 0; a < actN[n]; a++) {
    const s = act[lastOff + a];
    if (accepting[s]) bwd[lastOff + s] = 1;
  }
  for (let i = n - 1; i >= 0; i--) {
    const off = i * S;
    const bnOff = (i + 1) * S;
    const c = cells[i];
    const wf = c === FILLED ? 1 : c === EMPTY ? 0 : w[i];
    const we = c === FILLED ? 0 : c === EMPTY ? 1 : 1 - w[i];
    for (let a = 0; a < actN[i]; a++) {
      const s = act[off + a];
      let v = 0;
      if (wf > 0) { const t = transFill[s]; if (t >= 0) v += wf * bwd[bnOff + t]; }
      if (we > 0) { const t = transEmpty[s]; if (t >= 0) v += we * bwd[bnOff + t]; }
      bwd[off + s] = v;
    }
  }
  const prob = scratch.prob;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    if (c === FILLED) { prob[i] = 1; continue; }
    if (c === EMPTY) { prob[i] = 0; continue; }
    const off = i * S;
    const bnOff = (i + 1) * S;
    let fillWays = 0;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[off + a];
      const v = fwd[off + s];
      if (v === 0) continue;
      const t = transFill[s];
      if (t >= 0) fillWays += v * w[i] * bwd[bnOff + t];
    }
    prob[i] = fillWays / total;
  }
  return prob;
}

class Solver {
  constructor(puzzle, budgetCap) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.rowAuto = puzzle.rows.map(buildAutomaton);
    this.colAuto = puzzle.cols.map(buildAutomaton);
    const maxN = Math.max(this.W, this.H);
    let maxS = 1;
    for (const a of [...this.rowAuto, ...this.colAuto]) maxS = Math.max(maxS, a.S);
    this.scratch = {
      fwd: new Uint8Array((maxN + 1) * maxS),
      bwd: new Uint8Array((maxN + 1) * maxS),
      canFill: new Uint8Array(maxN),
      canEmpty: new Uint8Array(maxN),
      fwdC: new Float64Array((maxN + 1) * maxS),
      bwdC: new Float64Array((maxN + 1) * maxS),
      prob: new Float64Array(maxN),
      act: new Int32Array((maxN + 1) * maxS),
      actN: new Int32Array(maxN + 1),
      seen: new Uint8Array(maxS),
    };
    this.work = 0;
    this.budget = Math.min(Math.max(20000, this.W * this.H * WORK_PER_CELL), budgetCap);
    this.best = null; // best partial grid seen (most cells set)
    this.bestSet = -1;
  }

  newGrid() {
    return new Int8Array(this.W * this.H);
  }

  // Propagate to fixed point. Returns false on contradiction.
  // dirtyRows/dirtyCols: Uint8Array flags; all lines dirty when null.
  propagate(grid, dirtyRows, dirtyCols) {
    const { W, H } = this;
    const rowQ = dirtyRows ?? new Uint8Array(H).fill(1);
    const colQ = dirtyCols ?? new Uint8Array(W).fill(1);
    const line = new Int8Array(Math.max(W, H));
    let any = true;
    while (any) {
      any = false;
      for (let y = 0; y < H; y++) {
        if (!rowQ[y]) continue;
        rowQ[y] = 0;
        any = true;
        if (++this.work > this.budget) return false;
        for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
        let hasUnknown = false;
        for (let x = 0; x < W; x++) if (line[x] === UNKNOWN) { hasUnknown = true; break; }
        if (!hasUnknown) {
          if (!verifyLine(this.rowAuto[y], line, W)) return false;
          continue;
        }
        const res = solveLine(this.rowAuto[y], line, W, this.scratch);
        if (!res) return false;
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          if (!res.canFill[x]) { grid[y * W + x] = EMPTY; colQ[x] = 1; }
          else if (!res.canEmpty[x]) { grid[y * W + x] = FILLED; colQ[x] = 1; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colQ[x]) continue;
        colQ[x] = 0;
        any = true;
        if (++this.work > this.budget) return false;
        for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
        let hasUnknown = false;
        for (let y = 0; y < H; y++) if (line[y] === UNKNOWN) { hasUnknown = true; break; }
        if (!hasUnknown) {
          if (!verifyLine(this.colAuto[x], line, H)) return false;
          continue;
        }
        const res = solveLine(this.colAuto[x], line, H, this.scratch);
        if (!res) return false;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          if (!res.canFill[y]) { grid[y * W + x] = EMPTY; rowQ[y] = 1; }
          else if (!res.canEmpty[y]) { grid[y * W + x] = FILLED; rowQ[y] = 1; }
        }
      }
    }
    return true;
  }

  countUnknown(grid) {
    let c = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
    return c;
  }

  // Unknown-cell candidates ordered by constraint (fewest unknowns in
  // its row+col first), row-major tie-break. Deterministic.
  candidates(grid, limit) {
    const { W, H } = this;
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === UNKNOWN) { rowU[y]++; colU[x]++; }
    const cells = [];
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === UNKNOWN) cells.push([rowU[y] + colU[x], y * W + x]);
    cells.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return cells.slice(0, limit).map((c) => c[1]);
  }

  // One probing round: try both values for candidate cells on copies.
  // Sets forced cells (failed literal) and common deductions.
  // Returns false on contradiction, true otherwise; sets this.probedChanged.
  probeRound(grid) {
    this.probedChanged = false;
    this.probeSnapshot = Int8Array.from(grid);
    const cands = this.candidates(grid, PROBE_CANDIDATES);
    for (const idx of cands) {
      if (this.work > this.budget) return true;
      if (grid[idx] !== UNKNOWN) continue;
      const results = [];
      let contradiction = -1; // value that contradicts
      for (const v of [FILLED, EMPTY]) {
        const copy = Int8Array.from(grid);
        copy[idx] = v;
        const dr = new Uint8Array(this.H);
        const dc = new Uint8Array(this.W);
        dr[Math.floor(idx / this.W)] = 1;
        dc[idx % this.W] = 1;
        const ok = this.propagate(copy, dr, dc);
        if (!ok && this.work <= this.budget) { contradiction = v; results.push(null); }
        else results.push(copy);
        if (this.work > this.budget) return true;
      }
      if (contradiction === FILLED && results[1]) {
        // filled impossible -> cell empty, adopt the empty-branch grid
        grid.set(results[1]);
        this.probedChanged = true;
      } else if (contradiction === EMPTY && results[0]) {
        grid.set(results[0]);
        this.probedChanged = true;
      } else if (results[0] && results[1]) {
        // common deductions: cells set identically in both branches
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && results[0][i] !== UNKNOWN && results[0][i] === results[1][i]) {
            grid[i] = results[0][i];
            this.probedChanged = true;
          }
        }
      } else if (contradiction !== -1) {
        return false; // both branches contradict (or budget artifact)
      }
    }
    if (this.probedChanged) {
      // Re-propagate only lines touched by the deductions.
      const dr = new Uint8Array(this.H);
      const dc = new Uint8Array(this.W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== this.probeSnapshot[i]) {
          dr[Math.floor(i / this.W)] = 1;
          dc[i % this.W] = 1;
        }
      }
      return this.propagate(grid, dr, dc);
    }
    return true;
  }

  probeUntilStable(grid) {
    while (this.work <= this.budget) {
      if (!this.probeRound(grid)) return false;
      if (!this.probedChanged) return true;
      if (this.countUnknown(grid) === 0) return true;
    }
    return true;
  }

  // Belief propagation over the row/column factor graph. Messages are
  // kept on the solver and warm-started across calls. Returns per-cell
  // beliefs, or null on contradiction / budget exhaustion.
  bpBeliefs(grid, rounds) {
    const { W, H } = this;
    if (!this.msgR) {
      this.msgR = new Float64Array(W * H).fill(0.5);
      this.msgC = new Float64Array(W * H).fill(0.5);
    }
    const line = new Int8Array(Math.max(W, H));
    const w = new Float64Array(Math.max(W, H));
    for (let round = 0; round < rounds; round++) {
      for (let y = 0; y < H; y++) {
        let hasUnknown = false;
        for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; w[x] = this.msgC[y * W + x]; if (line[x] === UNKNOWN) hasUnknown = true; }
        if (!hasUnknown) continue;
        if (++this.work > this.budget) return null;
        const q = weightedPosterior(this.rowAuto[y], line, w, W, this.scratch);
        if (!q) return null;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          this.msgR[i] = clampP(probOf(oddsOf(clampP(q[x])) / oddsOf(clampP(this.msgC[i]))));
        }
      }
      for (let x = 0; x < W; x++) {
        let hasUnknown = false;
        for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; w[y] = this.msgR[y * W + x]; if (line[y] === UNKNOWN) hasUnknown = true; }
        if (!hasUnknown) continue;
        if (++this.work > this.budget) return null;
        const q = weightedPosterior(this.colAuto[x], line, w, H, this.scratch);
        if (!q) return null;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          this.msgC[i] = clampP(probOf(oddsOf(clampP(q[y])) / oddsOf(clampP(this.msgR[i]))));
        }
      }
    }
    const belief = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      belief[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : probOf(oddsOf(this.msgR[i]) * oddsOf(this.msgC[i]));
    }
    return belief;
  }

  // Connected components of unknown cells (linked by shared rows/cols).
  // Components are independent: no line contains unknowns from two of
  // them, so each can be solved separately.
  components(grid) {
    const { W, H } = this;
    const parent = new Int32Array(W * H).fill(-1);
    const find = (a) => {
      let r = a;
      while (parent[r] !== r) r = parent[r];
      while (parent[a] !== r) { const nx = parent[a]; parent[a] = r; a = nx; }
      return r;
    };
    const union = (a, b) => {
      const ra = find(a), rb = find(b);
      if (ra !== rb) parent[ra] = rb;
    };
    for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) parent[i] = i;
    for (let y = 0; y < H; y++) {
      let first = -1;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        if (first < 0) first = i; else union(first, i);
      }
    }
    for (let x = 0; x < W; x++) {
      let first = -1;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        if (first < 0) first = i; else union(first, i);
      }
    }
    const groups = new Map();
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const r = find(i);
      if (!groups.has(r)) groups.set(r, []);
      groups.get(r).push(i);
    }
    return [...groups.values()];
  }

  search(grid, depth, dirtyRows, dirtyCols, restrict = null) {
    if (this.work > this.budget) return null;
    if (!this.propagate(grid, dirtyRows, dirtyCols)) return null;
    this.nodes = (this.nodes ?? 0) + 1;
    const unknown = this.countUnknown(grid);
    if (unknown === 0) return grid;
    const setCount = grid.length - unknown;
    if (setCount > this.bestSet) { this.bestSet = setCount; this.best = Int8Array.from(grid); }

    if (restrict) {
      let left = 0;
      for (const i of restrict) if (grid[i] === UNKNOWN) left++;
      if (left === 0) return grid;
    } else if (unknown <= 600) {
      // Endgame: failed-literal probing, then split into independent
      // components and solve each on its own.
      if (unknown <= 220) {
        if (!this.probeUntilStable(grid)) return null;
        if (this.countUnknown(grid) === 0) return grid;
        if (this.work > this.budget) return null;
      }
      const comps = this.components(grid);
      if (comps.length > 1) {
        let cur = grid;
        for (const comp of comps) {
          cur = this.search(cur, depth + 1, null, null, new Set(comp));
          if (!cur) return null;
          if (this.work > this.budget) return null;
        }
        return cur;
      }
    }

    // Score cells with belief propagation (warm-started messages).
    const belief = this.bpBeliefs(grid, BP_NODE_ROUNDS);
    if (!belief) return null;
    if (this.work > this.budget) return null;

    // Batch branching: take the BATCH most confident unknown cells.
    // First child sets all of them to their likelier values; further
    // children flip exactly one of them (least confident first).
    // Select the BATCH most confident unknown cells by repeated linear
    // scans (BATCH is small); row-major order breaks ties.
    const batch = [];
    const used = new Uint8Array(grid.length);
    for (let b = 0; b < BATCH_SIZE; b++) {
      let bestIdx = -1;
      let bestConf = -1;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN || used[i]) continue;
        if (restrict && !restrict.has(i)) continue;
        const conf = Math.abs(belief[i] - 0.5);
        if (conf > bestConf) { bestConf = conf; bestIdx = i; }
      }
      if (bestIdx < 0) break;
      used[bestIdx] = 1;
      batch.push(bestIdx);
    }
    if (batch.length === 0) return grid;
    const likely = batch.map((i) => (belief[i] >= 0.5 ? FILLED : EMPTY));

    const savedR = Float64Array.from(this.msgR);
    const savedC = Float64Array.from(this.msgC);
    const tryBatch = (flipPos) => {
      const copy = Int8Array.from(grid);
      const dr = new Uint8Array(this.H);
      const dc = new Uint8Array(this.W);
      for (let b = 0; b < batch.length; b++) {
        const i = batch[b];
        copy[i] = b === flipPos ? (likely[b] === FILLED ? EMPTY : FILLED) : likely[b];
        dr[Math.floor(i / this.W)] = 1;
        dc[i % this.W] = 1;
      }
      const solved = this.search(copy, depth + 1, dr, dc, restrict);
      if (!solved) {
        this.msgR.set(savedR);
        this.msgC.set(savedC);
      }
      return solved;
    };

    let solved = tryBatch(-1);
    if (solved) return solved;
    for (let b = batch.length - 1; b >= 0; b--) {
      if (this.work > this.budget) return null;
      solved = tryBatch(b);
      if (solved) return solved;
    }
    return null;
  }

  solve() {
    const grid = this.newGrid();
    const solved = this.search(grid, 0, null, null);
    return solved ?? this.best ?? grid;
  }
}

function toSolution(grid, W, H) {
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort();
let totalWork = 0;
for (const id of ids) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const remaining = Math.max(8000, GLOBAL_WORK_CAP - totalWork);
  const solver = new Solver(puzzle, remaining);
  const grid = solver.solve();
  totalWork += solver.work;
  const outDir = join(OUTPUT_DIR, id);
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'solution.txt'), toSolution(grid, puzzle.width, puzzle.height));
}
