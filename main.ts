// Nonogram solver: exact line solving by a bitset dynamic program over block
// placements, iterated to a fixed point over rows and columns, then depth-first
// search with constraint propagation at every node. All limits are counted in
// search nodes, never in wall-clock time, so two runs on the same input write
// byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const CAN_FILL = 1;
const CAN_EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.trim().length > 0);
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]!));
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]!));
  return { width, height, rowClues, colClues };
}

// ---- Line solving -----------------------------------------------------------
// States of one line, in order: gap before block 0, the cells of block 0, gap
// before block 1, the cells of block 1, ..., final gap. In this order a filled
// step always moves one state forward (start or continue a block) and an empty
// step either stays in a gap state or moves one forward out of a finished
// block, so the whole forward/backward reachability pass is a few bitset
// operations per cell.

interface Machine {
  gapMask: bigint;
  blockEndMask: bigint;
  fillSourceMask: bigint;
  acceptMask: bigint;
  allMask: bigint;
}

function makeMachine(blocks: number[]): Machine {
  let gapMask = 0n;
  let blockEndMask = 0n;
  let runMask = 0n;
  let idx = 0;
  let lastEnd = -1;
  for (let j = 0; j < blocks.length; j++) {
    gapMask |= 1n << BigInt(idx);
    idx++;
    for (let r = 0; r < blocks[j]!; r++) {
      runMask |= 1n << BigInt(idx);
      lastEnd = idx;
      idx++;
    }
    blockEndMask |= 1n << BigInt(lastEnd);
  }
  gapMask |= 1n << BigInt(idx); // final gap
  const states = idx + 1;
  const allMask = (1n << BigInt(states)) - 1n;
  const fillSourceMask = (gapMask & ~(1n << BigInt(idx))) | (runMask & ~blockEndMask);
  const acceptMask = (1n << BigInt(idx)) | (blocks.length > 0 ? 1n << BigInt(lastEnd) : 0n);
  return { gapMask, blockEndMask, fillSourceMask, acceptMask, allMask };
}

const fwdB: bigint[] = new Array(512).fill(0n);
const bwdB: bigint[] = new Array(512).fill(0n);

// Returns false on contradiction; otherwise fills `mask` (length n) with
// CAN_FILL / CAN_EMPTY bits per cell.
function linePossible(m: Machine, cells: Int8Array, n: number, mask: Uint8Array): boolean {
  let cur = 1n;
  fwdB[0] = cur;
  for (let i = 0; i < n; i++) {
    const cell = cells[i]!;
    let next = 0n;
    if (cell !== EMPTY) next |= (cur & m.fillSourceMask) << 1n;
    if (cell !== FILLED) next |= (cur & m.gapMask) | ((cur & m.blockEndMask) << 1n);
    cur = next & m.allMask;
    fwdB[i + 1] = cur;
    if (cur === 0n) return false;
  }
  if ((cur & m.acceptMask) === 0n) return false;
  let back = m.acceptMask;
  bwdB[n] = back;
  for (let i = n - 1; i >= 0; i--) {
    const cell = cells[i]!;
    let prev = 0n;
    if (cell !== FILLED) prev |= back & m.gapMask;
    if (cell !== FILLED) prev |= (back >> 1n) & m.blockEndMask;
    if (cell !== EMPTY) prev |= (back >> 1n) & m.fillSourceMask;
    back = prev;
    bwdB[i] = back;
  }
  for (let i = 0; i < n; i++) {
    const f = fwdB[i]!;
    const b = bwdB[i + 1]!;
    let bits = 0;
    if ((((f & m.fillSourceMask) << 1n) & b) !== 0n) bits |= CAN_FILL;
    if (((f & m.gapMask) & b) !== 0n || (((f & m.blockEndMask) << 1n) & b) !== 0n) bits |= CAN_EMPTY;
    if (bits === 0) return false;
    mask[i] = bits;
  }
  return true;
}

// ---- Propagation ------------------------------------------------------------

interface Solver {
  p: Puzzle;
  grid: Int8Array;
  rowMachines: Machine[];
  colMachines: Machine[];
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowQueue: number[];
  colQueue: number[];
  unknowns: number;
  cache: Map<string, Uint8Array | null>;
}

function newSolver(p: Puzzle, cache: Map<string, Uint8Array | null>): Solver {
  return {
    p,
    grid: new Int8Array(p.width * p.height),
    rowMachines: p.rowClues.map(makeMachine),
    colMachines: p.colClues.map(makeMachine),
    rowDirty: new Uint8Array(p.height).fill(1),
    colDirty: new Uint8Array(p.width).fill(1),
    rowQueue: [],
    colQueue: [],
    unknowns: p.width * p.height,
    cache,
  };
}

const lineCells = new Int8Array(256);
const lineMask = new Uint8Array(256);

// Solve one line, with a content-addressed cache shared across the search
// (the same line contents recur constantly while branching).
function solveLineCached(s: Solver, isRow: boolean, index: number): Uint8Array | null {
  const { width: W, height: H } = s.p;
  const n = isRow ? W : H;
  if (isRow) {
    for (let c = 0; c < W; c++) lineCells[c] = s.grid[index * W + c]!;
  } else {
    for (let r = 0; r < H; r++) lineCells[r] = s.grid[r * W + index]!;
  }
  let key = (isRow ? 'r' : 'c') + index + ':';
  for (let i = 0; i < n; i++) key += lineCells[i];
  const hit = s.cache.get(key);
  if (hit !== undefined) return hit;
  const machine = isRow ? s.rowMachines[index]! : s.colMachines[index]!;
  let result: Uint8Array | null = null;
  if (linePossible(machine, lineCells, n, lineMask)) {
    result = lineMask.slice(0, n);
  }
  if (s.cache.size > 400000) s.cache.clear();
  s.cache.set(key, result);
  return result;
}

// Propagate to a fixed point. Returns 'contradiction' | 'solved' | 'stuck'.
// If seedRow/seedCol are >= 0, only those lines start dirty (the caller
// guarantees the rest were at a fixed point).
function propagate(s: Solver, seedRow: number, seedCol: number): string {
  const { width: W, height: H } = s.p;
  if (seedRow >= 0) {
    if (!s.rowDirty[seedRow]) { s.rowDirty[seedRow] = 1; s.rowQueue.push(seedRow); }
    if (!s.colDirty[seedCol]) { s.colDirty[seedCol] = 1; s.colQueue.push(seedCol); }
  } else {
    for (let r = 0; r < H; r++) if (!s.rowDirty[r]) { s.rowDirty[r] = 1; s.rowQueue.push(r); }
    for (let c = 0; c < W; c++) if (!s.colDirty[c]) { s.colDirty[c] = 1; s.colQueue.push(c); }
  }
  while (s.rowQueue.length > 0 || s.colQueue.length > 0) {
    while (s.rowQueue.length > 0) {
      const r = s.rowQueue.pop()!;
      s.rowDirty[r] = 0;
      const mask = solveLineCached(s, true, r);
      if (mask === null) return 'contradiction';
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (s.grid[idx] !== UNKNOWN) continue;
        const m = mask[c]!;
        if (m === CAN_FILL) {
          s.grid[idx] = FILLED; s.unknowns--;
          if (!s.colDirty[c]) { s.colDirty[c] = 1; s.colQueue.push(c); }
        } else if (m === CAN_EMPTY) {
          s.grid[idx] = EMPTY; s.unknowns--;
          if (!s.colDirty[c]) { s.colDirty[c] = 1; s.colQueue.push(c); }
        }
      }
    }
    while (s.colQueue.length > 0) {
      const c = s.colQueue.pop()!;
      s.colDirty[c] = 0;
      const mask = solveLineCached(s, false, c);
      if (mask === null) return 'contradiction';
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (s.grid[idx] !== UNKNOWN) continue;
        const m = mask[r]!;
        if (m === CAN_FILL) {
          s.grid[idx] = FILLED; s.unknowns--;
          if (!s.rowDirty[r]) { s.rowDirty[r] = 1; s.rowQueue.push(r); }
        } else if (m === CAN_EMPTY) {
          s.grid[idx] = EMPTY; s.unknowns--;
          if (!s.rowDirty[r]) { s.rowDirty[r] = 1; s.rowQueue.push(r); }
        }
      }
    }
  }
  return s.unknowns === 0 ? 'solved' : 'stuck';
}

// ---- Probing ----------------------------------------------------------------
// For every unknown cell, tentatively paint it both ways and propagate. A value
// that contradicts is impossible; a cell painted the same way by both branches
// is forced. One round is expensive but turns loose puzzles tractable; rounds
// repeat while they keep fixing cells, under a fixed probe budget.

function probeRound(s: Solver, budget: { probes: number }): string {
  const { width: W, height: H } = s.p;
  let progress = false;
  for (let idx = 0; idx < W * H; idx++) {
    if (s.grid[idx] !== UNKNOWN) continue;
    if (budget.probes-- <= 0) return progress ? 'progress' : 'none';
    const r = Math.floor(idx / W);
    const c = idx % W;
    const results: (Int8Array | null)[] = [];
    for (const v of [FILLED, EMPTY]) {
      const child = cloneSolver(s);
      child.grid[idx] = v;
      child.unknowns--;
      const res = propagate(child, r, c);
      results.push(res === 'contradiction' ? null : child.grid);
    }
    const rf = results[0]!;
    const re = results[1]!;
    if (rf === null && re === null) return 'contradiction';
    if (rf === null || re === null) {
      s.grid[idx] = rf === null ? EMPTY : FILLED;
      s.unknowns--;
      progress = true;
      const res = propagate(s, r, c);
      if (res === 'contradiction') return 'contradiction';
      if (res === 'solved') return 'solved';
      continue;
    }
    let merged = false;
    for (let j = 0; j < W * H; j++) {
      if (s.grid[j] === UNKNOWN && rf[j] !== UNKNOWN && rf[j] === re[j]) {
        s.grid[j] = rf[j]!;
        s.unknowns--;
        progress = true;
        merged = true;
      }
    }
    if (merged) {
      const res = propagate(s, -1, -1);
      if (res === 'contradiction') return 'contradiction';
      if (res === 'solved') return 'solved';
    }
  }
  return progress ? 'progress' : 'none';
}

function probeSolve(s: Solver): string {
  const budget = { probes: s.unknowns * 8 + 2000 };
  for (let round = 0; round < 40; round++) {
    const pr = probeRound(s, budget);
    if (pr !== 'progress') return pr;
  }
  return s.unknowns === 0 ? 'solved' : 'stuck';
}

// ---- Search -----------------------------------------------------------------

interface SearchState {
  nodes: number;
  nodeBudget: number;
  best: Int8Array; // grid with the fewest unknowns seen (fallback answer)
  bestUnknowns: number;
}

function cloneSolver(s: Solver): Solver {
  return {
    p: s.p,
    grid: s.grid.slice(),
    rowMachines: s.rowMachines,
    colMachines: s.colMachines,
    rowDirty: new Uint8Array(s.p.height),
    colDirty: new Uint8Array(s.p.width),
    rowQueue: [],
    colQueue: [],
    unknowns: s.unknowns,
    cache: s.cache,
  };
}

// Choose the unknown cell whose row and column together hold the fewest other
// unknowns; deterministic scan order breaks ties.
function pickCell(s: Solver): number {
  const { width: W, height: H } = s.p;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (s.grid[r * W + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (s.grid[r * W + c] !== UNKNOWN) continue;
      const score = rowUnk[r]! + colUnk[c]!;
      if (score < bestScore) { bestScore = score; best = r * W + c; }
    }
  }
  return best;
}

function dfs(s: Solver, st: SearchState): Int8Array | null {
  if (s.unknowns < st.bestUnknowns) {
    st.bestUnknowns = s.unknowns;
    st.best = s.grid.slice();
  }
  if (s.unknowns === 0) return s.grid;
  if (st.nodes >= st.nodeBudget) return null;
  st.nodes++;
  const { width: W } = s.p;
  const cell = pickCell(s);
  const r = Math.floor(cell / W);
  const c = cell % W;
  // Value order: whichever value the row still needs more of, relatively, first.
  let rowFilled = 0, rowUnknown = 0, rowNeed = 0;
  for (const b of s.p.rowClues[r]!) rowNeed += b;
  for (let cc = 0; cc < W; cc++) {
    const v = s.grid[r * W + cc]!;
    if (v === FILLED) rowFilled++;
    else if (v === UNKNOWN) rowUnknown++;
  }
  const fillFirst = rowUnknown > 0 && (rowNeed - rowFilled) * 2 >= rowUnknown;
  const order = fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const child = cloneSolver(s);
    child.grid[cell] = v;
    child.unknowns--;
    const res = propagate(child, r, c);
    if (res === 'contradiction') continue;
    const out = dfs(child, st);
    if (out !== null) return out;
    if (st.nodes >= st.nodeBudget) return null;
  }
  return null;
}

// ---- Row-by-row search ------------------------------------------------------
// Place one row at a time. Every column carries the set of its clue-automaton
// states still possible after the rows placed so far, and precomputed backward
// layers say from which states a column can still finish in exactly t more
// cells. A candidate cell value survives only if both its row and its column
// can still complete afterwards, which prunes far harder than single-cell
// guessing on these loose random puzzles.

function stepState(m: Machine, s: bigint, v: number): bigint {
  if (v === FILLED) return (s & m.fillSourceMask) << 1n & m.allMask;
  return ((s & m.gapMask) | ((s & m.blockEndMask) << 1n)) & m.allMask;
}

// layers[t] = states from which acceptance is reachable in exactly t cells.
function backLayers(m: Machine, maxT: number): bigint[] {
  const layers: bigint[] = new Array(maxT + 1);
  layers[0] = m.acceptMask;
  const shiftSrc = m.blockEndMask | m.fillSourceMask;
  for (let t = 1; t <= maxT; t++) {
    const s = layers[t - 1]!;
    layers[t] = ((s & m.gapMask) | ((s >> 1n) & shiftSrc)) & m.allMask;
  }
  return layers;
}

interface RowSearch {
  steps: number;
  stepBudget: number;
  aborted: boolean;
}

function solveByRows(p: Puzzle, fixed: Int8Array, stepBudget: number): Int8Array | null {
  const { width: W, height: H } = p;
  const rowMachines = p.rowClues.map(makeMachine);
  const colMachines = p.colClues.map(makeMachine);
  const rowBack = rowMachines.map((m) => backLayers(m, W));
  const colBack = colMachines.map((m) => backLayers(m, H));
  const colStates: bigint[] = new Array(W).fill(1n);
  const grid = fixed.slice();
  const rowSum: number[] = p.rowClues.map((cl) => cl.reduce((a, b) => a + b, 0));
  const st: RowSearch = { steps: 0, stepBudget, aborted: false };

  function placeCell(r: number, c: number, rowState: bigint, filledInRow: number): boolean {
    if (st.aborted) return false;
    if (++st.steps > st.stepBudget) { st.aborted = true; return false; }
    if (c === W) {
      if ((rowState & rowMachines[r]!.acceptMask) === 0n) return false;
      return placeRow(r + 1);
    }
    const forced = fixed[r * W + c]!;
    const rm = rowMachines[r]!;
    const cm = colMachines[c]!;
    const fillFirst = (rowSum[r]! - filledInRow) * 2 >= W - c;
    for (let t = 0; t < 2; t++) {
      const v = t === 0 ? (fillFirst ? FILLED : EMPTY) : (fillFirst ? EMPTY : FILLED);
      if (forced !== UNKNOWN && v !== forced) continue;
      const newRow = stepState(rm, rowState, v);
      if (newRow === 0n || (newRow & rowBack[r]![W - c - 1]!) === 0n) continue;
      const newCol = stepState(cm, colStates[c]!, v);
      if (newCol === 0n || (newCol & colBack[c]![H - r - 1]!) === 0n) continue;
      const saved = colStates[c]!;
      colStates[c] = newCol;
      grid[r * W + c] = v;
      if (placeCell(r, c + 1, newRow, filledInRow + (v === FILLED ? 1 : 0))) return true;
      colStates[c] = saved;
      grid[r * W + c] = forced;
      if (st.aborted) return false;
    }
    return false;
  }

  function placeRow(r: number): boolean {
    if (r === H) return true;
    return placeCell(r, 0, 1n, 0);
  }

  return placeRow(0) ? grid : null;
}

function solvePuzzle(p: Puzzle, nodeBudget: number): Int8Array {
  const cache = new Map<string, Uint8Array | null>();
  const s = newSolver(p, cache);
  const first = propagate(s, -1, -1);
  if (first === 'solved') return s.grid;
  if (first === 'contradiction') return s.grid; // cannot happen for drawn puzzles
  const probed = probeSolve(s);
  if (probed === 'solved') return s.grid;
  const st: SearchState = { nodes: 0, nodeBudget, best: s.grid.slice(), bestUnknowns: s.unknowns };
  const out = dfs(s, st);
  if (out !== null) return out;
  const cells = p.width * p.height;
  const byRows = solveByRows(p, s.grid, cells * 25);
  return byRows ?? st.best;
}

// ---- Driver -----------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function nodeBudgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  // Larger boards get more search, but the whole set shares one wall, so the
  // per-puzzle cap grows slower than the area.
  return 1500 + Math.floor(cells * 1.5);
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const grid = solvePuzzle(p, nodeBudgetFor(p));
    const lines: string[] = [];
    for (let r = 0; r < p.height; r++) {
      let line = '';
      for (let c = 0; c < p.width; c++) line += grid[r * p.width + c] === FILLED ? '#' : '.';
      lines.push(line);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
