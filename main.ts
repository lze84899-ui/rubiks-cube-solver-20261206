// Rubik's cube solver, written fresh in this session (2026-12-06), v3.
// Two-phase search (Kociemba's algorithm, public domain method), with
// three axis orientations: the cube is re-labelled so that each of the
// three opposite-face pairs in turn plays the U/D role, the search runs
// in each frame, and the best solution is mapped back. Pruning tables
// are breadth-first tables built once at startup. The search is
// budgeted by node count only, never by the clock, so two runs write
// identical bytes. Successor coordinates live in preallocated scratch
// arrays (no allocation inside the search).
// Input: /input/<id>/cube.txt, 54 facelet letters in Kociemba order
// (faces U R F D L B). Output: /output/<id>/solution.txt, moves in the
// half-turn metric (U, U2, U' each one move).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const DEBUG = process.env.MAKEFUN_DEBUG === '1';
const FACES = 'URFDLB';
const MOVE_NAMES = [];
for (let f = 0; f < 6; f++) for (const s of ['', '2', "'"]) MOVE_NAMES.push(FACES[f] + s);

const CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function cnk(n, k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = 0; i < k; i++) { s = (s * (n - i)) / (i + 1); }
  return s;
}
function permRank(a) {
  let r = 0;
  for (let i = 0; i < a.length; i++) {
    let c = 0;
    for (let j = i + 1; j < a.length; j++) if (a[j] < a[i]) c++;
    r += c * FACT[a.length - 1 - i];
  }
  return r;
}
function permUnrank(n, rank) {
  const pool = [];
  for (let i = 0; i < n; i++) pool.push(i);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (rank / f) | 0;
    rank -= k * f;
    out[i] = pool.splice(k, 1)[0];
  }
  return out;
}
function combRank(pos) {
  let r = 0;
  for (let i = 0; i < pos.length; i++) r += cnk(pos[i], i + 1);
  return r;
}
function combUnrank(k, rank) {
  const pos = new Array(k);
  let hi = 11;
  for (let i = k - 1; i >= 0; i--) {
    let v = i;
    while (v + 1 <= hi && cnk(v + 1, i + 1) <= rank) v++;
    pos[i] = v;
    rank -= cnk(v, i + 1);
    hi = v - 1;
  }
  return pos;
}
const SLICE_SOLVED = combRank([8, 9, 10, 11]);

function solvedState() {
  return [[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]];
}
function applyBasic(st, face) {
  const [cp, co, ep, eo] = st;
  const p = CP[face], o = CO[face], q = EP[face], e = EO[face];
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = cp[p[i]]; nco[i] = (co[p[i]] + o[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = ep[q[i]]; neo[i] = (eo[q[i]] + e[i]) % 2; }
  st[0] = ncp; st[1] = nco; st[2] = nep; st[3] = neo;
}
function applyMove(st, m) {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) applyBasic(st, face);
}
function twistIndex(co) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + co[i];
  return v;
}
function flipIndex(eo) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + eo[i];
  return v;
}
function sliceCombIndex(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return combRank(pos);
}
function parityOf(cp) {
  let s = 0;
  for (let i = 1; i < 8; i++) for (let j = 0; j < i; j++) if (cp[j] > cp[i]) s++;
  return s & 1;
}
function fromFacelets(s) {
  const st = solvedState();
  const [cp, co, ep, eo] = st;
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      if (CORNER_COLOR[k][0] === a && CORNER_COLOR[k][1] === b && CORNER_COLOR[k][2] === c) { j = k; break; }
    }
    if (j < 0) return null;
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = -1, o = 0;
    for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; break; }
    if (j < 0) {
      for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; break; }
      o = 1;
    }
    if (j < 0) return null;
    ep[i] = j; eo[i] = o;
  }
  return st;
}

// --- whole-cube rotations (axis orientations) ----------------------------
// A facelet's 3-D position and outward normal, from its face/row/col.
function faceletXYZ(face, r, c) {
  switch (face) {
    case 0: return [c - 1, 1, r - 1, 0, 1, 0]; // U
    case 1: return [1, 1 - r, 1 - c, 1, 0, 0]; // R
    case 2: return [c - 1, 1 - r, 1, 0, 0, 1]; // F
    case 3: return [c - 1, -1, 1 - r, 0, -1, 0]; // D
    case 4: return [-1, 1 - r, c - 1, -1, 0, 0]; // L
    default: return [1 - c, 1 - r, -1, 0, 0, -1]; // B
  }
}
function xyzToFacelet(x, y, z, nx, ny, nz) {
  // Face from the normal; row/col from the position on that face.
  if (ny === 1) return 0 * 9 + (z + 1) * 3 + (x + 1);
  if (nx === 1) return 1 * 9 + (1 - y) * 3 + (1 - z);
  if (nz === 1) return 2 * 9 + (1 - y) * 3 + (x + 1);
  if (ny === -1) return 3 * 9 + (1 - z) * 3 + (x + 1);
  if (nx === -1) return 4 * 9 + (1 - y) * 3 + (z + 1);
  return 5 * 9 + (1 - y) * 3 + (1 - x);
}
// Rotation matrices as functions on (x, y, z): identity, +90 about x,
// +90 about z. Each sends the U/D pair to a different opposite pair.
const ROTATIONS = [
  (x, y, z) => [x, y, z],
  (x, y, z) => [x, -z, y], // U -> F
  (x, y, z) => [-y, x, z], // U -> L, R -> U
];
// For each rotation: perm[i] = destination index of facelet i, and
// faceMap[rotatedFace] = original face whose turn it is.
const ROT_PERM = [];
const ROT_FACE_MAP = [];
const ROT_SIGMA = []; // colour renaming that restores standard centres
for (const rot of ROTATIONS) {
  const perm = new Array(54);
  for (let face = 0; face < 6; face++) {
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      const [x, y, z, nx, ny, nz] = faceletXYZ(face, r, c);
      const [x2, y2, z2] = rot(x, y, z);
      const [nx2, ny2, nz2] = rot(nx, ny, nz);
      perm[face * 9 + r * 3 + c] = xyzToFacelet(x2, y2, z2, nx2, ny2, nz2);
    }
  }
  ROT_PERM.push(perm);
  const inv = new Array(54);
  for (let i = 0; i < 54; i++) inv[perm[i]] = i;
  const faceMap = new Array(6);
  for (let f = 0; f < 6; f++) {
    const centre = inv[f * 9 + 4];
    faceMap[f] = (centre / 9) | 0;
  }
  ROT_FACE_MAP.push(faceMap);
  // sigma[faceMap[f]] = f: the letter now at centre f is renamed back
  // to f, so the relabelled string has standard centres and is a
  // genuine cube string in the rotated frame.
  const sigma = new Array(6);
  for (let f = 0; f < 6; f++) sigma[faceMap[f]] = f;
  ROT_SIGMA.push(sigma);
}
function rotateString(s, k) {
  const perm = ROT_PERM[k];
  const sigma = ROT_SIGMA[k];
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = FACES[sigma[FACES.indexOf(s[i])]];
  return out.join('');
}
function mapMovesBack(moves, k) {
  const fm = ROT_FACE_MAP[k];
  return moves.map((m) => fm[(m / 3) | 0] * 3 + (m % 3));
}

// --- coordinate move tables ----------------------------------------------
const N_FLIP = 2048, N_TWIST = 2187, N_SLICE = 495;
let FLIP_MOVE, TWIST_MOVE, SLICE_MOVE;
let CORNER_MOVE, EDGE8_MOVE, SLICE2_MOVE;
let P1A, P1B, P2A, P2B;

function buildCoordTables() {
  FLIP_MOVE = new Int32Array(N_FLIP * 18);
  TWIST_MOVE = new Int32Array(N_TWIST * 18);
  SLICE_MOVE = new Int32Array(N_SLICE * 18);
  for (let idx = 0; idx < N_FLIP; idx++) {
    const st = solvedState();
    let v = idx, parity = 0;
    for (let i = 10; i >= 0; i--) { st[3][i] = v & 1; parity += v & 1; v >>= 1; }
    st[3][11] = (2 - (parity % 2)) % 2;
    for (let m = 0; m < 18; m++) {
      const c = [st[0].slice(), st[1].slice(), st[2].slice(), st[3].slice()];
      applyMove(c, m);
      FLIP_MOVE[idx * 18 + m] = flipIndex(c[3]);
    }
  }
  for (let idx = 0; idx < N_TWIST; idx++) {
    const st = solvedState();
    let v = idx, parity = 0;
    for (let i = 6; i >= 0; i--) { st[1][i] = v % 3; parity += v % 3; v = (v / 3) | 0; }
    st[1][7] = (3 - (parity % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const c = [st[0].slice(), st[1].slice(), st[2].slice(), st[3].slice()];
      applyMove(c, m);
      TWIST_MOVE[idx * 18 + m] = twistIndex(c[1]);
    }
  }
  for (let idx = 0; idx < N_SLICE; idx++) {
    const pos = combUnrank(4, idx);
    const st = solvedState();
    const rest = [];
    for (let i = 0; i < 12; i++) if (!pos.includes(i)) rest.push(i);
    for (let k = 0; k < 4; k++) st[2][pos[k]] = 8 + k;
    for (let k = 0; k < 8; k++) st[2][rest[k]] = k;
    for (let m = 0; m < 18; m++) {
      const c = [st[0].slice(), st[1].slice(), st[2].slice(), st[3].slice()];
      applyMove(c, m);
      SLICE_MOVE[idx * 18 + m] = sliceCombIndex(c[2]);
    }
  }
}

const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const P2_FACE = P2_MOVES.map((m) => (m / 3) | 0);
const P2_FLIPS_PARITY = P2_MOVES.map((m) => (m % 3) === 1 ? 0 : 1);
const P2_SET = new Uint8Array(18);
for (const m of P2_MOVES) P2_SET[m] = 1;

function buildPhase2Tables() {
  CORNER_MOVE = new Int32Array(40320 * 10);
  EDGE8_MOVE = new Int32Array(40320 * 10);
  SLICE2_MOVE = new Int32Array(24 * 10);
  for (let idx = 0; idx < 40320; idx++) {
    const perm = permUnrank(8, idx);
    const st = solvedState();
    st[0] = perm.slice();
    for (let j = 0; j < 10; j++) {
      const c = [st[0].slice(), st[1].slice(), st[2].slice(), st[3].slice()];
      applyMove(c, P2_MOVES[j]);
      CORNER_MOVE[idx * 10 + j] = permRank(c[0]);
    }
  }
  for (let idx = 0; idx < 40320; idx++) {
    const perm = permUnrank(8, idx);
    const st = solvedState();
    for (let i = 0; i < 8; i++) st[2][i] = perm[i];
    for (let j = 0; j < 10; j++) {
      const c = [st[0].slice(), st[1].slice(), st[2].slice(), st[3].slice()];
      applyMove(c, P2_MOVES[j]);
      EDGE8_MOVE[idx * 10 + j] = permRank(c[2].slice(0, 8));
    }
  }
  for (let idx = 0; idx < 24; idx++) {
    const perm = permUnrank(4, idx);
    const st = solvedState();
    for (let i = 0; i < 4; i++) st[2][8 + i] = 8 + perm[i];
    for (let j = 0; j < 10; j++) {
      const c = [st[0].slice(), st[1].slice(), st[2].slice(), st[3].slice()];
      applyMove(c, P2_MOVES[j]);
      SLICE2_MOVE[idx * 10 + j] = permRank(c[2].slice(8, 12).map((x) => x - 8));
    }
  }
}

function bfsTable(size, seed, nextFn, nMoves) {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[seed] = 0;
  queue[tail++] = seed;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    for (let m = 0; m < nMoves; m++) {
      const nxt = nextFn(cur, m);
      if (dist[nxt] === 255) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}

function buildPruningTables() {
  P1A = bfsTable(N_FLIP * N_SLICE, SLICE_SOLVED, (i, m) => {
    const flip = (i / N_SLICE) | 0, slice = i % N_SLICE;
    return FLIP_MOVE[flip * 18 + m] * N_SLICE + SLICE_MOVE[slice * 18 + m];
  }, 18);
  P1B = bfsTable(N_TWIST * N_SLICE, SLICE_SOLVED, (i, m) => {
    const twist = (i / N_SLICE) | 0, slice = i % N_SLICE;
    return TWIST_MOVE[twist * 18 + m] * N_SLICE + SLICE_MOVE[slice * 18 + m];
  }, 18);
  P2A = bfsTable(40320 * 24, 0, (i, j) => {
    const corner = (i / 24) | 0, slice = i % 24;
    return CORNER_MOVE[corner * 10 + j] * 24 + SLICE2_MOVE[slice * 10 + j];
  }, 10);
  P2B = bfsTable(40320 * 24, 0, (i, j) => {
    const edge = (i / 24) | 0, slice = i % 24;
    return EDGE8_MOVE[edge * 10 + j] * 24 + SLICE2_MOVE[slice * 10 + j];
  }, 10);
}

// --- the search ----------------------------------------------------------
function allowed(face, lastFace) {
  if (lastFace === 6) return true;
  if (face === lastFace) return false;
  if (lastFace >= 3 && face === lastFace - 3) return false;
  return true;
}

// Preallocated successor scratch: [depth][move].
const MAXD = 40;
const S1F = new Int32Array(MAXD * 18), S1T = new Int32Array(MAXD * 18), S1S = new Int32Array(MAXD * 18), S1H = new Int8Array(MAXD * 18);
const S2C = new Int32Array(MAXD * 10), S2E = new Int32Array(MAXD * 10), S2S = new Int32Array(MAXD * 10), S2H = new Int8Array(MAXD * 10);

function solveCube(start, nodeBudget, maxLen, leafCap, leafTry, leafCapNodes) {
  const flip0 = flipIndex(start[3]);
  const twist0 = twistIndex(start[1]);
  const slice0 = sliceCombIndex(start[2]);
  const path = new Int8Array(40);
  let best = null;
  let bestLen = maxLen + 1;
  let nodes = 0;
  let stop = false;
  let leafNodes = 0;
  let leafAbort = false;

  function phase2(depth, togo, corner, edge8, sliceP, parity, lastFace) {
    nodes++;
    if (nodes > nodeBudget) { stop = true; return false; }
    leafNodes++;
    if (leafNodes > leafCapNodes) { leafAbort = true; return false; }
    if (togo === 0) return corner === 0 && edge8 === 0 && sliceP === 0 && parity === 0;
    const h = Math.max(P2A[corner * 24 + sliceP], P2B[edge8 * 24 + sliceP]);
    if (h > togo) return false;
    const base = depth * 10;
    let hmax = 0;
    for (let j = 0; j < 10; j++) {
      const face = P2_FACE[j];
      if (!allowed(face, lastFace)) { S2H[base + j] = -1; continue; }
      const nc = CORNER_MOVE[corner * 10 + j];
      const ne = EDGE8_MOVE[edge8 * 10 + j];
      const ns = SLICE2_MOVE[sliceP * 10 + j];
      S2C[base + j] = nc; S2E[base + j] = ne; S2S[base + j] = ns;
      const hj = Math.max(P2A[nc * 24 + ns], P2B[ne * 24 + ns]);
      S2H[base + j] = hj;
      if (hj > hmax) hmax = hj;
    }
    for (let level = 0; level <= hmax; level++) {
      for (let j = 0; j < 10; j++) {
        if (S2H[base + j] !== level) continue;
        path[depth] = P2_MOVES[j];
        if (phase2(depth + 1, togo - 1, S2C[base + j], S2E[base + j], S2S[base + j], parity ^ P2_FLIPS_PARITY[j], P2_FACE[j])) return true;
        if (stop || leafAbort) return false;
      }
    }
    return false;
  }

  function solveLeaf(leaf) {
    for (let i = 0; i < leaf.d1; i++) path[i] = leaf.path[i];
    const lastFace = leaf.d1 === 0 ? 6 : (path[leaf.d1 - 1] / 3) | 0;
    for (let d2 = leaf.h2; leaf.d1 + d2 < bestLen; d2++) {
      leafNodes = 0;
      leafAbort = false;
      if (phase2(leaf.d1, d2, leaf.corner, leaf.edge8, leaf.sliceP, leaf.parity, lastFace)) {
        best = Array.from(path.subarray(0, leaf.d1 + d2));
        bestLen = leaf.d1 + d2;
        return;
      }
      if (stop) return;
    }
  }

  function enumPhase1(depth, togo, flip, twist, slice, lastFace, leaves) {
    nodes++;
    if (nodes > nodeBudget) { stop = true; return; }
    if (leaves.length >= leafCap) return;
    if (togo === 0) {
      if (flip === 0 && twist === 0 && slice === SLICE_SOLVED &&
        (depth === 0 || !P2_SET[path[depth - 1]])) {
        const st = [start[0].slice(), start[1].slice(), start[2].slice(), start[3].slice()];
        for (let i = 0; i < depth; i++) applyMove(st, path[i]);
        const corner = permRank(st[0]);
        const edge8 = permRank(st[2].slice(0, 8));
        const sliceP = permRank(st[2].slice(8, 12).map((x) => x - 8));
        const parity = parityOf(st[0]);
        const h2 = Math.max(P2A[corner * 24 + sliceP], P2B[edge8 * 24 + sliceP]);
        if (depth + h2 < bestLen) {
          leaves.push({ d1: depth, path: Array.from(path.subarray(0, depth)), corner, edge8, sliceP, parity, h2 });
        }
      }
      return;
    }
    const h = Math.max(P1A[flip * N_SLICE + slice], P1B[twist * N_SLICE + slice]);
    if (h > togo) return;
    const base = depth * 18;
    let hmax = 0;
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (!allowed(face, lastFace)) { S1H[base + m] = -1; continue; }
      const nf = FLIP_MOVE[flip * 18 + m];
      const nt = TWIST_MOVE[twist * 18 + m];
      const ns = SLICE_MOVE[slice * 18 + m];
      S1F[base + m] = nf; S1T[base + m] = nt; S1S[base + m] = ns;
      const hj = Math.max(P1A[nf * N_SLICE + ns], P1B[nt * N_SLICE + ns]);
      S1H[base + m] = hj;
      if (hj > hmax) hmax = hj;
    }
    for (let level = 0; level <= hmax; level++) {
      for (let m = 0; m < 18; m++) {
        if (S1H[base + m] !== level) continue;
        path[depth] = m;
        enumPhase1(depth + 1, togo - 1, S1F[base + m], S1T[base + m], S1S[base + m], (m / 3) | 0, leaves);
        if (stop || leaves.length >= leafCap) return;
      }
    }
  }

  const h1 = Math.max(P1A[flip0 * N_SLICE + slice0], P1B[twist0 * N_SLICE + slice0]);
  for (let d1 = h1; d1 < bestLen && !stop; d1++) {
    const leaves = [];
    enumPhase1(0, d1, flip0, twist0, slice0, 6, leaves);
    if (stop) break;
    leaves.sort((a, b) => (a.h2 - b.h2) || (a.d1 - b.d1));
    const tried = leaves.slice(0, leafTry);
    for (const leaf of tried) {
      solveLeaf(leaf);
      if (stop) break;
    }
    if (DEBUG) console.error(`d1=${d1} leaves=${leaves.length} tried=${tried.length} bestLen=${bestLen} nodes=${nodes}`);
    if (bestLen <= 15) break;
  }
  return { moves: best, nodes, h1 };
}

function solveFacelets(text, budgetPerOrientation) {
  let bestMoves = null;
  for (let k = 0; k < 3; k++) {
    const rotated = k === 0 ? text : rotateString(text, k);
    const start = fromFacelets(rotated);
    if (start === null) return null;
    const r = solveCube(start, budgetPerOrientation, 22, 800, 120, 40000);
    if (DEBUG) console.error(`orient=${k} h1=${r.h1} nodes=${r.nodes} len=${r.moves ? r.moves.length : null}`);
    if (r.moves !== null) {
      const mapped = k === 0 ? r.moves : mapMovesBack(r.moves, k);
      if (bestMoves === null || mapped.length < bestMoves.length) bestMoves = mapped;
      if (bestMoves.length <= 15) break;
    }
  }
  return bestMoves;
}

// --- driver --------------------------------------------------------------
buildCoordTables();
buildPhase2Tables();
buildPruningTables();

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const BUDGET_PER_ORIENTATION = 1500000;
for (const id of readdirSync(IN_DIR).sort()) {
  const text = readFileSync(join(IN_DIR, id, 'cube.txt'), 'utf8').trim();
  let moves = solveFacelets(text, BUDGET_PER_ORIENTATION);
  if (moves === null) {
    // Fallback: one orientation, wider search.
    const start = fromFacelets(text);
    if (start !== null) {
      const r = solveCube(start, BUDGET_PER_ORIENTATION * 3, 26, 1200, 200, 120000);
      moves = r.moves;
      if (DEBUG) console.error(id, 'fallback len', moves ? moves.length : null);
    }
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'),
    (moves ?? []).map((m) => MOVE_NAMES[m]).join(' ') + '\n');
}
