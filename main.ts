import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface ParsedGame {
  id: string;
  visits: number;
  favorites: number;
  sess: number;
  age: number;
  L: number;
  stt: number;
  yMean: number;
  slope: number;
  rstd: number;
  firstLog: number;
  maxJump: number;
  allPos: boolean;
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const SIGMA_DAY = 0.2;
const SIGMA_RES = 0.4837;
const PHYS = [-0.09093, 0.59548, 0.69886, 2.61746, 0.94405, 0.40031] as const;

// Regimes ordered: [none, quiet, normal, viral]
const REG_MU = [-0.0028, 0.14523] as const;
const REG_SD = [0.01842, 0.0705] as const;
const REG_CENTERS = [
  [-0.02538, 0.05803],
  [-0.01055, 0.11045],
  [-0.00031, 0.1639],
  [0.02506, 0.24856],
] as const;
const GROW_PRIORS = [
  [0.06282, 0.025],
  [0.08643, 0.02585],
  [0.11077, 0.03865],
  [0.13902, 0.05186],
] as const;
const REG_RANGES = [
  [0, 0],
  [2, 4],
  [4, 8],
  [11, 18],
] as const;

// Archetype likelihood stats [mean, std] for [grow, fade, flat]
const INIT_6_14 = [
  [4.5677, 1.1888],
  [6.5491, 0.9169],
  [5.1345, 1.5243],
] as const;
const NL_INIT = [
  [5.4752, 1.0047],
  [6.135, 1.0425],
  [5.6349, 0.9921],
] as const;
const NL_STAY = [
  [0.5744, 0.6271],
  [-0.2641, 0.9858],
  [-0.0363, 0.8557],
] as const;

const W_RANK = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
const IDCG = W_RANK.reduce<number[]>((acc, w) => {
  acc.push((acc[acc.length - 1] ?? 0) + w);
  return acc;
}, []);

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function normCdf(x: number): number {
  const z = x / Math.SQRT2;
  const a = Math.abs(z);
  const t = 1 / (1 + 0.3275911 * a);
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
    t *
    Math.exp(-a * a);
  return 0.5 * (1 + (z < 0 ? -1 : 1) * (1 - poly));
}

function logPdf(x: number, mu: number, sd: number): number {
  const z = (x - mu) / sd;
  return -0.5 * z * z - Math.log(sd) - 0.9189385332;
}

function simLogMult(gRate: number, plat: number, stay: number, age: number): number {
  const [c0, cP, cG, a0, aS, aA] = PHYS;
  const tau = Math.exp(clamp(a0 + aS * stay + aA * (age / 30), -1.5, 5.5));
  const lv = new Float64Array(30);
  let maxLv = -Infinity;
  for (let t = 1; t <= 30; t++) {
    const v = clamp(cG * gRate * tau * (1 - Math.exp(-t / tau)) + cP * plat * t, -18, 18);
    lv[t - 1] = v;
    if (v > maxLv) maxLv = v;
  }
  let sumExp = 0;
  for (let i = 0; i < 30; i++) sumExp += Math.exp(lv[i] - maxLv);
  return c0 + maxLv + Math.log(sumExp / 30);
}

function parseGame(g: Game): ParsedGame {
  const dv = g.daily_visits;
  const age = Math.max(1, g.days_since_release);
  const start = Math.max(0, dv.length - age);
  const L = dv.length - start;
  const y = new Float64Array(L);
  let ySum = 0;
  let allPos = L > 0;
  for (let i = 0; i < L; i++) {
    const v = dv[start + i] ?? 0;
    if (v <= 0) allPos = false;
    const ly = Math.log(v > 1 ? v : 1);
    y[i] = ly;
    ySum += ly;
  }
  const yMean = L > 0 ? ySum / L : 0;
  let stt = 0;
  let slope = 0;
  let rstd = 0;
  let maxJump = 0;
  if (L >= 2) {
    const tMean = (L - 1) * 0.5;
    let num = 0;
    for (let i = 0; i < L; i++) {
      const tc = i - tMean;
      stt += tc * tc;
      num += tc * (y[i] - yMean);
      if (i > 0) {
        const diff = y[i] - y[i - 1];
        if (diff > maxJump) maxJump = diff;
      }
    }
    slope = num / stt;
    let sse = 0;
    for (let i = 0; i < L; i++) {
      const err = y[i] - (yMean + slope * (i - tMean));
      sse += err * err;
    }
    rstd = Math.sqrt(sse / L);
  }
  return {
    id: g.id,
    visits: g.visits,
    favorites: g.favorites,
    sess: g.avg_session_min,
    age,
    L,
    stt,
    yMean,
    slope,
    rstd,
    firstLog: L > 0 ? y[0] : 0,
    maxJump,
    allPos,
  };
}

function inferRegime(plat: number, top5: number, nGames: number): number[] {
  if (nGames < 30) return [0, 0, 0.5, 0.5];
  const x0 = (plat - REG_MU[0]) / REG_SD[0];
  const x1 = (top5 - REG_MU[1]) / REG_SD[1];
  const ls = [0, 0, 0, 0];
  let maxS = -Infinity;
  for (let r = 0; r < 4; r++) {
    const d0 = x0 - (REG_CENTERS[r][0] - REG_MU[0]) / REG_SD[0];
    const d1 = x1 - (REG_CENTERS[r][1] - REG_MU[1]) / REG_SD[1];
    ls[r] = (-0.5 * (d0 * d0 + d1 * d1)) / (0.15 * 0.15);
    if (ls[r] > maxS) maxS = ls[r];
  }
  const post = ls.map((s) => Math.exp(s - maxS));
  const sum = post[0] + post[1] + post[2] + post[3];
  return post.map((v) => v / sum);
}

function pbStep(pmf: Float64Array, p: number): Float64Array {
  const n = pmf.length;
  const nxt = new Float64Array(n);
  const q = 1 - p;
  nxt[0] = pmf[0] * q;
  for (let m = 1; m < n; m++) nxt[m] = pmf[m] * q + pmf[m - 1] * p;
  nxt[n - 1] += pmf[n - 1] * p;
  return nxt;
}

function chooseOptimalK(probs: number[], post: number[]): number {
  if (post[0] > 0.5 || probs.length === 0) return 0;
  const K = Math.min(10, probs.length);
  if (post[3] > 0.85) return K;

  const M = 24;
  let tail = new Float64Array(M + 1);
  tail[0] = 1;
  for (let j = K; j < probs.length; j++) {
    tail = pbStep(tail, clamp(probs[j], 1e-6, 1 - 1e-6));
  }

  let tot = tail;
  for (let j = 0; j < K; j++) {
    tot = pbStep(tot, clamp(probs[j], 1e-6, 1 - 1e-6));
  }

  const wM = new Float64Array(M + 1);
  for (let r = 1; r < 4; r++) {
    if (post[r] < 1e-5) continue;
    const [lo, hi] = REG_RANGES[r];
    const mask = new Float64Array(M + 1);
    let mass = 0;
    for (let m = lo; m <= Math.min(hi, M); m++) {
      mask[m] = 1;
      mass += tot[m];
    }
    if (mass < 1e-4) {
      const mid = 0.5 * (lo + hi);
      const sd = Math.max(1, 0.5 * (hi - lo));
      mass = 1e-12;
      for (let m = 1; m <= M; m++) {
        const z = (m - mid) / sd;
        mask[m] = Math.exp(-0.5 * z * z);
        mass += tot[m] * mask[m];
      }
    }
    const scale = post[r] / mass;
    for (let m = 1; m <= M; m++) wM[m] += mask[m] * scale;
  }

  const excl: Float64Array[] = [];
  for (let i = 0; i < K; i++) {
    let pmf = tail;
    for (let j = 0; j < K; j++) {
      if (j !== i) pmf = pbStep(pmf, clamp(probs[j], 1e-6, 1 - 1e-6));
    }
    excl.push(pmf);
  }

  let bestK = 1;
  let bestEv = -1;
  for (let k = 1; k <= K; k++) {
    let ev = 0;
    for (let i = 0; i < k; i++) {
      const pmf = excl[i];
      let contrib = 0;
      for (let mEx = 0; mEx <= M; mEx++) {
        const mTot = mEx + 1 < M ? mEx + 1 : M;
        const denomIdx = Math.max(k, Math.min(mTot, 10)) - 1;
        contrib += (pmf[mEx] * wM[mTot]) / IDCG[denomIdx];
      }
      ev += W_RANK[i] * probs[i] * contrib;
    }
    if (ev > bestEv) {
      bestEv = ev;
      bestK = k;
    }
  }
  return bestK;
}

function rankSnapshot(games: Game[]): string[] {
  const parsed = games.map(parseGame);

  let oldSum = 0;
  let oldCnt = 0;
  const cleanSlopes: number[] = [];
  for (const g of parsed) {
    if (g.age >= 60 && g.L >= 10 && g.rstd < 0.35 && g.allPos) {
      oldSum += g.slope;
      oldCnt++;
    }
    if (g.visits < 25000 && g.age >= 7 && g.rstd < 0.35 && g.maxJump < 1.25) {
      cleanSlopes.push(g.slope);
    }
  }
  const plat = oldCnt >= 10 ? oldSum / oldCnt : 0;
  cleanSlopes.sort((a, b) => b - a);
  const topN = Math.min(5, cleanSlopes.length);
  let top5 = 0;
  for (let i = 0; i < topN; i++) top5 += cleanSlopes[i];
  if (topN > 0) top5 /= topN;

  const post = inferRegime(plat, top5, parsed.length);
  if (post[0] > 0.5) return [];

  let muG = 0;
  let sdG = 0;
  for (let r = 0; r < 4; r++) {
    muG += post[r] * GROW_PRIORS[r][0];
    sdG += post[r] * GROW_PRIORS[r][1];
  }

  const scored: { id: string; prob: number }[] = [];
  for (const g of parsed) {
    if (g.visits >= 25000) continue;
    if (g.L >= 6 && (g.rstd > 0.36 || g.maxJump > 1.25)) {
      scored.push({ id: g.id, prob: 1e-4 });
      continue;
    }

    const favRate = (Math.max(0, g.favorites) + 1) / (Math.max(0, g.visits) + 20);
    const stay =
      0.5 *
      ((Math.log(Math.max(favRate, 1e-4)) + 3.174) / 0.606 +
        (Math.log(Math.max(g.sess, 0.5)) - 2.46) / 0.612);
    const rel = g.slope - plat;
    const logNeed = Math.log(Math.max(100000 - g.visits, 1));

    let pGrow = 0;
    let pBrkGrow = 0;
    if (g.age <= 45 && g.L > 0) {
      let lp: number[];
      if (g.age <= 4) {
        lp = [Math.log(0.2), Math.log(0.38), Math.log(0.42)];
        for (let a = 0; a < 3; a++) {
          lp[a] +=
            logPdf(g.firstLog, NL_INIT[a][0], NL_INIT[a][1]) +
            logPdf(stay, NL_STAY[a][0], NL_STAY[a][1]);
        }
      } else if (g.age <= 14) {
        lp = [Math.log(0.28), Math.log(0.42), Math.log(0.3)];
        for (let a = 0; a < 3; a++) {
          lp[a] += logPdf(g.firstLog, INIT_6_14[a][0], INIT_6_14[a][1]);
        }
      } else {
        lp = [Math.log(0.35), Math.log(0.2), Math.log(0.45)];
      }

      if (g.L >= 2 && g.stt > 0) {
        const se2 = (SIGMA_DAY * SIGMA_DAY) / g.stt;
        lp[0] += logPdf(rel, muG, Math.sqrt(sdG * sdG + se2));
        lp[1] += logPdf(rel, -0.085, Math.sqrt(0.045 * 0.045 + se2));
        lp[2] += logPdf(rel, 0, Math.sqrt(0.018 * 0.018 + se2));
      }

      const mx = Math.max(lp[0], lp[1], lp[2]);
      const e0 = Math.exp(lp[0] - mx);
      pGrow = e0 / (e0 + Math.exp(lp[1] - mx) + Math.exp(lp[2] - mx));

      let varG = sdG * sdG;
      let gPost = muG;
      if (g.L >= 2 && g.stt > 0) {
        const po = g.stt / (SIGMA_DAY * SIGMA_DAY);
        const pp = 1 / (sdG * sdG);
        varG = 1 / (po + pp);
        gPost = varG * (po * rel + pp * muG);
      }

      const endLogPost = g.yMean + (gPost + plat) * (g.L - 1) * 0.5;
      const lm = simLogMult(gPost, plat, stay, g.age);
      const dG = (simLogMult(gPost + 0.01, plat, stay, g.age) - lm) / 0.01;
      const muLogFut = endLogPost + Math.log(30) + lm;
      const sens = dG + (g.L - 1) * 0.5;
      const varTot = SIGMA_RES * SIGMA_RES + sens * sens * varG + (SIGMA_DAY * SIGMA_DAY) / g.L;
      pBrkGrow = normCdf((muLogFut - logNeed) / Math.sqrt(varTot));
    }

    const pSlp =
      g.age <= 60
        ? clamp(0.004 * (1 + 0.4 * clamp(stay, -1.5, 2)) * (plat >= -0.015 ? 1 : 0.1), 0, 0.02)
        : 0;
    scored.push({ id: g.id, prob: pGrow * pBrkGrow + (1 - pGrow) * pSlp });
  }

  scored.sort((a, b) => b.prob - a.prob || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (scored.length === 0) return [];
  if (parsed.length < 30 && scored[0].prob < 0.1) return [];

  const k = chooseOptimalK(
    scored.map((x) => x.prob),
    post,
  );
  return scored.slice(0, k).map((x) => x.id);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
for (const file of readdirSync(INPUT_DIR)
  .filter((f) => f.endsWith('.in'))
  .sort()) {
  const raw = readFileSync(join(INPUT_DIR, file), 'utf8').replace(/^\uFEFF/, '');
  const snap = JSON.parse(raw) as { games: Game[] };
  const ranked = rankSnapshot(snap.games);
  writeFileSync(join(OUTPUT_DIR, `${file.slice(0, -3)}.out`), `${JSON.stringify({ ranked })}\n`);
}
