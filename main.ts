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

interface Snapshot {
  games: Game[];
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
  dvFirstLog: number;
  maxJump: number;
  allPos: boolean;
}

type Regime = 'none' | 'quiet' | 'normal' | 'viral';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const SIGMA_DAY = 0.2;
const SIGMA_RES = 0.4837;
const PHYS = [-0.09093, 0.59548, 0.69886, 2.61746, 0.94405, 0.40031] as const;

const REG_MU: readonly [number, number] = [-0.0028, 0.14523];
const REG_SD: readonly [number, number] = [0.01842, 0.0705];
const REG_CENTROIDS: Record<Regime, readonly [number, number]> = {
  none: [-0.02538, 0.05803],
  quiet: [-0.01055, 0.11045],
  normal: [-0.00031, 0.1639],
  viral: [0.02506, 0.24856],
};

const GROW_PRIORS: Record<Regime, readonly [number, number]> = {
  none: [0.06282, 0.025],
  quiet: [0.08643, 0.02585],
  normal: [0.11077, 0.03865],
  viral: [0.13902, 0.05186],
};

const INIT_STATS = {
  grow: [4.5677, 1.1888],
  fade: [6.5491, 0.9169],
  flat: [5.1345, 1.5243],
} as const;

const NL_INIT = {
  grow: [5.4752, 1.0047],
  fade: [6.135, 1.0425],
  flat: [5.6349, 0.9921],
} as const;

const NL_STAY = {
  grow: [0.5744, 0.6271],
  fade: [-0.2641, 0.9858],
  flat: [-0.0363, 0.8557],
} as const;

const REGIMES: readonly Regime[] = ['none', 'quiet', 'normal', 'viral'];

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function normCdf(x: number): number {
  const z = x / Math.SQRT2;
  const sign = z < 0 ? -1 : 1;
  const a = Math.abs(z);
  const t = 1 / (1 + 0.3275911 * a);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
    Math.exp(-a * a);
  return 0.5 * (1 + sign * (1 - poly));
}

function normLogPdf(x: number, mu: number, sd: number): number {
  const z = (x - mu) / sd;
  return -0.5 * z * z - Math.log(sd) - 0.9189385332;
}

function simLogMult(gRate: number, plat: number, stay: number, age: number): number {
  const [c0, cP, cG, a0, aS, aA] = PHYS;
  const tau = Math.exp(clamp(a0 + aS * stay + aA * (age / 30), -1.5, 5.5));
  let maxLv = -Infinity;
  const lv = new Float64Array(30);
  for (let t = 1; t <= 30; t++) {
    const cumG = cG * gRate * tau * (1 - Math.exp(-t / tau));
    const v = clamp(cumG + cP * plat * t, -18, 18);
    lv[t - 1] = v;
    if (v > maxLv) maxLv = v;
  }
  let sumExp = 0;
  for (let i = 0; i < 30; i++) sumExp += Math.exp(lv[i] - maxLv);
  return c0 + maxLv + Math.log(sumExp / 30);
}

function parseGame(g: Game): ParsedGame {
  const dv = g.daily_visits;
  const n = dv.length;
  const age = Math.max(1, g.days_since_release);
  const start = Math.max(0, n - age);
  const L = n - start;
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
    dvFirstLog: L > 0 ? y[0] : 0,
    maxJump,
    allPos,
  };
}

function inferRegime(plat: number, top5: number, nGames: number): Record<Regime, number> {
  if (nGames < 30) {
    return { none: 0, quiet: 0, normal: 0.5, viral: 0.5 };
  }
  const x0 = (plat - REG_MU[0]) / REG_SD[0];
  const x1 = (top5 - REG_MU[1]) / REG_SD[1];
  const logScores: Record<Regime, number> = { none: 0, quiet: 0, normal: 0, viral: 0 };
  let maxScore = -Infinity;
  for (const r of REGIMES) {
    const c = REG_CENTROIDS[r];
    const d0 = x0 - (c[0] - REG_MU[0]) / REG_SD[0];
    const d1 = x1 - (c[1] - REG_MU[1]) / REG_SD[1];
    const s = -0.5 * (d0 * d0 + d1 * d1) / (0.15 * 0.15);
    logScores[r] = s;
    if (s > maxScore) maxScore = s;
  }
  let total = 0;
  const post: Record<Regime, number> = { none: 0, quiet: 0, normal: 0, viral: 0 };
  for (const r of REGIMES) {
    const e = Math.exp(logScores[r] - maxScore);
    post[r] = e;
    total += e;
  }
  for (const r of REGIMES) post[r] /= total;
  return post;
}

function rankSnapshot(snap: Snapshot): string[] {
  const parsed = snap.games.map(parseGame);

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
  if (post.none > 0.5) return [];

  let muG = 0;
  let sdG = 0;
  for (const r of REGIMES) {
    muG += post[r] * GROW_PRIORS[r][0];
    sdG += post[r] * GROW_PRIORS[r][1];
  }

  const scored: { id: string; prob: number }[] = [];
  for (const g of parsed) {
    if (g.visits >= 25000) continue;
    const isSpiker = g.L >= 6 && (g.rstd > 0.36 || g.maxJump > 1.25);
    if (isSpiker) {
      scored.push({ id: g.id, prob: 1e-4 });
      continue;
    }

    const favRate = (g.favorites + 1) / (g.visits + 20);
    const zFav = (Math.log(Math.max(favRate, 1e-4)) + 3.174) / 0.606;
    const zSess = (Math.log(Math.max(g.sess, 0.5)) - 2.46) / 0.612;
    const stay = 0.5 * (zFav + zSess);
    const rel = g.slope - plat;
    const needFut = Math.max(100000 - g.visits, 1);
    const logNeed = Math.log(needFut);

    let pGrow = 0;
    let pBrkGrow = 0;
    if (g.age <= 45 && g.L > 0) {
      let lpG: number;
      let lpF: number;
      let lpFl: number;
      if (g.age <= 4) {
        lpG = Math.log(0.2) + normLogPdf(g.dvFirstLog, NL_INIT.grow[0], NL_INIT.grow[1]) + normLogPdf(stay, NL_STAY.grow[0], NL_STAY.grow[1]);
        lpF = Math.log(0.38) + normLogPdf(g.dvFirstLog, NL_INIT.fade[0], NL_INIT.fade[1]) + normLogPdf(stay, NL_STAY.fade[0], NL_STAY.fade[1]);
        lpFl = Math.log(0.42) + normLogPdf(g.dvFirstLog, NL_INIT.flat[0], NL_INIT.flat[1]) + normLogPdf(stay, NL_STAY.flat[0], NL_STAY.flat[1]);
      } else if (g.age <= 14) {
        lpG = Math.log(0.28) + normLogPdf(g.dvFirstLog, INIT_STATS.grow[0], INIT_STATS.grow[1]);
        lpF = Math.log(0.42) + normLogPdf(g.dvFirstLog, INIT_STATS.fade[0], INIT_STATS.fade[1]);
        lpFl = Math.log(0.3) + normLogPdf(g.dvFirstLog, INIT_STATS.flat[0], INIT_STATS.flat[1]);
      } else {
        lpG = Math.log(0.35);
        lpF = Math.log(0.2);
        lpFl = Math.log(0.45);
      }

      if (g.L >= 2 && g.stt > 0) {
        const se2 = (SIGMA_DAY * SIGMA_DAY) / g.stt;
        lpG += normLogPdf(rel, muG, Math.sqrt(sdG * sdG + se2));
        lpF += normLogPdf(rel, -0.085, Math.sqrt(0.045 * 0.045 + se2));
        lpFl += normLogPdf(rel, 0, Math.sqrt(0.018 * 0.018 + se2));
      }

      const mx = Math.max(lpG, lpF, lpFl);
      const eG = Math.exp(lpG - mx);
      pGrow = eG / (eG + Math.exp(lpF - mx) + Math.exp(lpFl - mx));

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
    const prob = pGrow * pBrkGrow + (1 - pGrow) * pSlp;
    scored.push({ id: g.id, prob });
  }

  scored.sort((a, b) => b.prob - a.prob || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (scored.length === 0) return [];

  let k = 10;
  if (post.viral > 0.85) {
    k = Math.min(10, scored.length);
  } else if (post.quiet > 0.5) {
    k = Math.min(2, scored.length);
  } else {
    k = Math.min(5, scored.length);
  }
  return scored.slice(0, k).map((x) => x.id);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
const files = readdirSync(INPUT_DIR)
  .filter((f) => f.endsWith('.in'))
  .sort();

for (const file of files) {
  const raw = readFileSync(join(INPUT_DIR, file), 'utf8').replace(/^\uFEFF/, '');
  const snap = JSON.parse(raw) as Snapshot;
  const ranked = rankSnapshot(snap);
  writeFileSync(join(OUTPUT_DIR, `${file.slice(0, -3)}.out`), `${JSON.stringify({ ranked })}\n`);
}
