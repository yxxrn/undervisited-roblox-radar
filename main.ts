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
  snapshot_date: string;
  games: Game[];
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function scoreGame(g: Game): number {
  const d = g.daily_visits;
  const n = d.length;
  if (n === 0) return 0;
  const last = d[n - 1] ?? 0;
  const prev3 = d.slice(Math.max(0, n - 3));
  const avg3 = prev3.reduce((a, b) => a + b, 0) / prev3.length;
  const early = d.slice(0, Math.max(1, Math.floor(n / 2)));
  const avgEarly = early.reduce((a, b) => a + b, 0) / early.length;
  const growth = (avg3 + 1) / (avgEarly + 1);
  const favRate = g.visits > 0 ? g.favorites / g.visits : 0;
  const projected = g.visits + avg3 * 30 * Math.min(4, Math.max(0.5, growth)) * (0.7 + favRate * 4) * (0.7 + g.avg_session_min / 20);
  return projected + last * 0.01;
}

function rankSnapshot(snap: Snapshot): string[] {
  const eligible = snap.games.filter((g) => g.visits < 25000);
  const scored = eligible
    .map((g) => ({ id: g.id, score: scoreGame(g) }))
    .filter((x) => x.score >= 100000)
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
  return scored.slice(0, 10).map((x) => x.id);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
const files = readdirSync(INPUT_DIR)
  .filter((f) => f.endsWith('.in'))
  .sort();

for (const file of files) {
  const raw = readFileSync(join(INPUT_DIR, file), 'utf8').replace(/^\uFEFF/, '');
  const snap = JSON.parse(raw) as Snapshot;
  const ranked = rankSnapshot(snap);
  const outName = `${file.slice(0, -3)}.out`;
  writeFileSync(join(OUTPUT_DIR, outName), `${JSON.stringify({ ranked })}\n`);
}
