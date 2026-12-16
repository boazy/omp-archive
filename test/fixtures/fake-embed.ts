/**
 * A deterministic stand-in for the embedding model, for offline tests. Words in the same invented
 * concept group share a direction, so texts with no word in common can still be close; every other
 * word adds a weaker direction of its own. A shared component keeps unrelated texts mildly similar,
 * as real models do. Passages longer than 40 words are split into overlapping chunks.
 */

const groups = [
  ["chair", "chairs", "seat", "seating", "stool", "stuhl", "silla", "armchair"],
  ["bought", "purchased", "purchase", "ordered", "order", "buy", "gekauft", "compré", "settle", "settled"],
  ["database", "databases", "postgres", "postgresql", "sqlite", "datenbank", "storage"],
  ["freeze", "freezing", "froze", "hang", "hung", "blocked", "stall", "unresponsive"],
  ["electricity", "power", "energy", "bill", "strom"],
  ["kettle", "teapot", "boiler"],
];
const concept = new Map(groups.flatMap((words, g) => words.map(w => [w, `group-${g}`])));

export const DIMENSIONS = 384;

function direction(name: string): Float64Array {
  let seed = 2166136261;
  for (const ch of name) seed = Math.imul(seed ^ ch.charCodeAt(0), 16777619) >>> 0;
  const v = new Float64Array(DIMENSIONS);
  for (let i = 0; i < DIMENSIONS; i++) {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    v[i] = seed / 2 ** 32 - 0.5;
  }
  return v;
}

function vector(words: string[]): Float32Array {
  const sum = direction("shared-background").map(x => x * 2.5);
  for (const word of words) {
    const c = concept.get(word);
    const d = direction(c ?? `word-${word}`);
    const weight = c ? 3 : 1;
    for (let i = 0; i < DIMENSIONS; i++) sum[i] += d[i] * weight;
  }
  let norm = 0;
  for (const x of sum) norm += x * x;
  return Float32Array.from(sum, x => x / Math.sqrt(norm));
}

const tokens = (text: string) => text.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean);

export function fakeEmbed(kind: "query" | "passage", text: string): Float32Array {
  const words = tokens(text);
  if (kind === "query" || words.length <= 40) return vector(words);
  const chunks: Float32Array[] = [];
  for (let from = 0; ; from += 35) {
    chunks.push(vector(words.slice(from, from + 40)));
    if (from + 40 >= words.length) break;
  }
  const all = new Float32Array(chunks.length * DIMENSIONS);
  chunks.forEach((c, i) => all.set(c, i * DIMENSIONS));
  return all;
}
