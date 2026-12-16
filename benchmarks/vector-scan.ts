#!/usr/bin/env -S bun --no-env-file
/**
 * Scan throughput of the semantic index on seeded random vectors: no model, no archive, no private
 * data. Writes generation files to a temporary directory and removes them.
 *
 *   bun benchmarks/vector-scan.ts [rows ...]        # default: 10000 100000
 *
 * Random vectors measure speed, memory and disk only; retrieval quality needs real embeddings
 * (see benchmarks/semantic.toml).
 */
import { mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Precision } from "../src/config";
import { encodeGeneration, RowBuilder, topK, VectorFile } from "../src/vectors";

const dimensions = 384;
const sizes = process.argv.slice(2).map(Number).filter(n => n > 0);
const dir = mkdtempSync(join(tmpdir(), "ompa-scan-"));
let seed = 12345;
const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32) - 0.5;
const unit = () => {
  const v = Float32Array.from({ length: dimensions }, random);
  const n = Math.hypot(...v);
  return v.map(x => x / n);
};
const median = (xs: number[]) => xs.sort((a, b) => a - b)[xs.length >> 1];

try {
  for (const rows of sizes.length ? sizes : [10_000, 100_000]) {
    const vectors = Array.from({ length: rows }, unit);
    const queries = Array.from({ length: 15 }, unit);
    const all = Int32Array.from({ length: rows }, (_, i) => i);
    const keys = Array.from({ length: rows }, (_, i) => i + 1);
    let reference: number[][] = [];
    for (const precision of ["fp32", "fp16", "int8"] as Precision[]) {
      const started = performance.now();
      const builder = new RowBuilder(precision, dimensions, rows);
      for (const v of vectors) builder.add(v);
      const encodeMs = performance.now() - started;
      const file = join(dir, `${rows}-${precision}.vec`);
      writeFileSync(file, Buffer.concat(encodeGeneration({ profileHash: "scan", archive: "scan", projection: 1, generation: 1, created: 0 }, builder,
        { factKeys: Int32Array.from(keys), factRows: all, sessionKeys: new Int32Array(0), sessionRows: new Int32Array(0), sessionIds: [] })));
      for (const mode of ["auto", "buffered"] as const) {
        const opened = performance.now();
        const index = VectorFile.open(file, mode);
        const openMs = performance.now() - opened;
        const times: number[] = [];
        const ranking: number[] = [];
        const tops: number[][] = [];
        for (const q of queries) {
          const t = performance.now();
          const scores = index.score(q, all);
          const scored = performance.now();
          tops.push(topK(keys, scores, 100, (a, b) => a - b).map(r => r.key));
          ranking.push(performance.now() - scored);
          times.push(scored - t);
        }
        if (precision === "fp32" && mode === "auto") reference = tops;
        const overlap = tops.reduce((s, top, i) => s + top.filter(k => reference[i].includes(k)).length / 100, 0) / tops.length;
        console.log(JSON.stringify({
          rows, precision, mode: mode === "auto" ? "mmap" : "buffered", bytes: statSync(file).size,
          encodeMs: Math.round(encodeMs), openMs: Number(openMs.toFixed(2)), medianScoreMs: Number(median(times).toFixed(2)),
          medianTop100Ms: Number(median(ranking).toFixed(2)),
          top100OverlapWithFp32: Number(overlap.toFixed(4)), rssMiB: Math.round(process.memoryUsage().rss / 1048576),
        }));
        index.close();
      }
    }
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
