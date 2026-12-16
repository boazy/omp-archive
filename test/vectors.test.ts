import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type Documents, encodeGeneration, InvalidIndex, quantize, RowBuilder, rowBytes, topK, VectorFile } from "../src/vectors";
import type { Precision } from "../src/config";

const dir = mkdtempSync(join(tmpdir(), "ompa-vectors-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** A seeded unit vector. */
function unit(seed: number, d = 384) {
  let s = seed * 2654435761 >>> 0;
  const v = new Float32Array(d);
  let n = 0;
  for (let i = 0; i < d; i++) {
    s = (s * 1103515245 + 12345) >>> 0;
    v[i] = (s / 2 ** 32) - 0.5;
    n += v[i] * v[i];
  }
  return v.map(x => x / Math.sqrt(n));
}

const dot = (a: Float32Array, b: Float32Array) => a.reduce((s, x, i) => s + x * b[i], 0);
const meta = { profileHash: "p", archive: "a", projection: 1, generation: 1, created: 0 };
const docs = (rows: number): Documents => ({
  factKeys: Int32Array.from({ length: rows }, (_, i) => i + 1), factRows: Int32Array.from({ length: rows }, (_, i) => i),
  sessionKeys: new Int32Array(0), sessionRows: new Int32Array(0), sessionIds: [],
});

test("INT8 quantization is symmetric per row, rounds halves away from zero and rejects zero rows", () => {
  // With max |v| = 127 the scale is exactly 1, so ±0.5 and 63.5 are exact ties.
  const v = Float32Array.from([127, -63.5, 32, -0.5, 0.5]);
  const q = new Int8Array(5);
  const inv = quantize(v, q);
  expect([...q]).toEqual([127, -64, 32, -1, 1]);
  expect(inv).toBeCloseTo(1 / Math.sqrt(127 ** 2 + 64 ** 2 + 32 ** 2 + 2), 6);
  expect(() => quantize(new Float32Array(5), q)).toThrow("zero");
  expect(rowBytes("int8", 384)).toBe(388);
});

test("every precision round-trips through a file and scores like float32 cosine, mapped or buffered", () => {
  const query = unit(999);
  const vectors = Array.from({ length: 300 }, (_, i) => unit(i));
  for (const precision of ["fp32", "fp16", "int8"] as Precision[]) {
    const rows = new RowBuilder(precision, 384, 4);
    for (const v of vectors) rows.add(v);
    const file = join(dir, `${precision}.vec`);
    writeFileSync(file, Buffer.concat(encodeGeneration(meta, rows, docs(vectors.length))));
    const all = Int32Array.from(vectors.keys());
    const mapped = VectorFile.open(file);
    const buffered = VectorFile.open(file, "buffered");
    expect(mapped.verifyChecksum()).toBe(true);
    expect(buffered.verifyChecksum(file)).toBe(true);
    const a = mapped.score(query, all);
    const b = buffered.score(query, all);
    const tolerance = { fp32: 1e-6, fp16: 2e-3, int8: 1e-2 }[precision];
    for (let i = 0; i < vectors.length; i++) {
      expect(Math.abs(a[i] - dot(query, vectors[i]))).toBeLessThan(tolerance);
      expect(b[i]).toBe(a[i]);
    }
    // A subset scores the same rows identically.
    const some = Int32Array.from([3, 77, 250]);
    expect([...mapped.score(query, some)]).toEqual([a[3], a[77], a[250]]);
    expect([...mapped.docs.factKeys.slice(0, 3)]).toEqual([1, 2, 3]);
    mapped.close();
    buffered.close();
  }
});

test("down-conversion copies or derives rows without inference", () => {
  const rows = new RowBuilder("fp32", 384);
  rows.add(unit(1));
  const file = VectorFile.fromBytes(new Uint8Array(Buffer.concat(encodeGeneration(meta, rows, docs(1)))));
  const int8 = new RowBuilder("int8", 384);
  int8.copy(file, 0);
  const reread = VectorFile.fromBytes(new Uint8Array(Buffer.concat(encodeGeneration(meta, int8, docs(1)))));
  expect(reread.score(unit(1), Int32Array.of(0))[0]).toBeGreaterThan(0.999);
});

test("damaged, truncated and foreign files are rejected before any row is read", () => {
  const rows = new RowBuilder("int8", 384);
  rows.add(unit(1));
  rows.add(unit(2));
  const bytes = new Uint8Array(Buffer.concat(encodeGeneration(meta, rows, docs(2))));
  expect(() => VectorFile.fromBytes(bytes.subarray(0, bytes.byteLength - 100))).toThrow(InvalidIndex);
  expect(() => VectorFile.fromBytes(new TextEncoder().encode("not an index at all, just text"))).toThrow(InvalidIndex);
  const flipped = bytes.slice();
  flipped[flipped.byteLength - 600] ^= 0xff;
  expect(VectorFile.fromBytes(flipped).verifyChecksum()).toBe(false);
  const badRows = new Uint8Array(Buffer.concat(encodeGeneration(meta, rows, { ...docs(2), factRows: Int32Array.of(0, 9) })));
  expect(() => VectorFile.fromBytes(badRows)).toThrow("document table");
});

test("top-k keeps the best scores and breaks ties by key", () => {
  const keys = [5, 1, 4, 2, 3];
  const scores = [0.5, 0.9, 0.9, 0.1, 0.9];
  expect(topK(keys, scores, 3, (a, b) => a - b).map(r => r.key)).toEqual([1, 3, 4]);
  expect(topK(keys, scores, 10, (a, b) => a - b, i => keys[i] === 1).map(r => r.key)).toEqual([3, 4, 5, 2]);
  expect(topK(keys, scores, 0, (a, b) => a - b)).toEqual([]);
});
