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

/** Two INT8 rows, two facts and two synthetic sessions, as one buffer. */
function sample() {
  const rows = new RowBuilder("int8", 384);
  rows.add(unit(1));
  rows.add(unit(2));
  const documents = { ...docs(2), sessionKeys: Int32Array.of(0, 1), sessionRows: Int32Array.of(0, 1), sessionIds: ["s-alpha", "s-bravo"] };
  return new Uint8Array(Buffer.concat(encodeGeneration(meta, rows, documents)));
}

const headerLength = (bytes: Uint8Array) => new DataView(bytes.buffer, bytes.byteOffset).getUint32(12, true);

/** Replaces the JSON header text in place, leaving the checksum and every section untouched. */
function withHeader(bytes: Uint8Array, text: string) {
  const out = bytes.slice();
  const json = new TextEncoder().encode(text);
  out.fill(0, 48, 48 + headerLength(out));
  out.set(json, 48);
  new DataView(out.buffer).setUint32(12, json.byteLength, true);
  return out;
}

function rewrite(bytes: Uint8Array, mutate: (header: Record<string, any>) => void) {
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(48, 48 + headerLength(bytes))));
  mutate(header);
  return withHeader(bytes, JSON.stringify(header));
}

/** Opens `bytes` in memory, mapped and buffered; each check gets the file and closes it. */
function everyMode(name: string, bytes: Uint8Array, check: (file: VectorFile, path: string) => void) {
  const path = join(dir, name);
  writeFileSync(path, bytes);
  check(VectorFile.fromBytes(bytes), path);
  for (const mode of ["auto", "buffered"] as const) {
    const file = VectorFile.open(path, mode);
    try { check(file, path); } finally { file.close(); }
  }
}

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

test("the checksum covers session IDs, header fields, padding, the checksum field and every section", () => {
  const bytes = sample();
  everyMode("intact.vec", bytes, (file, path) => expect(file.verifyChecksum(path)).toBe(true));

  // Swapping two equal-length session IDs keeps the file well formed but maps chunks to the wrong sessions.
  const text = new TextDecoder().decode(bytes.subarray(48, 48 + headerLength(bytes)));
  const swapped = bytes.slice();
  swapped.set(new TextEncoder().encode(text.replace('"s-alpha","s-bravo"', '"s-bravo","s-alpha"')), 48);
  everyMode("swapped.vec", swapped, (file, path) => {
    expect(file.docs.sessionIds).toEqual(["s-bravo", "s-alpha"]);
    expect(file.verifyChecksum(path)).toBe(false);
  });

  const file = VectorFile.fromBytes(bytes);
  const { vectors, norms, factRows } = file.header.sections;
  const at = {
    metadata: 48 + text.indexOf('"profileHash":"p"') + 15,
    checksum: 20,
    headerPadding: 48 + text.length,
    sectionPadding: norms[0] + norms[1],
    vector: vectors[0] + 100,
    norm: norms[0] + 1,
    documentRow: factRows[0],
  };
  for (const [region, offset] of Object.entries(at)) {
    const damaged = bytes.slice();
    damaged[offset] ^= region === "metadata" || region === "documentRow" ? 0x01 : 0x40;
    everyMode(`${region}.vec`, damaged, (reopened, path) => {
      expect(reopened.verifyChecksum(path)).toBe(false);
    });
  }
});

test("buffered verification reads through the open descriptor and needs the path only after close", () => {
  const path = join(dir, "closed.vec");
  writeFileSync(path, sample());
  const file = VectorFile.open(path, "buffered");
  expect(file.verifyChecksum()).toBe(true);
  file.close();
  expect(file.verifyChecksum(path)).toBe(true);
  expect(() => file.verifyChecksum()).toThrow("closed");
  writeFileSync(path, sample().subarray(0, 40));
  expect(file.verifyChecksum(path)).toBe(false);
});

test("older formats, partial files and trailing bytes are rejected as invalid", () => {
  const bytes = sample();
  const old = bytes.slice();
  new DataView(old.buffer).setUint32(8, 1, true);
  expect(() => VectorFile.fromBytes(old)).toThrow("Unsupported semantic index format 1");
  for (let size = 0; size < bytes.byteLength; size++) {
    expect(() => VectorFile.fromBytes(bytes.subarray(0, size))).toThrow(InvalidIndex);
  }
  const path = join(dir, "partial.vec");
  for (const size of [0, 7, 12, 47, 48, 48 + headerLength(bytes) - 1, 48 + headerLength(bytes), bytes.byteLength - 1]) {
    writeFileSync(path, bytes.subarray(0, size));
    expect(() => VectorFile.open(path, "buffered")).toThrow(InvalidIndex);
  }
  expect(() => VectorFile.fromBytes(new Uint8Array([...bytes, 0]))).toThrow("past its last section");
});

test("malformed headers and section tables are rejected before any row is read", () => {
  const bytes = sample();
  const hugeHeader = bytes.slice();
  new DataView(hugeHeader.buffer).setUint32(12, 0xffffffff, true);
  const cases: Record<string, Uint8Array> = {
    hugeHeader,
    notJson: withHeader(bytes, "{{"),
    array: withHeader(bytes, "[]"),
    invalidUtf8: (() => { const out = withHeader(bytes, '{"archive":"?"}'); out[48 + 12] = 0xff; return out; })(),
    prototypeKey: rewrite(bytes, h => { h.precision = "constructor"; }),
    stringOffset: rewrite(bytes, h => { h.sections.vectors[0] = String(h.sections.vectors[0]); }),
    fractionalLength: rewrite(bytes, h => { h.sections.factKeys[1] += 0.5; }),
    negativeLength: rewrite(bytes, h => { h.sections.sessionKeys[1] = -4; }),
    overlapsHeader: rewrite(bytes, h => { h.sections.vectors[0] = 0; }),
    unaligned: rewrite(bytes, h => { h.sections.norms[0] += 4; }),
    overlapping: rewrite(bytes, h => { h.sections.factRows[0] = h.sections.factKeys[0]; }),
    outOfOrder: rewrite(bytes, h => { [h.sections.factKeys, h.sections.factRows] = [h.sections.factRows, h.sections.factKeys]; }),
    pastEnd: rewrite(bytes, h => { h.sections.sessionRows = [h.sections.sessionRows[0] + 64, 0]; }),
    missingSection: rewrite(bytes, h => { delete h.sections.norms; }),
    extraRows: rewrite(bytes, h => { h.rows = 3; }),
    sessionIdType: rewrite(bytes, h => { h.sessionIds[1] = 7; }),
    sessionKeyRange: rewrite(bytes, h => { h.sessionIds.pop(); }),
    generationType: rewrite(bytes, h => { h.generation = "1"; }),
  };
  for (const [name, damaged] of Object.entries(cases)) {
    expect(() => VectorFile.fromBytes(damaged), name).toThrow(InvalidIndex);
    const path = join(dir, `${name}.vec`);
    writeFileSync(path, damaged);
    expect(() => VectorFile.open(path, "buffered"), name).toThrow(InvalidIndex);
  }
});

test("scoring rejects rows outside the index or out of order instead of reading past it", () => {
  const path = join(dir, "rows.vec");
  writeFileSync(path, sample());
  for (const mode of ["auto", "buffered"] as const) {
    const file = VectorFile.open(path, mode);
    for (const rows of [Int32Array.of(2), Int32Array.of(-1), Int32Array.of(1, 0), Int32Array.of(0, 0)]) {
      expect(() => file.score(unit(3), rows)).toThrow(RangeError);
    }
    expect(() => file.rowBytes(2)).toThrow(RangeError);
    file.close();
  }
});

test("an unaligned in-memory buffer opens and scores like an aligned one", () => {
  const bytes = sample();
  const shifted = new Uint8Array(bytes.byteLength + 1).subarray(1);
  shifted.set(bytes);
  const query = unit(5);
  const all = Int32Array.of(0, 1);
  expect([...VectorFile.fromBytes(shifted).score(query, all)]).toEqual([...VectorFile.fromBytes(bytes).score(query, all)]);
  expect(VectorFile.fromBytes(shifted).verifyChecksum()).toBe(true);
});

test("top-k keeps the best scores and breaks ties by key", () => {
  const keys = [5, 1, 4, 2, 3];
  const scores = [0.5, 0.9, 0.9, 0.1, 0.9];
  expect(topK(keys, scores, 3, (a, b) => a - b).map(r => r.key)).toEqual([1, 3, 4]);
  expect(topK(keys, scores, 10, (a, b) => a - b, i => keys[i] === 1).map(r => r.key)).toEqual([3, 4, 5, 2]);
  expect(topK(keys, scores, 0, (a, b) => a - b)).toEqual([]);
});
