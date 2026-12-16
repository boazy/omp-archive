import { closeSync, fstatSync, openSync, readFileSync, readSync } from "node:fs";
import type { Precision } from "./config";

/**
 * Stored vectors and exact scoring. A generation file is immutable: a header, then 64-byte aligned
 * sections holding the row matrix, per-row inverse norms (INT8 only) and the document table that maps
 * archive entities to rows. Rows are unique vectors; several documents may share one.
 *
 * INT8 rows use symmetric per-row quantization of a unit vector v: m = max|v|,
 * q = clamp(round(127·v/m), -127, 127), rounding halves away from zero, plus invNorm = 1/‖q‖.
 * The score of a float32 unit query x is dot(q, x)·invNorm, the cosine against the quantized row.
 * FP16 and FP32 rows hold the unit vector itself. Queries are never quantized.
 */

const MAGIC = "OMPAVEC\0";
export const FORMAT = 1;
const ALIGN = 64;
const bytesPer: Record<Precision, number> = { int8: 1, fp16: 2, fp32: 4 };
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

export function rowBytes(precision: Precision, dimensions: number) {
  return dimensions * bytesPer[precision] + (precision === "int8" ? 4 : 0);
}

/** Lower precision can be made from higher precision without inference; never the other way. */
export function canDerive(from: Precision, to: Precision) {
  return bytesPer[from] >= bytesPer[to];
}

export function quantize(v: Float32Array, out: Int8Array): number {
  let m = 0;
  for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i]));
  if (!(m > 0) || !Number.isFinite(m)) throw new Error("Cannot store a zero or invalid vector");
  const scale = 127 / m;
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    const x = v[i] * scale;
    const q = Math.min(127, Math.max(-127, x < 0 ? -Math.floor(-x + 0.5) : Math.floor(x + 0.5)));
    out[i] = q;
    sum += q * q;
  }
  return 1 / Math.sqrt(sum);
}

/** Appends rows in one precision. Grows its buffers as needed. */
export class RowBuilder {
  private data: Uint8Array;
  private norms: Float32Array;
  rows = 0;

  constructor(readonly precision: Precision, readonly dimensions: number, capacity = 1024) {
    this.data = new Uint8Array(Math.max(1, capacity) * dimensions * bytesPer[precision]);
    this.norms = new Float32Array(precision === "int8" ? Math.max(1, capacity) : 0);
  }

  private reserve() {
    const width = this.dimensions * bytesPer[this.precision];
    if ((this.rows + 1) * width <= this.data.byteLength) return;
    const data = new Uint8Array(this.data.byteLength * 2);
    data.set(this.data);
    this.data = data;
    if (this.precision === "int8") {
      const norms = new Float32Array(this.norms.length * 2);
      norms.set(this.norms);
      this.norms = norms;
    }
  }

  /** Adds a unit float32 vector and returns its row. */
  add(v: Float32Array): number {
    if (v.length !== this.dimensions) throw new Error(`Expected ${this.dimensions} dimensions, got ${v.length}`);
    this.reserve();
    const offset = this.rows * this.dimensions * bytesPer[this.precision];
    if (this.precision === "int8") {
      this.norms[this.rows] = quantize(v, new Int8Array(this.data.buffer, offset, this.dimensions));
    } else if (this.precision === "fp16") {
      new Float16Array(this.data.buffer, offset, this.dimensions).set(v);
    } else {
      new Float32Array(this.data.buffer, offset, this.dimensions).set(v);
    }
    return this.rows++;
  }

  /** Copies a row from a file of the same precision byte for byte, or converts it down. */
  copy(file: VectorFile, row: number): number {
    if (file.header.precision !== this.precision) return this.add(file.vector(row));
    this.reserve();
    const width = this.dimensions * bytesPer[this.precision];
    this.data.set(file.rowBytes(row), this.rows * width);
    if (this.precision === "int8") this.norms[this.rows] = file.norms![row];
    return this.rows++;
  }

  matrix() { return this.data.subarray(0, this.rows * this.dimensions * bytesPer[this.precision]); }
  inverseNorms() { return this.precision === "int8" ? this.norms.subarray(0, this.rows) : undefined; }
}

export interface Header {
  format: number;
  byteOrder: "little";
  precision: Precision;
  dimensions: number;
  rows: number;
  profileHash: string;
  archive: string;
  projection: number;
  generation: number;
  created: number;
  /** Session IDs, indexed by the session key section. */
  sessionIds: string[];
  sections: Record<"vectors" | "norms" | "factKeys" | "factRows" | "sessionKeys" | "sessionRows", [offset: number, length: number]>;
  /** SHA-256 of every byte after the header. */
  checksum: string;
}

export interface Documents {
  /** Fact public numbers, ascending, repeated once per chunk, with the row of each chunk. */
  factKeys: Int32Array;
  factRows: Int32Array;
  /** Indexes into `sessionIds`, ascending, with the row of each chunk. */
  sessionKeys: Int32Array;
  sessionRows: Int32Array;
  sessionIds: string[];
}

const pad = (n: number) => Math.ceil(n / ALIGN) * ALIGN;
const bytesOf = (a: ArrayBufferView) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/**
 * Serializes one generation. Returns the file as parts to write in order; the header's checksum
 * covers every later part.
 */
export function encodeGeneration(meta: Omit<Header, "format" | "byteOrder" | "rows" | "sessionIds" | "sections" | "checksum" | "precision" | "dimensions">,
  rows: RowBuilder, docs: Documents): Uint8Array[] {
  if (!littleEndian) throw new Error("Semantic indexes need a little-endian CPU");
  const sources: [keyof Header["sections"], Uint8Array][] = [
    ["vectors", rows.matrix()], ["norms", rows.inverseNorms() ? bytesOf(rows.inverseNorms()!) : new Uint8Array(0)],
    ["factKeys", bytesOf(docs.factKeys)], ["factRows", bytesOf(docs.factRows)],
    ["sessionKeys", bytesOf(docs.sessionKeys)], ["sessionRows", bytesOf(docs.sessionRows)],
  ];
  const header: Header = {
    ...meta, format: FORMAT, byteOrder: "little", precision: rows.precision, dimensions: rows.dimensions, rows: rows.rows,
    sessionIds: docs.sessionIds, sections: {} as Header["sections"], checksum: "0".repeat(64),
  };
  // Offsets depend on the header length, which depends on the offsets: settle it with a fixed width.
  const draft = () => new TextEncoder().encode(JSON.stringify(header));
  let start = pad(16 + draft().byteLength + 256);
  const place = () => {
    let offset = start;
    for (const [name, bytes] of sources) {
      header.sections[name] = [offset, bytes.byteLength];
      offset = pad(offset + bytes.byteLength);
    }
  };
  place();
  while (16 + draft().byteLength > start) { start += ALIGN; place(); }
  const parts: Uint8Array[] = [];
  const hasher = new Bun.CryptoHasher("sha256");
  let position = start;
  for (const [name, bytes] of sources) {
    const [offset] = header.sections[name];
    if (offset > position) { const gap = new Uint8Array(offset - position); parts.push(gap); hasher.update(gap); }
    parts.push(bytes);
    hasher.update(bytes);
    position = offset + bytes.byteLength;
  }
  header.checksum = hasher.digest("hex");
  const json = draft();
  const head = new Uint8Array(start);
  head.set(new TextEncoder().encode(MAGIC));
  const view = new DataView(head.buffer);
  view.setUint32(8, FORMAT, true);
  view.setUint32(12, json.byteLength, true);
  head.set(json, 16);
  return [head, ...parts];
}

export class InvalidIndex extends Error {}

/** Opens files with `mmap` where Bun supports it, and reads them in bounded blocks elsewhere. */
export function mappingSupported() {
  return process.platform !== "win32" && typeof Bun.mmap === "function" && process.env.OMPA_VECTOR_IO !== "buffered";
}

/**
 * A read-only view of one generation. Mapped files are never written or truncated; a buffered file
 * reads only the header and document table eagerly, and the matrix in blocks while scoring.
 */
export class VectorFile {
  readonly vectors?: Int8Array | Float16Array | Float32Array;
  readonly norms?: Float32Array;
  readonly docs: Documents;
  private fd?: number;

  private constructor(readonly header: Header, private bytes: Uint8Array | undefined, fd: number | undefined, docs: Documents, norms?: Float32Array) {
    this.fd = fd;
    this.docs = docs;
    this.norms = norms;
    if (bytes) {
      const [offset, length] = header.sections.vectors;
      const Type = { int8: Int8Array, fp16: Float16Array, fp32: Float32Array }[header.precision];
      this.vectors = new Type(bytes.buffer as ArrayBuffer, bytes.byteOffset + offset, length / bytesPer[header.precision]);
    }
  }

  static open(path: string, mode: "auto" | "buffered" = "auto"): VectorFile {
    if (mode === "auto" && mappingSupported()) {
      let bytes: Uint8Array;
      try { bytes = Bun.mmap(path, { shared: false }); } catch (error) {
        throw new InvalidIndex(`Cannot open the semantic index: ${error instanceof Error ? error.message : String(error)}`);
      }
      return VectorFile.fromBytes(bytes);
    }
    const fd = openSync(path, "r");
    try {
      const size = fstatSync(fd).size;
      const head = new Uint8Array(16);
      readSync(fd, head, 0, 16, 0);
      const length = new DataView(head.buffer).getUint32(12, true);
      if (length > size) throw new InvalidIndex("The semantic index header is damaged");
      const json = new Uint8Array(16 + length);
      readSync(fd, json, 0, json.byteLength, 0);
      const header = parseHeader(json, size);
      const read = (name: keyof Header["sections"]) => {
        const [offset, len] = header.sections[name];
        const out = new Uint8Array(len);
        if (len) readSync(fd, out, 0, len, offset);
        return out;
      };
      const docs = documents(header, read);
      const normBytes = read("norms");
      const norms = header.precision === "int8" ? new Float32Array(normBytes.buffer, 0, header.rows) : undefined;
      return new VectorFile(header, undefined, fd, docs, norms);
    } catch (error) {
      closeSync(fd);
      throw error;
    }
  }

  static fromBytes(bytes: Uint8Array): VectorFile {
    const header = parseHeader(bytes, bytes.byteLength);
    const read = (name: keyof Header["sections"]) => {
      const [offset, length] = header.sections[name];
      return bytes.subarray(offset, offset + length);
    };
    const docs = documents(header, read);
    const [offset] = header.sections.norms;
    const norms = header.precision === "int8" ? new Float32Array(bytes.buffer, bytes.byteOffset + offset, header.rows) : undefined;
    return new VectorFile(header, bytes, undefined, docs, norms);
  }

  /** Recomputes the checksum over the whole body. */
  verifyChecksum(path?: string): boolean {
    const hasher = new Bun.CryptoHasher("sha256");
    const start = this.header.sections.vectors[0];
    if (this.bytes) hasher.update(this.bytes.subarray(start));
    else hasher.update(readFileSync(path!).subarray(start));
    return hasher.digest("hex") === this.header.checksum;
  }

  rowBytes(row: number): Uint8Array {
    const width = this.header.dimensions * bytesPer[this.header.precision];
    const [offset] = this.header.sections.vectors;
    if (this.bytes) return this.bytes.subarray(offset + row * width, offset + (row + 1) * width);
    const out = new Uint8Array(width);
    readSync(this.fd!, out, 0, width, offset + row * width);
    return out;
  }

  /** A row as an approximately unit float32 vector. */
  vector(row: number): Float32Array {
    const { precision, dimensions } = this.header;
    const raw = this.rowBytes(row);
    const copy = raw.slice();
    if (precision === "fp32") return new Float32Array(copy.buffer, 0, dimensions);
    if (precision === "fp16") return Float32Array.from(new Float16Array(copy.buffer, 0, dimensions));
    const inv = this.norms![row];
    return Float32Array.from(new Int8Array(copy.buffer, 0, dimensions), q => q * inv);
  }

  /**
   * Cosine of `query` against each of `rows` (ascending, unique). Mapped files are scored in place;
   * buffered files are read in bounded blocks.
   */
  score(query: Float32Array, rows: Int32Array): Float32Array {
    const { dimensions, precision } = this.header;
    if (query.length !== dimensions) throw new Error(`Query has ${query.length} dimensions, the index ${dimensions}`);
    const out = new Float32Array(rows.length);
    if (this.vectors) {
      scoreRows(this.vectors, 0, precision, dimensions, query, rows, 0, rows.length, this.norms, out);
      return out;
    }
    const width = dimensions * bytesPer[precision];
    const blockRows = Math.max(1, Math.floor((4 << 20) / width));
    const block = new Uint8Array(blockRows * width);
    const Type = { int8: Int8Array, fp16: Float16Array, fp32: Float32Array }[precision];
    const view = new Type(block.buffer, 0, blockRows * dimensions);
    const [offset] = this.header.sections.vectors;
    for (let i = 0; i < rows.length;) {
      const first = rows[i];
      const count = Math.min(blockRows, this.header.rows - first);
      readSync(this.fd!, block, 0, count * width, offset + first * width);
      let j = i;
      while (j < rows.length && rows[j] < first + count) j++;
      scoreRows(view, first, precision, dimensions, query, rows, i, j, this.norms, out);
      i = j;
    }
    return out;
  }

  close() {
    if (this.fd !== undefined) closeSync(this.fd);
    this.fd = undefined;
    this.bytes = undefined;
  }
}

/**
 * Dot products of `q` with selected rows. One kernel per element type keeps each loop monomorphic, so
 * the JIT compiles it to a tight loop; a shared loop over a union of typed arrays runs several times slower.
 */
function scoreRows(matrix: Int8Array | Float16Array | Float32Array, base: number, precision: Precision, d: number, q: Float32Array,
  rows: Int32Array, from: number, to: number, norms: Float32Array | undefined, out: Float32Array) {
  if (precision === "int8") scoreInt8(matrix as Int8Array, base, d, q, rows, from, to, norms!, out);
  else if (precision === "fp16") scoreFloat16(matrix as Float16Array, base, d, q, rows, from, to, out);
  else scoreFloat32(matrix as Float32Array, base, d, q, rows, from, to, out);
}

function scoreFloat32(m: Float32Array, base: number, d: number, q: Float32Array, rows: Int32Array, from: number, to: number, out: Float32Array) {
  for (let i = from; i < to; i++) {
    const o = (rows[i] - base) * d;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, k = 0;
    for (; k + 3 < d; k += 4) { s0 += q[k] * m[o + k]; s1 += q[k + 1] * m[o + k + 1]; s2 += q[k + 2] * m[o + k + 2]; s3 += q[k + 3] * m[o + k + 3]; }
    for (; k < d; k++) s0 += q[k] * m[o + k];
    out[i] = s0 + s1 + s2 + s3;
  }
}

function scoreFloat16(m: Float16Array, base: number, d: number, q: Float32Array, rows: Int32Array, from: number, to: number, out: Float32Array) {
  for (let i = from; i < to; i++) {
    const o = (rows[i] - base) * d;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, k = 0;
    for (; k + 3 < d; k += 4) { s0 += q[k] * m[o + k]; s1 += q[k + 1] * m[o + k + 1]; s2 += q[k + 2] * m[o + k + 2]; s3 += q[k + 3] * m[o + k + 3]; }
    for (; k < d; k++) s0 += q[k] * m[o + k];
    out[i] = s0 + s1 + s2 + s3;
  }
}

function scoreInt8(m: Int8Array, base: number, d: number, q: Float32Array, rows: Int32Array, from: number, to: number, norms: Float32Array, out: Float32Array) {
  for (let i = from; i < to; i++) {
    const row = rows[i];
    const o = (row - base) * d;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, k = 0;
    for (; k + 3 < d; k += 4) { s0 += q[k] * m[o + k]; s1 += q[k + 1] * m[o + k + 1]; s2 += q[k + 2] * m[o + k + 2]; s3 += q[k + 3] * m[o + k + 3]; }
    for (; k < d; k++) s0 += q[k] * m[o + k];
    out[i] = (s0 + s1 + s2 + s3) * norms[row];
  }
}

function parseHeader(bytes: Uint8Array, size: number): Header {
  if (!littleEndian) throw new InvalidIndex("Semantic indexes need a little-endian CPU");
  if (bytes.byteLength < 16 || new TextDecoder().decode(bytes.subarray(0, 8)) !== MAGIC) throw new InvalidIndex("Not a semantic index file");
  const view = new DataView(bytes.buffer, bytes.byteOffset, 16);
  if (view.getUint32(8, true) !== FORMAT) throw new InvalidIndex(`Unsupported semantic index format ${view.getUint32(8, true)}`);
  const length = view.getUint32(12, true);
  if (16 + length > bytes.byteLength) throw new InvalidIndex("The semantic index header is damaged");
  let header: Header;
  try { header = JSON.parse(new TextDecoder().decode(bytes.subarray(16, 16 + length))); } catch {
    throw new InvalidIndex("The semantic index header is damaged");
  }
  const { precision, dimensions, rows, sections } = header;
  if (header.format !== FORMAT || header.byteOrder !== "little" || !(precision in bytesPer)
    || !Number.isInteger(dimensions) || dimensions < 1 || !Number.isInteger(rows) || rows < 0 || !Array.isArray(header.sessionIds)) {
    throw new InvalidIndex("The semantic index header is invalid");
  }
  const expect: Record<keyof Header["sections"], number | null> = {
    vectors: rows * dimensions * bytesPer[precision], norms: precision === "int8" ? rows * 4 : 0,
    factKeys: null, factRows: null, sessionKeys: null, sessionRows: null,
  };
  for (const name of Object.keys(expect) as (keyof Header["sections"])[]) {
    const section = sections?.[name];
    if (!Array.isArray(section)) throw new InvalidIndex(`The semantic index lacks its ${name} section`);
    const [offset, len] = section;
    if (offset % ALIGN || offset + len > size || len < 0 || (expect[name] !== null && len !== expect[name]) || (expect[name] === null && len % 4)) {
      throw new InvalidIndex(`The semantic index ${name} section is damaged or truncated`);
    }
  }
  if (sections.factKeys[1] !== sections.factRows[1] || sections.sessionKeys[1] !== sections.sessionRows[1]) {
    throw new InvalidIndex("The semantic index document table is damaged");
  }
  return header;
}

function documents(header: Header, read: (name: keyof Header["sections"]) => Uint8Array): Documents {
  const ints = (name: keyof Header["sections"]) => {
    const raw = read(name);
    // Copy when unaligned (never for files written here) so typed views stay valid.
    const bytes = raw.byteOffset % 4 ? raw.slice() : raw;
    return new Int32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  };
  const docs: Documents = {
    factKeys: ints("factKeys"), factRows: ints("factRows"), sessionKeys: ints("sessionKeys"), sessionRows: ints("sessionRows"),
    sessionIds: header.sessionIds,
  };
  const check = (keys: Int32Array, rows: Int32Array, limit: number) => {
    for (let i = 0; i < keys.length; i++) {
      if ((i && keys[i] < keys[i - 1]) || rows[i] < 0 || rows[i] >= header.rows || keys[i] < 0 || keys[i] >= limit) {
        throw new InvalidIndex("The semantic index document table is damaged");
      }
    }
  };
  check(docs.factKeys, docs.factRows, 2 ** 31 - 1);
  check(docs.sessionKeys, docs.sessionRows, header.sessionIds.length);
  return docs;
}

export interface Ranked<K> {
  key: K;
  score: number;
}

/**
 * The best `limit` entries by score, ties broken by `order` ascending. Uses a bounded heap, so it
 * allocates nothing per candidate.
 */
export function topK<K>(keys: K[] | ArrayLike<K>, scores: ArrayLike<number>, limit: number, order: (a: K, b: K) => number,
  skip?: (index: number) => boolean): Ranked<K>[] {
  const heap: number[] = [];
  // The heap root is the weakest kept entry.
  const weaker = (a: number, b: number) => scores[a] < scores[b] || (scores[a] === scores[b] && order(keys[a], keys[b]) > 0);
  const swap = (i: number, j: number) => { const t = heap[i]; heap[i] = heap[j]; heap[j] = t; };
  const down = (i: number) => {
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let m = i;
      if (l < heap.length && weaker(heap[l], heap[m])) m = l;
      if (r < heap.length && weaker(heap[r], heap[m])) m = r;
      if (m === i) return;
      swap(i, m);
      i = m;
    }
  };
  for (let i = 0; i < scores.length; i++) {
    if (skip?.(i) || Number.isNaN(scores[i])) continue;
    if (heap.length < limit) {
      heap.push(i);
      for (let c = heap.length - 1; c > 0;) {
        const p = (c - 1) >> 1;
        if (!weaker(heap[c], heap[p])) break;
        swap(c, p);
        c = p;
      }
    } else if (limit > 0 && weaker(heap[0], i)) {
      heap[0] = i;
      down(0);
    }
  }
  return heap.sort((a, b) => scores[b] - scores[a] || order(keys[a], keys[b])).map(i => ({ key: keys[i], score: scores[i] }));
}
