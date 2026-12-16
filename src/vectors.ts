import { closeSync, fstatSync, openSync, readSync } from "node:fs";
import type { Precision } from "./config";

/**
 * Stored vectors and exact scoring. A generation file is immutable: a fixed prefix (magic, format,
 * header length, SHA-256 checksum), a JSON header, then 64-byte aligned sections holding the row matrix,
 * per-row inverse norms (INT8 only) and the document table that maps archive entities to rows. Rows are
 * unique vectors; several documents may share one. The checksum covers every byte of the file, prefix,
 * header and padding included, with its own 32 bytes read as zeros.
 *
 * INT8 rows use symmetric per-row quantization of a unit vector v: m = max|v|,
 * q = clamp(round(127·v/m), -127, 127), rounding halves away from zero, plus invNorm = 1/‖q‖.
 * The score of a float32 unit query x is dot(q, x)·invNorm, the cosine against the quantized row.
 * FP16 and FP32 rows hold the unit vector itself. Queries are never quantized.
 */

const MAGIC = "OMPAVEC\0";
export const FORMAT = 2;
const ALIGN = 64;
/** The checksum field sits at [CHECKSUM_AT, PREFIX); the JSON header starts at PREFIX. */
const CHECKSUM_AT = 16;
const PREFIX = 48;
const ZERO_CHECKSUM = new Uint8Array(PREFIX - CHECKSUM_AT);
/** Buffered reads move at most this many bytes at a time. */
const BLOCK = 4 << 20;
const sectionNames = ["vectors", "norms", "factKeys", "factRows", "sessionKeys", "sessionRows"] as const;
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
  /** Digest of the catalog's source hashes in matrix row order. Absent for a standalone matrix. */
  textDigest?: string;
  /** Session IDs, indexed by the session key section. */
  sessionIds: string[];
  sections: Record<typeof sectionNames[number], [offset: number, length: number]>;
  /** Hex SHA-256 of the whole file with the checksum field zeroed. Stored in the binary prefix, not the JSON. */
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
 * Serializes one generation. Returns the file as parts to write in order; the checksum in the first
 * part covers all of them.
 */
export function encodeGeneration(meta: Omit<Header, "format" | "byteOrder" | "rows" | "sessionIds" | "sections" | "checksum" | "precision" | "dimensions">,
  rows: RowBuilder, docs: Documents): Uint8Array[] {
  if (!littleEndian) throw new Error("Semantic indexes need a little-endian CPU");
  if (rows.rows > 2 ** 31 - 1) throw new Error("A semantic index holds at most 2^31 - 1 rows");
  const sources: [keyof Header["sections"], Uint8Array][] = [
    ["vectors", rows.matrix()], ["norms", rows.inverseNorms() ? bytesOf(rows.inverseNorms()!) : new Uint8Array(0)],
    ["factKeys", bytesOf(docs.factKeys)], ["factRows", bytesOf(docs.factRows)],
    ["sessionKeys", bytesOf(docs.sessionKeys)], ["sessionRows", bytesOf(docs.sessionRows)],
  ];
  const header: Omit<Header, "checksum"> = {
    format: FORMAT, byteOrder: "little", precision: rows.precision, dimensions: rows.dimensions, rows: rows.rows,
    profileHash: meta.profileHash, archive: meta.archive, projection: meta.projection, generation: meta.generation, created: meta.created,
    textDigest: meta.textDigest, sessionIds: docs.sessionIds, sections: {} as Header["sections"],
  };
  // Offsets depend on the header length, which depends on the offsets: settle it with a fixed width.
  const draft = () => new TextEncoder().encode(JSON.stringify(header));
  let start = pad(PREFIX + draft().byteLength + 256);
  const place = () => {
    let offset = start;
    for (const [name, bytes] of sources) {
      header.sections[name] = [offset, bytes.byteLength];
      offset = pad(offset + bytes.byteLength);
    }
  };
  place();
  while (PREFIX + draft().byteLength > start) { start += ALIGN; place(); }
  const json = draft();
  const head = new Uint8Array(start);
  head.set(new TextEncoder().encode(MAGIC));
  const view = new DataView(head.buffer);
  view.setUint32(8, FORMAT, true);
  view.setUint32(12, json.byteLength, true);
  head.set(json, PREFIX);
  const parts: Uint8Array[] = [head];
  let position = start;
  for (const [name, bytes] of sources) {
    const [offset] = header.sections[name];
    if (offset > position) parts.push(new Uint8Array(offset - position));
    parts.push(bytes);
    position = offset + bytes.byteLength;
  }
  // The checksum field is still zero here, as verification reads it.
  const hasher = new Bun.CryptoHasher("sha256");
  for (const part of parts) hasher.update(part);
  head.set(hasher.digest(), CHECKSUM_AT);
  return parts;
}

export class InvalidIndex extends Error {}

/** Reads into `out` from `position` until it is full or the file ends; returns the bytes read. */
function readAt(fd: number, out: Uint8Array, position: number) {
  let done = 0;
  while (done < out.byteLength) {
    const n = readSync(fd, out, done, out.byteLength - done, position + done);
    if (n <= 0) break;
    done += n;
  }
  return done;
}

function readExact(fd: number, out: Uint8Array, position: number) {
  if (readAt(fd, out, position) !== out.byteLength) throw new InvalidIndex("The semantic index is truncated");
}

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
      const prefix = new Uint8Array(PREFIX);
      const { length, checksum } = parsePrefix(prefix.subarray(0, readAt(fd, prefix, 0)), size);
      const json = new Uint8Array(length);
      readExact(fd, json, PREFIX);
      const header = parseHeader(json, checksum, size);
      const read = (name: keyof Header["sections"]) => {
        const [offset, len] = header.sections[name];
        const out = new Uint8Array(len);
        readExact(fd, out, offset);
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
    const { length, checksum } = parsePrefix(bytes, bytes.byteLength);
    const header = parseHeader(bytes.subarray(PREFIX, PREFIX + length), checksum, bytes.byteLength);
    // Typed views need aligned memory; mappings and fresh buffers always have it.
    if (bytes.byteOffset % 4) bytes = bytes.slice();
    const read = (name: keyof Header["sections"]) => {
      const [offset, length] = header.sections[name];
      return bytes.subarray(offset, offset + length);
    };
    const docs = documents(header, read);
    const [offset] = header.sections.norms;
    const norms = header.precision === "int8" ? new Float32Array(bytes.buffer, bytes.byteOffset + offset, header.rows) : undefined;
    return new VectorFile(header, bytes, undefined, docs, norms);
  }

  /**
   * Recomputes the checksum over every byte of the file. Mapped and in-memory files hash their bytes;
   * buffered files read their open descriptor in bounded blocks. `path` is read only when the file has
   * neither, after `close`.
   */
  verifyChecksum(path?: string): boolean {
    const hasher = new Bun.CryptoHasher("sha256");
    if (this.bytes) {
      hasher.update(this.bytes.subarray(0, CHECKSUM_AT));
      hasher.update(ZERO_CHECKSUM);
      hasher.update(this.bytes.subarray(PREFIX));
    } else {
      if (this.fd === undefined && path === undefined) throw new Error("The semantic index file is closed");
      const fd = this.fd ?? openSync(path!, "r");
      try {
        const prefix = new Uint8Array(PREFIX);
        readExact(fd, prefix, 0);
        prefix.fill(0, CHECKSUM_AT);
        hasher.update(prefix);
        const block = new Uint8Array(Math.max(1, Math.min(BLOCK, fstatSync(fd).size - PREFIX)));
        for (let position = PREFIX, n; (n = readAt(fd, block, position)) > 0; position += n) hasher.update(block.subarray(0, n));
      } catch (error) {
        if (error instanceof InvalidIndex) return false;
        throw error;
      } finally {
        if (fd !== this.fd) closeSync(fd);
      }
    }
    return hasher.digest("hex") === this.header.checksum;
  }

  rowBytes(row: number): Uint8Array {
    if (!Number.isInteger(row) || row < 0 || row >= this.header.rows) throw new RangeError(`Row ${row} is outside the index`);
    const width = this.header.dimensions * bytesPer[this.header.precision];
    const [offset] = this.header.sections.vectors;
    if (this.bytes) return this.bytes.subarray(offset + row * width, offset + (row + 1) * width);
    const out = new Uint8Array(width);
    readExact(this.fd!, out, offset + row * width);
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
    for (let i = 0; i < rows.length; i++) {
      if (rows[i] < 0 || rows[i] >= this.header.rows || (i && rows[i] <= rows[i - 1])) {
        throw new RangeError("Scored rows must be ascending, unique and inside the index");
      }
    }
    const out = new Float32Array(rows.length);
    if (this.vectors) {
      scoreRows(this.vectors, 0, precision, dimensions, query, rows, 0, rows.length, this.norms, out);
      return out;
    }
    const width = dimensions * bytesPer[precision];
    const blockRows = Math.max(1, Math.floor(BLOCK / width));
    const block = new Uint8Array(blockRows * width);
    const Type = { int8: Int8Array, fp16: Float16Array, fp32: Float32Array }[precision];
    const view = new Type(block.buffer, 0, blockRows * dimensions);
    const [offset] = this.header.sections.vectors;
    for (let i = 0; i < rows.length;) {
      const first = rows[i];
      const count = Math.min(blockRows, this.header.rows - first);
      readExact(this.fd!, block.subarray(0, count * width), offset + first * width);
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

/** Checks the fixed prefix of a file of `size` bytes; `bytes` may be shorter than the prefix. */
function parsePrefix(bytes: Uint8Array, size: number): { length: number; checksum: string } {
  if (!littleEndian) throw new InvalidIndex("Semantic indexes need a little-endian CPU");
  if (bytes.byteLength < 12 || new TextDecoder().decode(bytes.subarray(0, 8)) !== MAGIC) throw new InvalidIndex("Not a semantic index file");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const format = view.getUint32(8, true);
  if (format !== FORMAT) throw new InvalidIndex(`Unsupported semantic index format ${format}`);
  if (bytes.byteLength < PREFIX || size < PREFIX) throw new InvalidIndex("The semantic index is truncated");
  const length = view.getUint32(12, true);
  if (PREFIX + length > size) throw new InvalidIndex("The semantic index header is damaged");
  return { length, checksum: Buffer.from(bytes.buffer, bytes.byteOffset + CHECKSUM_AT, PREFIX - CHECKSUM_AT).toString("hex") };
}

const isCount = (x: unknown): x is number => Number.isSafeInteger(x) && (x as number) >= 0;

/**
 * Validates the JSON header of a file of `size` bytes: field types, and sections in their fixed order,
 * aligned, after the header, packed as written and ending exactly at the end of the file.
 */
function parseHeader(json: Uint8Array, checksum: string, size: number): Header {
  let raw: Record<string, unknown>;
  try { raw = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(json)); } catch {
    throw new InvalidIndex("The semantic index header is damaged");
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new InvalidIndex("The semantic index header is damaged");
  const { precision, dimensions, rows, sessionIds, sections } = raw;
  if (raw.format !== FORMAT || raw.byteOrder !== "little" || typeof precision !== "string" || !Object.hasOwn(bytesPer, precision)
    || !isCount(dimensions) || dimensions < 1 || !isCount(rows) || rows > 2 ** 31 - 1
    || typeof raw.profileHash !== "string" || typeof raw.archive !== "string" || !isCount(raw.projection) || !isCount(raw.generation)
    || typeof raw.created !== "number" || !Number.isFinite(raw.created)
    || (raw.textDigest !== undefined && typeof raw.textDigest !== "string")
    || !Array.isArray(sessionIds) || !sessionIds.every(id => typeof id === "string")
    || typeof sections !== "object" || sections === null) {
    throw new InvalidIndex("The semantic index header is invalid");
  }
  const p = precision as Precision;
  const expect: Record<keyof Header["sections"], number | null> = {
    vectors: rows * dimensions * bytesPer[p], norms: p === "int8" ? rows * 4 : 0,
    factKeys: null, factRows: null, sessionKeys: null, sessionRows: null,
  };
  const placed = {} as Header["sections"];
  let end = PREFIX + json.byteLength;
  for (const [i, name] of sectionNames.entries()) {
    const section = (sections as Record<string, unknown>)[name];
    if (!Array.isArray(section) || section.length !== 2) throw new InvalidIndex(`The semantic index lacks its ${name} section`);
    const [offset, len] = section;
    if (!isCount(offset) || !isCount(len) || offset % ALIGN || offset < end || (i && offset !== pad(end)) || offset + len > size
      || (expect[name] !== null && len !== expect[name]) || (expect[name] === null && len % 4)) {
      throw new InvalidIndex(`The semantic index ${name} section is damaged or truncated`);
    }
    placed[name] = [offset, len];
    end = offset + len;
  }
  if (end !== size) throw new InvalidIndex("The semantic index has bytes past its last section");
  if (placed.factKeys[1] !== placed.factRows[1] || placed.sessionKeys[1] !== placed.sessionRows[1]) {
    throw new InvalidIndex("The semantic index document table is damaged");
  }
  return {
    format: FORMAT, byteOrder: "little", precision: p, dimensions, rows, profileHash: raw.profileHash, archive: raw.archive,
    projection: raw.projection, generation: raw.generation, created: raw.created, textDigest: raw.textDigest,
    sessionIds: sessionIds as string[], sections: placed, checksum,
  };
}

function documents(header: Header, read: (name: keyof Header["sections"]) => Uint8Array): Documents {
  const ints = (name: keyof Header["sections"]) => {
    const bytes = read(name);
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
