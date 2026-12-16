import { z } from "zod";

/** Line protocol between the CLI and the inference worker. Every line is bounded and validated. */

export const MAX_TEXTS_PER_REQUEST = 64;
/** A request line may carry up to 64 long documents; anything larger is a bug, not data. */
export const MAX_LINE_BYTES = 64 * 1024 * 1024;

export const WorkerStart = z.strictObject({
  directory: z.string().min(1),
  weightsFile: z.string().min(1),
  prefixes: z.strictObject({ query: z.string(), passage: z.string() }),
  dimensions: z.int().min(1).max(8192),
  maxTokens: z.int().min(8).max(8192),
  overlap: z.int().min(0).max(512),
});
export type WorkerStart = z.infer<typeof WorkerStart>;

export const WorkerRequest = z.strictObject({
  id: z.int().min(0),
  kind: z.enum(["query", "passage"]),
  texts: z.array(z.string().min(1)).min(1).max(MAX_TEXTS_PER_REQUEST),
});
export type WorkerRequest = z.infer<typeof WorkerRequest>;

export function decodeRequest(line: string): WorkerRequest {
  if (line.length > MAX_LINE_BYTES) throw new Error("Request too large");
  return WorkerRequest.parse(JSON.parse(line));
}

export type WorkerReply =
  | { type: "ready"; threads: number }
  | { type: "fatal"; error: string }
  /** `chunks[i]` vectors for text i, concatenated in `data` as little-endian float32, base64. */
  | { type: "vectors"; id: number; chunks: number[]; data: string }
  | { type: "error"; id: number; error: string };

export const WorkerReplySchema = z.discriminatedUnion("type", [
  z.strictObject({ type: z.literal("ready"), threads: z.int() }),
  z.strictObject({ type: z.literal("fatal"), error: z.string() }),
  z.strictObject({ type: z.literal("vectors"), id: z.int(), chunks: z.array(z.int().min(1)), data: z.string() }),
  z.strictObject({ type: z.literal("error"), id: z.int(), error: z.string() }),
]);

export function encodeVectors(vectors: Float32Array[]): string {
  const total = vectors.reduce((n, v) => n + v.length, 0);
  const all = new Float32Array(total);
  let offset = 0;
  for (const v of vectors) { all.set(v, offset); offset += v.length; }
  return Buffer.from(all.buffer, all.byteOffset, all.byteLength).toString("base64");
}

export function decodeVectors(data: string, chunks: number[], dimensions: number): Float32Array[] {
  const bytes = Buffer.from(data, "base64");
  const expected = chunks.reduce((n, c) => n + c, 0) * dimensions * 4;
  if (bytes.byteLength !== expected) throw new Error(`The embedding worker returned ${bytes.byteLength} bytes instead of ${expected}`);
  const all = new Float32Array(bytes.byteLength / 4);
  new Uint8Array(all.buffer).set(bytes);
  const out: Float32Array[] = [];
  let offset = 0;
  for (const c of chunks) {
    const v = all.subarray(offset, offset + c * dimensions);
    for (let i = 0; i < v.length; i++) if (!Number.isFinite(v[i])) throw new Error("The embedding worker returned a non-finite value");
    out.push(v);
    offset += c * dimensions;
  }
  return out;
}
