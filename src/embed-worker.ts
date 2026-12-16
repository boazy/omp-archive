/**
 * The local inference worker. It is the only process that loads the tokenizer and ONNX Runtime, so
 * ordinary commands never pay for them and a native crash cannot take the archive with it. It speaks
 * one JSON object per line on stdin and stdout. When stdin closes it kills itself without running
 * ONNX Runtime's native finalizer, which can crash Bun at shutdown on Windows; the parent kills it on
 * timeout or abort. It never downloads anything: it reads the verified files of one installed model.
 */
import { cpus } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import type { Tokenizer as TokenizerType } from "@huggingface/tokenizers";
import type { InferenceSession, Tensor } from "onnxruntime-node";
import { decodeRequest, encodeVectors, type WorkerReply, type WorkerRequest, WorkerStart } from "./embed-protocol";

const start = WorkerStart.parse(JSON.parse(process.argv[2] ?? ""));
const send = (reply: WorkerReply) => process.stdout.write(`${JSON.stringify(reply)}\n`);

const [{ Tokenizer }, ort] = await Promise.all([import("@huggingface/tokenizers"), import("onnxruntime-node")]);

let tokenizer: TokenizerType;
let session: InferenceSession;
try {
  const [json, config] = await Promise.all([Bun.file(join(start.directory, "tokenizer.json")).json(),
    Bun.file(join(start.directory, "tokenizer_config.json")).json()]);
  tokenizer = new Tokenizer(json, config);
  session = await ort.InferenceSession.create(join(start.directory, start.weightsFile), {
    executionProviders: ["cpu"], intraOpNumThreads: Math.min(4, cpus().length), interOpNumThreads: 1, graphOptimizationLevel: "all",
  });
} catch (error) {
  send({ type: "fatal", error: `Cannot load the embedding model: ${error instanceof Error ? error.message : String(error)}` });
  process.kill(process.pid, "SIGKILL");
  throw error;
}

const typeIds = session.inputNames.includes("token_type_ids");
const prefixIds = (prefix: string) => tokenizer.encode(prefix.trimEnd(), { add_special_tokens: false }).ids;
const prefixes = { query: prefixIds(start.prefixes.query), passage: prefixIds(start.prefixes.passage) };

/**
 * Token sequences for one input: the whole text when it fits, otherwise overlapping windows of the
 * text, each with the prefix and special tokens. Nothing is cut off silently.
 */
function sequences(kind: "query" | "passage", text: string): number[][] {
  const prefix = start.prefixes[kind];
  const whole = tokenizer.encode(prefix + text).ids;
  if (whole.length <= start.maxTokens) return [whole];
  const body = tokenizer.encode(prefix + text, { add_special_tokens: false }).ids;
  const p = prefixes[kind];
  if (p.some((id, i) => body[i] !== id)) throw new Error("The tokenizer split the prefix differently than expected");
  const [first, last] = [whole[0], whole.at(-1)!];
  const words = body.slice(p.length);
  const width = start.maxTokens - 2 - p.length;
  const chunks: number[][] = [];
  for (let from = 0; ; from += width - start.overlap) {
    const to = Math.min(from + width, words.length);
    chunks.push([first, ...p, ...words.slice(from, to), last]);
    if (to === words.length) break;
  }
  return chunks;
}

async function embedSequence(ids: number[]): Promise<Float32Array> {
  const n = ids.length;
  const shape = [1, n];
  const feeds: Record<string, Tensor> = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), shape),
  };
  if (typeIds) feeds.token_type_ids = new ort.Tensor("int64", new BigInt64Array(n), shape);
  const output = await session.run(feeds);
  const hidden = output[session.outputNames[0]];
  const [, tokens, dims] = hidden.dims as number[];
  if (dims !== start.dimensions || tokens !== n) throw new Error(`The model returned shape ${hidden.dims.join("x")}`);
  const data = hidden.data as Float32Array;
  // Mean over the attended tokens; there is no padding, so every token counts.
  const sum = new Float64Array(dims);
  for (let t = 0; t < n; t++) for (let d = 0; d < dims; d++) sum[d] += data[t * dims + d];
  return normalize(sum);
}

function normalize(sum: Float64Array): Float32Array {
  let norm = 0;
  for (const x of sum) norm += x * x;
  norm = Math.sqrt(norm);
  if (!Number.isFinite(norm) || norm === 0) throw new Error("The model returned a zero or invalid vector");
  return Float32Array.from(sum, x => x / norm);
}

/** One vector per chunk for a passage; for a query, the normalized mean of its chunk vectors. */
async function embed(kind: "query" | "passage", text: string): Promise<Float32Array> {
  const chunks: Float32Array[] = [];
  for (const ids of sequences(kind, text)) chunks.push(await embedSequence(ids));
  if (kind === "passage") {
    const all = new Float32Array(chunks.length * start.dimensions);
    chunks.forEach((c, i) => all.set(c, i * start.dimensions));
    return all;
  }
  if (chunks.length === 1) return chunks[0];
  const sum = new Float64Array(start.dimensions);
  for (const c of chunks) for (let d = 0; d < c.length; d++) sum[d] += c[d];
  return normalize(sum);
}

send({ type: "ready", threads: Math.min(4, cpus().length) });

// Requests are handled one at a time, in order.
let queue = Promise.resolve();
let buffer = "";
const decoder = new TextDecoder();
for await (const chunk of Bun.stdin.stream()) {
  buffer += decoder.decode(chunk, { stream: true });
  for (let newline = buffer.indexOf("\n"); newline >= 0; newline = buffer.indexOf("\n")) {
    const line = buffer.slice(0, newline);
    buffer = buffer.slice(newline + 1);
    queue = queue.then(async () => {
      let request: WorkerRequest;
      try { request = decodeRequest(line); } catch (error) {
        send({ type: "error", id: -1, error: error instanceof z.ZodError ? "Invalid request" : String(error) });
        return;
      }
      try {
        const vectors: Float32Array[] = [];
        for (const text of request.texts) vectors.push(await embed(request.kind, text));
        send({ type: "vectors", id: request.id, chunks: vectors.map(v => v.length / start.dimensions), data: encodeVectors(vectors) });
      } catch (error) {
        send({ type: "error", id: request.id, error: error instanceof Error ? error.message : String(error) });
      }
    });
  }
}
await queue;
process.kill(process.pid, "SIGKILL");
