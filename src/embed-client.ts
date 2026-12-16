import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Settings } from "./config";
import { decodeVectors, MAX_LINE_BYTES, MAX_TEXTS_PER_REQUEST, type WorkerReply, WorkerReplySchema, type WorkerStart } from "./embed-protocol";
import { installState, modelDir, models, type Profile, profileHash, profileOf } from "./embed-model";

/** Embeds texts locally. `passage` returns one or more chunk vectors per text; `query` exactly one. */
export interface Embedder {
  readonly profile: Profile;
  readonly profileHash: string;
  readonly dimensions: number;
  /** Time from spawning the worker until the model was ready. */
  readonly loadMs: number;
  /** The worker process. */
  readonly pid: number;
  embed(kind: "query" | "passage", texts: string[]): Promise<Float32Array[]>;
  close(): Promise<void>;
}

export class EmbeddingUnavailable extends Error {}

const READY_TIMEOUT_MS = 120_000;
const REQUEST_BASE_MS = 30_000;
const REQUEST_PER_TEXT_MS = 10_000;

/** A worker script that replaces the real one, for tests and development only. */
function workerOverride() {
  const path = process.env.OMPA_EMBED_WORKER;
  if (!path) return undefined;
  return { path, digest: createHash("sha256").update(readFileSync(path)).digest("hex").slice(0, 16) };
}

/** Whether the configured model can run: installed, or replaced by a development worker. */
export function modelReady(settings: Settings) {
  return !!workerOverride() || installState(settings.embedding.model.name, settings.embedding.model.quantization).installed;
}

/** The profile the settings select, without starting anything. */
export function configuredProfile(settings: Settings): Profile {
  return profileOf(settings.embedding.model.name, settings.embedding.model.quantization, workerOverride());
}

/**
 * Why semantic retrieval cannot run with these settings, or undefined when it can. Reads only the
 * configuration and the install record; never starts the worker or touches the network.
 */
export function unavailableReason(settings: Settings): string | undefined {
  const { name, quantization } = settings.embedding.model;
  if (!settings.embedding.enabled) {
    return "Semantic retrieval is off. Run 'ompa embedding model install', set enabled = true under [embedding] in config.toml, then run 'ompa embedding sync'.";
  }
  if (workerOverride()) return undefined;
  const state = installState(name, quantization);
  if (!state.installed) {
    return state.problem ?? `The ${name} model (${quantization}) is not installed. Run 'ompa embedding model install' to download it once.`;
  }
}

/**
 * Starts the inference worker and waits until the model is loaded. The worker is reused for every
 * request until `close`. A crash, timeout or malformed reply fails the pending request and the
 * embedder; the caller decides whether to start a new one.
 */
export async function openEmbedder(settings: Settings): Promise<Embedder> {
  const reason = unavailableReason(settings);
  if (reason) throw new EmbeddingUnavailable(reason);
  const { name, quantization } = settings.embedding.model;
  const spec = models[name];
  const override = workerOverride();
  const profile = configuredProfile(settings);
  const start: WorkerStart = {
    directory: modelDir(name), weightsFile: spec.weights[quantization].file, prefixes: spec.prefixes,
    dimensions: spec.dimensions, maxTokens: spec.maxTokens, overlap: profile.chunkOverlap,
  };
  const started = performance.now();
  const child = Bun.spawn([process.execPath, "--no-env-file", override?.path ?? join(import.meta.dir, "embed-worker.ts"), JSON.stringify(start)], {
    stdin: "pipe", stdout: "pipe", stderr: "pipe",
  });
  let stderr = "";
  void (async () => {
    for await (const chunk of child.stderr) stderr = (stderr + new TextDecoder().decode(chunk)).slice(-4000);
  })();

  type Pending = { resolve(reply: WorkerReply): void; reject(error: Error): void };
  const pending = new Map<number, Pending>();
  let failure: Error | undefined;
  let ready: Pending | undefined;
  const fail = (error: Error) => {
    failure ??= error;
    ready?.reject(failure);
    for (const p of pending.values()) p.reject(failure);
    pending.clear();
    child.kill("SIGKILL");
  };
  void child.exited.then(code => {
    const detail = stderr.trim().split("\n").filter(Boolean).at(-1);
    fail(new Error(`The embedding worker stopped unexpectedly (exit code ${code})${detail ? `: ${detail}` : ""}`));
  });
  void (async () => {
    let buffer = "";
    const decoder = new TextDecoder();
    try {
      for await (const chunk of child.stdout) {
        buffer += decoder.decode(chunk, { stream: true });
        if (buffer.length > MAX_LINE_BYTES) throw new Error("The embedding worker sent an oversized reply");
        for (let newline = buffer.indexOf("\n"); newline >= 0; newline = buffer.indexOf("\n")) {
          const line = buffer.slice(0, newline);
          buffer = buffer.slice(newline + 1);
          if (!line.trim()) continue;
          const reply = WorkerReplySchema.parse(JSON.parse(line)) as WorkerReply;
          if (reply.type === "ready" || reply.type === "fatal") ready?.resolve(reply);
          else pending.get(reply.id)?.resolve(reply);
        }
      }
    } catch (error) {
      fail(new Error(`The embedding worker sent an invalid reply: ${error instanceof Error ? error.message : String(error)}`));
    }
  })();

  const wait = <T>(register: (p: Pending) => void, timeoutMs: number, what: string) => {
    const { promise, resolve, reject } = Promise.withResolvers<T>();
    if (failure) {
      reject(failure);
      return promise;
    }
    const timer = setTimeout(() => fail(new Error(`The embedding worker did not ${what} within ${Math.round(timeoutMs / 1000)} s`)), timeoutMs);
    register({
      resolve: reply => { clearTimeout(timer); resolve(reply as T); },
      reject: error => { clearTimeout(timer); reject(error); },
    });
    return promise;
  };

  try {
    const first = await wait<WorkerReply>(p => { ready = p; }, READY_TIMEOUT_MS, "load the model");
    if (first.type === "fatal") throw new EmbeddingUnavailable(first.error);
  } catch (error) {
    child.kill("SIGKILL");
    throw error;
  } finally {
    ready = undefined;
  }
  const loadMs = performance.now() - started;
  let next = 0;
  const dimensions = spec.dimensions;

  return {
    profile, profileHash: profileHash(profile), dimensions, loadMs, pid: child.pid,
    async embed(kind, texts) {
      const out: Float32Array[] = [];
      for (let from = 0; from < texts.length; from += MAX_TEXTS_PER_REQUEST) {
        const slice = texts.slice(from, from + MAX_TEXTS_PER_REQUEST);
        const id = next++;
        const reply = await wait<WorkerReply>(p => {
          pending.set(id, p);
          child.stdin.write(`${JSON.stringify({ id, kind, texts: slice })}\n`);
          child.stdin.flush();
        }, REQUEST_BASE_MS + REQUEST_PER_TEXT_MS * slice.length, "answer");
        pending.delete(id);
        if (reply.type === "error") throw new Error(`Embedding failed: ${reply.error}`);
        if (reply.type !== "vectors" || reply.chunks.length !== slice.length) throw new Error("The embedding worker sent a mismatched reply");
        if (kind === "query" && reply.chunks.some(c => c !== 1)) throw new Error("The embedding worker sent several vectors for a query");
        out.push(...decodeVectors(reply.data, reply.chunks, dimensions));
      }
      return out;
    },
    async close() {
      failure ??= new Error("The embedder is closed");
      // Closing stdin makes the worker kill itself, skipping native finalizers.
      try { child.stdin.end(); } catch { /* already gone */ }
      // A pending timer would keep the CLI alive, so clear it as soon as the worker is gone.
      const { promise: deadline, resolve } = Promise.withResolvers<boolean>();
      const timer = setTimeout(() => resolve(false), 2000);
      const exited = await Promise.race([child.exited.then(() => true), deadline]);
      clearTimeout(timer);
      if (!exited) child.kill("SIGKILL");
    },
  };
}
