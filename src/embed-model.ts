import { createHash } from "node:crypto";
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readdirSync, readFileSync, renameSync, rmdirSync, rmSync, statSync, writeSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { z } from "zod";
import { embeddingModels, paths, weightVariants } from "./config";

/**
 * Local embedding models. Every supported model is pinned to one upstream revision and every file to
 * its SHA-256 digest, so an install can never pick up an unreviewed update or arbitrary code: the
 * worker loads a tokenizer description and ONNX weights, nothing executable. Only `ompa embedding
 * model install` downloads; every other command reads what is already on disk.
 */

export type WeightVariant = (typeof weightVariants)[number];
export const ModelName = z.enum(embeddingModels);
export type ModelName = z.infer<typeof ModelName>;

interface Artifact {
  file: string;
  size: number;
  sha256: string;
}

export interface ModelSpec {
  name: ModelName;
  description: string;
  repository: string;
  revision: string;
  license: string;
  dimensions: number;
  maxTokens: number;
  prefixes: { query: string; passage: string };
  languages: string;
  /**
   * Weakest cosine similarity kept as a semantic candidate. Model-specific, never universal: E5
   * similarities cluster high. Calibrated on benchmarks/semantic.toml, where labeled answers scored
   * 0.75 to 0.89 and the best match for unanswerable questions about 0.80. No floor separates them, so
   * this one sits just under the weakest answer and only removes far neighbours; candidateLimit and
   * the evaluation engines handle the rest.
   */
  similarityFloor: number;
  /** Tokenizer and configuration files shared by every weight variant. */
  common: Artifact[];
  weights: Record<WeightVariant, Artifact>;
}

export const models: Record<ModelName, ModelSpec> = {
  "multilingual-e5-small": {
    name: "multilingual-e5-small",
    description: "Multilingual E5 small: 384 dimensions, about 100 languages",
    repository: "Xenova/multilingual-e5-small",
    revision: "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
    license: "MIT",
    dimensions: 384,
    maxTokens: 512,
    prefixes: { query: "query: ", passage: "passage: " },
    languages: "about 100 languages, including cross-language matches",
    similarityFloor: 0.74,
    common: [
      { file: "config.json", size: 658, sha256: "cb99455288675345e1a4f411438d5d0adbba5fbd3a67ea4fb03c015433b996c1" },
      { file: "tokenizer.json", size: 17082730, sha256: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39" },
      { file: "tokenizer_config.json", size: 443, sha256: "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b" },
      { file: "special_tokens_map.json", size: 167, sha256: "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7" },
    ],
    weights: {
      int8: { file: "onnx/model_quantized.onnx", size: 118308185, sha256: "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193" },
      fp32: { file: "onnx/model.onnx", size: 470268533, sha256: "4aa845c27760e06e9a686b9d8b5d440eae4b6612cd09e5b522b716d3941f77ff" },
    },
  },
};

/** Versions that change the numbers a model produces. Part of every profile. */
export const RUNTIME = { onnxruntime: "1.30.0", tokenizers: "0.2.0" } as const;
/** Bump when the text sent for a document or the way it is split changes. */
export const PROJECTION_VERSION = 1;
/** Tokens shared by neighbouring chunks of a long document. */
export const CHUNK_OVERLAP = 64;

/** Everything that determines a vector. Vectors from different profiles are never mixed. */
export interface Profile {
  model: ModelName;
  repository: string;
  revision: string;
  weights: WeightVariant;
  artifacts: Record<string, string>;
  runtime: typeof RUNTIME | { worker: string };
  device: "cpu";
  prefixes: { query: string; passage: string };
  pooling: "mean";
  normalization: "l2";
  dimensions: number;
  maxTokens: number;
  chunkOverlap: number;
  /** One sequence per inference, no padding: results do not depend on what else is in a batch. */
  inputPolicy: "single-sequence";
  queryPolicy: "mean-of-chunks";
  projection: number;
}

export function profileOf(name: ModelName, weights: WeightVariant, worker?: { path: string; digest: string }): Profile {
  const spec = models[name];
  const artifacts = Object.fromEntries([...spec.common, spec.weights[weights]].map(a => [a.file, a.sha256]));
  return {
    model: name, repository: spec.repository, revision: spec.revision, weights, artifacts,
    runtime: worker ? { worker: worker.digest } : RUNTIME, device: "cpu", prefixes: spec.prefixes, pooling: "mean",
    normalization: "l2", dimensions: spec.dimensions, maxTokens: spec.maxTokens, chunkOverlap: CHUNK_OVERLAP,
    inputPolicy: "single-sequence", queryPolicy: "mean-of-chunks", projection: PROJECTION_VERSION,
  };
}

/** A short, stable fingerprint of a profile. */
export function profileHash(profile: Profile) {
  return createHash("sha256").update(canonical(profile)).digest("hex").slice(0, 32);
}

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.keys(value).sort().map(k => `${JSON.stringify(k)}:${canonical((value as Record<string, unknown>)[k])}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

export function modelsRoot() {
  return join(paths().cacheDir, "models");
}

export function modelDir(name: ModelName) {
  return join(modelsRoot(), name, models[name].revision);
}

const Manifest = z.strictObject({
  model: ModelName,
  revision: z.string(),
  weights: z.enum(weightVariants),
  files: z.record(z.string(), z.strictObject({ size: z.int(), sha256: z.string() })),
  installed: z.int(),
});
type Manifest = z.infer<typeof Manifest>;

const manifestPath = (name: ModelName, weights: WeightVariant) => join(modelDir(name), `manifest-${weights}.json`);
const artifactsOf = (name: ModelName, weights: WeightVariant) => [...models[name].common, models[name].weights[weights]];

export interface InstallState {
  model: ModelName;
  weights: WeightVariant;
  installed: boolean;
  directory: string;
  bytes: number;
  /** Set when files are present but do not match the pinned sizes. */
  problem?: string;
}

/** Cheap check from the manifest and file sizes. `verifyModel` reads every byte. */
export function installState(name: ModelName, weights: WeightVariant): InstallState {
  const directory = modelDir(name);
  const state: InstallState = { model: name, weights, installed: false, directory, bytes: 0 };
  const file = manifestPath(name, weights);
  if (!existsSync(file)) {
    return existsSync(join(directory, models[name].weights[weights].file))
      ? { ...state, problem: "The install record is missing. Run 'ompa embedding model install' again." }
      : state;
  }
  let manifest: Manifest;
  try { manifest = Manifest.parse(JSON.parse(readFileSync(file, "utf8"))); } catch {
    return { ...state, problem: "The install record is damaged. Run 'ompa embedding model install' again." };
  }
  if (manifest.model !== name || manifest.weights !== weights || manifest.revision !== models[name].revision) {
    return { ...state, problem: "The install record names a different model. Run 'ompa embedding model install' again." };
  }
  for (const a of artifactsOf(name, weights)) {
    const path = join(directory, a.file);
    const size = existsSync(path) ? statSync(path).size : -1;
    if (size !== a.size || manifest.files[a.file]?.sha256 !== a.sha256 || manifest.files[a.file]?.size !== a.size) {
      return { ...state, problem: `${a.file} is missing or changed. Run 'ompa embedding model install' again.` };
    }
    state.bytes += size;
  }
  return { ...state, installed: true };
}

async function digest(path: string) {
  const hasher = new Bun.CryptoHasher("sha256");
  for await (const chunk of Bun.file(path).stream()) hasher.update(chunk);
  return hasher.digest("hex");
}

/** Reads every installed file and compares it with the pinned digest. */
export async function verifyModel(name: ModelName, weights: WeightVariant): Promise<string[]> {
  const problems: string[] = [];
  for (const a of artifactsOf(name, weights)) {
    const path = join(modelDir(name), a.file);
    if (!existsSync(path)) { problems.push(`${a.file} is missing`); continue; }
    if (statSync(path).size !== a.size) { problems.push(`${a.file} has the wrong size`); continue; }
    if (await digest(path) !== a.sha256) problems.push(`${a.file} does not match its pinned SHA-256 digest`);
  }
  return problems;
}

const IDLE_TIMEOUT_MS = 60_000;

/**
 * Downloads each missing or damaged artifact to a scratch file, verifies its size and digest, then
 * publishes it by atomic rename. A failed or interrupted install leaves no file in place that could be
 * mistaken for a verified one; the manifest is written last.
 */
export async function installModel(name: ModelName, weights: WeightVariant, progress?: (line: string) => void): Promise<InstallState> {
  const spec = models[name];
  const directory = modelDir(name);
  mkdirSync(join(directory, "onnx"), { recursive: true, mode: 0o700 });
  // Only clean our own abandoned download files, not another install or a user's files.
  for (const file of [...artifactsOf(name, weights).map(a => join(directory, a.file)), manifestPath(name, weights)]) {
    const dir = dirname(file);
    const prefix = `${basename(file)}.partial-`;
    for (const entry of readdirSync(dir)) {
      if (!entry.startsWith(prefix) || !/^[1-9]\d*$/.test(entry.slice(prefix.length))) continue;
      try { process.kill(Number(entry.slice(prefix.length)), 0); }
      catch (error) {
        if ((error as NodeJS.ErrnoException).code === "ESRCH") rmSync(join(dir, entry), { force: true });
      }
    }
  }
  const files: Manifest["files"] = {};
  for (const a of artifactsOf(name, weights)) {
    const target = join(directory, a.file);
    if (existsSync(target) && statSync(target).size === a.size && await digest(target) === a.sha256) {
      files[a.file] = { size: a.size, sha256: a.sha256 };
      continue;
    }
    // The base URL is overridable only to test the download and verification path offline.
    const url = `${process.env.OMPA_MODEL_BASE_URL || "https://huggingface.co"}/${spec.repository}/resolve/${spec.revision}/${a.file}`;
    const scratch = `${target}.partial-${process.pid}`;
    try {
      await download(url, scratch, a, progress);
      renameSync(scratch, target);
    } finally {
      rmSync(scratch, { force: true });
    }
    files[a.file] = { size: a.size, sha256: a.sha256 };
  }
  const manifest: Manifest = { model: name, revision: spec.revision, weights, files, installed: Date.now() };
  const file = manifestPath(name, weights);
  await Bun.write(`${file}.partial-${process.pid}`, JSON.stringify(manifest, null, 2));
  renameSync(`${file}.partial-${process.pid}`, file);
  return installState(name, weights);
}

async function download(url: string, scratch: string, a: Artifact, progress?: (line: string) => void) {
  const controller = new AbortController();
  let timer = setTimeout(() => controller.abort(), IDLE_TIMEOUT_MS);
  const response = await fetch(url, { signal: controller.signal, redirect: "follow" }).catch(error => {
    clearTimeout(timer);
    throw new Error(`Cannot download ${a.file}: ${error instanceof Error ? error.message : String(error)}`);
  });
  if (!response.ok || !response.body) {
    clearTimeout(timer);
    throw new Error(`Cannot download ${a.file}: HTTP ${response.status}`);
  }
  const fd = openSync(scratch, "w", 0o600);
  const hasher = new Bun.CryptoHasher("sha256");
  let received = 0;
  let shown = 0;
  try {
    for await (const chunk of response.body) {
      clearTimeout(timer);
      timer = setTimeout(() => controller.abort(), IDLE_TIMEOUT_MS);
      received += chunk.byteLength;
      if (received > a.size) throw new Error(`${a.file} is larger than its pinned size; the download was discarded`);
      hasher.update(chunk);
      for (let offset = 0; offset < chunk.byteLength;) offset += writeSync(fd, chunk, offset);
      if (progress && received - shown > 4 * 1024 * 1024) {
        shown = received;
        progress(`${a.file}: ${(received / 1048576).toFixed(0)} of ${(a.size / 1048576).toFixed(0)} MiB`);
      }
    }
    fsyncSync(fd);
  } finally {
    clearTimeout(timer);
    closeSync(fd);
  }
  if (received !== a.size) throw new Error(`${a.file} download was incomplete (${received} of ${a.size} bytes); nothing was installed`);
  if (hasher.digest("hex") !== a.sha256) throw new Error(`${a.file} does not match its pinned SHA-256 digest; the download was discarded`);
}

/** Removes the files of one weight variant, and shared files when no variant is left. */
export function removeModel(name: ModelName, weights: WeightVariant): boolean {
  const directory = modelDir(name);
  if (!existsSync(directory)) return false;
  const had = existsSync(manifestPath(name, weights)) || existsSync(join(directory, models[name].weights[weights].file));
  rmSync(manifestPath(name, weights), { force: true });
  rmSync(join(directory, models[name].weights[weights].file), { force: true });
  const others = weightVariants.some(w => w !== weights &&
    (existsSync(manifestPath(name, w)) || existsSync(join(directory, models[name].weights[w].file))));
  if (!others) {
    for (const artifact of models[name].common) rmSync(join(directory, artifact.file), { force: true });
    for (const dir of [join(directory, "onnx"), directory, join(modelsRoot(), name)]) {
      try { rmdirSync(dir); }
      catch (error) {
        if (!["ENOENT", "ENOTEMPTY", "EEXIST"].includes((error as NodeJS.ErrnoException).code ?? "")) throw error;
      }
    }
  }
  return had;
}
