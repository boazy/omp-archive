import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { installModel, installState, modelDir, models, profileHash, profileOf, removeModel } from "../src/embed-model";

let home: string;
const saved = { cache: process.env.XDG_CACHE_HOME, base: process.env.OMPA_MODEL_BASE_URL };

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "ompa-model-"));
  process.env.XDG_CACHE_HOME = home;
});

afterEach(() => {
  process.env.XDG_CACHE_HOME = saved.cache;
  process.env.OMPA_MODEL_BASE_URL = saved.base;
  rmSync(home, { recursive: true, force: true });
});

function serve(body: (file: string) => Response) {
  const server = Bun.serve({ port: 0, fetch: req => body(new URL(req.url).pathname.split("/resolve/")[1].split("/").slice(1).join("/")) });
  process.env.OMPA_MODEL_BASE_URL = `http://localhost:${server.port}`;
  return server;
}

test("a download that does not match its pinned digest is discarded and nothing is installed", async () => {
  const spec = models["multilingual-e5-small"];
  // Right size, wrong bytes: only the digest can catch it.
  const server = serve(file => {
    const pin = [...spec.common, spec.weights.int8].find(a => a.file === file)!;
    return new Response(new Uint8Array(pin.size));
  });
  try {
    await expect(installModel("multilingual-e5-small", "int8")).rejects.toThrow("pinned SHA-256");
  } finally {
    server.stop(true);
  }
  const dir = modelDir("multilingual-e5-small");
  expect(readdirSync(dir).filter(f => f !== "onnx")).toEqual([]);
  expect(readdirSync(join(dir, "onnx"))).toEqual([]);
  expect(installState("multilingual-e5-small", "int8").installed).toBe(false);
});

test("an oversized or truncated download is rejected without leaving scratch files", async () => {
  const server = serve(() => new Response("tiny"));
  try {
    await expect(installModel("multilingual-e5-small", "int8")).rejects.toThrow("incomplete");
  } finally {
    server.stop(true);
  }
  expect(readdirSync(modelDir("multilingual-e5-small")).some(f => f.includes(".partial-"))).toBe(false);
  expect(removeModel("multilingual-e5-small", "int8")).toBe(false);
  expect(existsSync(join(home, "omp-archive", "models", "multilingual-e5-small"))).toBe(false);
});

test("a missing install record with weights present is damage; removing the model preserves unrelated files", () => {
  const name = "multilingual-e5-small";
  const dir = modelDir(name);
  mkdirSync(join(dir, "onnx"), { recursive: true });
  const note = join(dir, "onnx", "user.partial-notes");
  writeFileSync(note, "kept");
  writeFileSync(join(dir, models[name].weights.int8.file), "incomplete");
  expect(installState(name, "int8").problem).toContain("missing");
  expect(removeModel(name, "int8")).toBe(true);
  expect(existsSync(note)).toBe(true);
  expect(installState(name, "int8").problem).toBeUndefined();
});

test("profiles separate weight variants and pin every artifact", () => {
  const int8 = profileOf("multilingual-e5-small", "int8");
  const fp32 = profileOf("multilingual-e5-small", "fp32");
  expect(profileHash(int8)).not.toBe(profileHash(fp32));
  expect(profileHash(int8)).toBe(profileHash(profileOf("multilingual-e5-small", "int8")));
  expect(int8.artifacts["onnx/model_quantized.onnx"]).toBe("f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193");
  expect(Object.keys(int8.artifacts)).toContain("tokenizer.json");
});
