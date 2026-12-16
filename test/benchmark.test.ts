import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AskDeps, Classification, JudgeEvaluator } from "../src/ask";
import { BenchmarkArchive, checkReferences, loadBenchmark, runBenchmark } from "../src/benchmark";
import { ModelId } from "../src/domain";

const publicFile = join(import.meta.dir, "../benchmarks/public.toml");
const model = ModelId.parse("example/small");
let dir: string;
beforeAll(() => { dir = mkdtempSync(join(tmpdir(), "omp-archive-bench-")); });
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const noModels: Omit<AskDeps, "cache"> = {
  llm: () => { throw new Error("no model in this test"); },
  judge: () => { throw new Error("no model in this test"); },
  confirm: async () => false,
};

test("the public benchmark resolves every reference and ranks locally without a model", async () => {
  const bench = await loadBenchmark(publicFile);
  const archive = await BenchmarkArchive.open(bench, publicFile);
  try { expect(checkReferences(bench, archive.store)).toEqual([]); } finally { archive.close(); }
  const report = await runBenchmark({ ...bench, scales: [] }, publicFile, { cache: true, deps: noModels });
  expect(report.cases.every(c => !c.error && c.engine === "direct" && c.pass === "cold")).toBe(true);
  const [summary] = report.summary;
  expect(summary).toMatchObject({ cases: 15, errors: 0, unanswerableCorrect: null, costUsd: 0, cacheHits: 0 });
  expect(summary.recallAt10).toBe(1);
});

test("unresolved references and bad files are reported, not ignored", async () => {
  const file = join(dir, "broken.toml");
  writeFileSync(file, readFileSync(publicFile, "utf8").replace('relevant = ["standing-desk/desk-choice", "standing-desk/desk-order"]',
    'relevant = ["standing-desk/desk-choice", "standing-desk/no-such-fact"]'));
  const bench = await loadBenchmark(file);
  const archive = await BenchmarkArchive.open(bench, file);
  try { expect(checkReferences(bench, archive.store)).toEqual([expect.stringContaining("direct-desk-choice: fact standing-desk/no-such-fact")]); } finally { archive.close(); }
  writeFileSync(file, 'name = "x"\n[[cases]]\nid = "a"\nquestion = "q"\nanswerable = false\nrelevant = ["1"]');
  await expect(loadBenchmark(file)).rejects.toThrow("unanswerable case lists none");
});

test("model engines run cold then warm on a temporary cache and count false positives and unanswerable cases", async () => {
  const bench = await loadBenchmark(publicFile);
  let calls = 0;
  // A judge that calls everything about desks direct: right for the desk cases, wrong for the missing desk mat.
  const judge: JudgeEvaluator = {
    model, pricing: [{ model, known: true, input: 0, output: 0 }], usage: { input: 0, output: 0, cost: 0 },
    async classify(question, fact) {
      calls++;
      const value: Classification = /desk/i.test(question) && /desk/i.test(fact.content) && fact.kind !== "recommendation" ? "direct" : "irrelevant";
      return { class: value, confidence: 1, model };
    },
    close() {},
  };
  const subset = { ...bench, scales: [], cases: bench.cases.filter(c => ["direct-desk-choice", "missing-desk-mat", "missing-car"].includes(c.id)) };
  const report = await runBenchmark(subset, publicFile, { engine: "judge", cache: true, deps: { ...noModels, judge: async () => judge } });
  const cold = report.summary.find(s => s.pass === "cold")!;
  const warm = report.summary.find(s => s.pass === "warm")!;
  expect(cold).toMatchObject({ cases: 3, errors: 0, unanswerableCorrect: 0.5, falsePositives: 2, cacheHits: 0 });
  expect(warm.cacheHits).toBe(calls);
  expect(report.cases.find(c => c.id === "direct-desk-choice" && c.pass === "cold")).toMatchObject({ recallAt10: 1, evidence: true });
});
