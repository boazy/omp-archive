import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ask, type AskDeps, type Classification, type FactInput, type JudgeEvaluator } from "../src/ask";
import { BenchmarkArchive, BenchmarkFile, checkReferences, loadBenchmark, runBenchmark } from "../src/benchmark";
import { Settings } from "../src/config";
import { renderBenchmark } from "../src/display";
import { openEmbedder } from "../src/embed-client";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import { FactSlug, SessionSlug } from "../src/ids";
import { preserve } from "../src/preserve";
import { memoryReader } from "../src/semantic";
import { Store } from "../src/store";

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

/** An invented kitchen archive: a chosen steel kettle, its reason, and a rejected glass one. */
const kitchen = (overrides: Record<string, unknown> = {}) => BenchmarkFile.parse({
  name: "kitchen",
  sessions: [{
    id: "s-kettle", slug: "kettle-choice", title: "Kettle", project: "/home/robin",
    messages: [
      { id: "k1", role: "user", at: "2026-03-01T09:00", text: "Glass or steel kettle?" },
      { id: "k2", parent: "k1", role: "assistant", at: "2026-03-01T09:01", text: "Glass looks nice; steel lasts longer." },
      { id: "k3", parent: "k2", role: "user", at: "2026-03-01T09:05", text: "Steel kettle it is." },
    ],
    facts: [
      { slug: "glass-option", kind: "recommendation", status: "rejected", subject: "Kettle", content: "A glass kettle looks nice.", sources: ["k2"] },
      { slug: "steel-choice", kind: "user_choice", subject: "Kettle", content: "Chose the steel kettle.", sources: ["k3"] },
      { slug: "steel-reason", kind: "finding", subject: "Kettle", content: "A steel kettle lasts longer.", sources: ["k2"] },
    ],
  }],
  cases: [
    { id: "kettle", question: "Which kettle did I choose?", relevant: ["kettle-choice/steel-choice", "kettle-choice/steel-reason"],
      direct: ["kettle-choice/steel-choice"], negatives: ["kettle-choice/glass-option"], sources: ["k3@kettle-choice"] },
    { id: "no-toaster", question: "Which kettle toaster did I buy?", negatives: ["kettle-choice/glass-option"], answerable: false },
    { id: "no-car", question: "Which car did I lease?", answerable: false },
  ],
  ...overrides,
});

/** A scripted judge that records how many requests it sent and how many ran at once. */
function scriptedJudge(decide: (question: string, fact: FactInput) => Classification | Error, price = 0) {
  const state = { sent: 0, active: 0, peak: 0 };
  const judge: JudgeEvaluator = {
    model, pricing: [{ model, known: true, input: price, output: price }], usage: { input: 0, output: 0, cost: 0 },
    async classify(question, fact, gate) {
      gate.admit();
      state.sent++;
      state.peak = Math.max(state.peak, ++state.active);
      try {
        // Yield once, so concurrent workers overlap here.
        await Promise.resolve();
        const verdict = decide(question, fact);
        if (verdict instanceof Error) throw verdict;
        gate.record(0);
        return { class: verdict, confidence: 1, model };
      } finally {
        state.active--;
      }
    },
    close() {},
  };
  return { state, deps: { ...noModels, judge: async () => judge } };
}

// Kettle questions: the choice and the rejected glass option both look direct; nothing answers other questions.
const kettleRule = (question: string, fact: FactInput): Classification => !/kettle/i.test(question) ? "irrelevant"
  : /chose|glass/i.test(fact.content) ? "direct" : "supporting";

test("the public benchmark resolves every reference and measures keyword retrieval alone without a model", async () => {
  const bench = await loadBenchmark(publicFile);
  const archive = await BenchmarkArchive.open(bench, publicFile);
  try { expect(checkReferences(bench, archive.store)).toEqual([]); } finally { archive.close(); }
  const report = await runBenchmark({ ...bench, scales: [] }, publicFile, { cache: true, deps: noModels });
  expect(report).toMatchObject({ engine: "direct", k: 10, complete: true });
  expect(report.cases.every(c => !c.error && c.engine === "direct" && c.pass === "uncached" && c.requests === 0)).toBe(true);
  const [summary] = report.summary;
  expect(summary).toMatchObject({ cases: 15, errors: 0, truncated: 0, unanswerableCorrect: null, unanswerableCases: 0, directPrecision: null,
    requests: 0, cost: { reportedUsd: 0, unreportedRequests: 0, estimatedUsd: 0, unknownCases: 0 }, cacheHits: 0,
    modes: { retrieval: { keyword: 15, semantic: 0, hybrid: 0 }, engines: { direct: 15, smol: 0, judge: 0 }, deep: 0, semanticSkipped: 0, unknown: 0 } });
  // Local ranking no longer lists the whole small scope, so cases whose words miss (plural "backups",
  // "order" against "ordered") count as misses: those are what semantic retrieval is for.
  expect(summary.recallAtK).toBeCloseTo(2 / 3, 10);
  expect(report.retrieval).toBe("keyword");
  expect(report.cases.filter(c => c.recallAtK === 0).map(c => c.id).sort()).toEqual(["both-backups", "february-orders", "june-orders", "project-photo-backup"]);
});

test("hybrid retrieval embeds the benchmark archive in memory and finds evidence without shared words", async () => {
  process.env.OMPA_EMBED_WORKER = join(import.meta.dir, "fixtures/fake-worker.ts");
  const settings = Settings.parse({ embedding: { enabled: true }, search: { semantic: { minSimilarity: 0 } } });
  const bench = kitchen({
    sessions: [{ ...kitchen().sessions[0], facts: [...kitchen().sessions[0].facts,
      { slug: "seat-buy", kind: "user_action", subject: "Study", content: "Purchased an armchair.", sources: ["k3"] }] }],
    cases: [{ id: "seat", question: "Which seat was bought?", relevant: ["kettle-choice/seat-buy"], direct: ["kettle-choice/seat-buy"] }],
  });
  try {
    const keyword = await runBenchmark(bench, join(dir, "x.toml"), { cache: true, settings, deps: noModels });
    expect(keyword.cases[0].recallAtK).toBe(0);
    const hybrid = await runBenchmark(bench, join(dir, "x.toml"), { cache: true, settings, retrieval: "hybrid", precision: "fp16", deps: noModels,
      openEmbedder: () => openEmbedder(settings) });
    expect(hybrid.semantic).toMatchObject({ precision: "fp16", indexes: [{ documents: 4, rows: 4, embedded: 4 }] });
    expect(hybrid.cases.map(c => [c.pass, c.retrieval, c.recallAtK, c.queryCacheHit])).toEqual([["cold", "hybrid", 1, false], ["warm", "hybrid", 1, true]]);
    expect(hybrid.cases[0].reciprocalRank).toBe(1);
    expect(renderBenchmark(hybrid)).toContain("hybrid retrieval");
  } finally {
    delete process.env.OMPA_EMBED_WORKER;
  }
});

/** The kitchen archive with two more kettle facts and an armchair purchase that shares no word with kettle questions. */
const furnished = (overrides: Record<string, unknown>) => {
  const base = kitchen().sessions[0];
  return kitchen({ sessions: [{ ...base, facts: [...base.facts,
    { slug: "kettle-price", kind: "finding", subject: "Kettle", content: "The steel kettle cost forty euros.", sources: ["k3"] },
    { slug: "kettle-size", kind: "finding", subject: "Kettle", content: "The kettle holds one litre.", sources: ["k3"] },
    { slug: "seat-buy", kind: "user_action", subject: "Study", content: "Purchased an armchair.", sources: ["k3"] }] }], ...overrides });
};

test("direct hybrid ranking scores the first K results a search showing K results returns", async () => {
  process.env.OMPA_EMBED_WORKER = join(import.meta.dir, "fixtures/fake-worker.ts");
  // Keywords dominate fusion, so the armchair, the best semantic match, ranks last unless the fused head protects it.
  const settings = Settings.parse({ embedding: { enabled: true }, search: { autoDeepLimit: 0, semantic: { minSimilarity: 0 }, hybrid: { keywordWeight: 10 } } });
  const question = "Which kettle or seat was bought?";
  const bench = furnished({ limit: 4, cases: [{ id: "seat", question, relevant: ["kettle-choice/seat-buy"], direct: ["kettle-choice/seat-buy"] }] });
  const file = join(dir, "furnished.toml");
  const archive = await BenchmarkArchive.open(bench, file);
  const embedder = await openEmbedder(settings);
  try {
    const reader = await memoryReader(archive.store, settings, embedder, settings.embedding.index.precision, new Map());
    const seat = archive.store.fact("kettle-choice/seat-buy").id.value;
    const rankOf = async (limit: number) => {
      const result = await ask(archive.store, { question, keywords: [], filters: {}, engine: "direct", retrieval: "hybrid", deep: false, context: false, limit },
        settings, { ...noModels, semantic: { cache: false, reader, embedder } });
      return result.results.findIndex(r => r.fact.id.value === seat);
    };
    try {
      expect(await rankOf(4)).toBe(3);
      // Fusing every candidate without the head pushes it out of the first four.
      expect(await rankOf(Number.MAX_SAFE_INTEGER)).toBeGreaterThan(3);
    } finally {
      reader.close();
    }
    const report = await runBenchmark(bench, file, { cache: false, settings, retrieval: "hybrid", deps: noModels, openEmbedder: () => openEmbedder(settings) });
    expect(report.cases[0]).toMatchObject({ retrieval: "hybrid", engine: "direct", deep: false, recallAtK: 1, reciprocalRank: 0.25, retrievalReason: null });
    expect(report.search.hybrid).toEqual({ keywordWeight: 10, semanticWeight: 1, rrfConstant: 60 });
    expect(report.semantic).toMatchObject({ dimensions: 384, model: settings.embedding.model.name });
  } finally {
    archive.close();
    await embedder.close();
    delete process.env.OMPA_EMBED_WORKER;
  }
});

test("a model engine evaluates what semantic retrieval found, and a case's explicit deep evaluation is labeled as skipping it", async () => {
  process.env.OMPA_EMBED_WORKER = join(import.meta.dir, "fixtures/fake-worker.ts");
  // Only the nearest neighbour is a candidate, so the judge sees exactly what semantic retrieval chose.
  const settings = Settings.parse({ embedding: { enabled: true }, search: { semantic: { minSimilarity: 0, candidateLimit: 1 } } });
  const seen: string[] = [];
  const { deps } = scriptedJudge((_, fact) => { seen.push(fact.content); return /armchair/.test(fact.content) ? "direct" : "irrelevant"; });
  const seat = { question: "Which seat was bought?", relevant: ["kettle-choice/seat-buy"], direct: ["kettle-choice/seat-buy"] };
  const bench = furnished({ cases: [{ id: "seat", ...seat }, { id: "seat-deep", ...seat, deep: true }] });
  try {
    const report = await runBenchmark(bench, join(dir, "furnished.toml"), { engine: "judge", cache: false, settings, retrieval: "semantic", deps,
      openEmbedder: () => openEmbedder(settings) });
    expect(report.search.autoDeepLimit).toBe(0);
    const [plain, deep] = report.cases;
    expect(plain).toMatchObject({ engine: "judge", retrieval: "semantic", deep: false, candidates: 1, recallAtK: 1, directRecall: 1, retrievalReason: null,
      models: [String(model)] });
    expect(deep).toMatchObject({ engine: "judge", retrieval: "keyword", deep: true, candidates: 6, directRecall: 1 });
    expect(deep.retrievalReason).toContain("Deep evaluation");
    expect(seen.slice(0, 1)).toEqual(["Purchased an armchair."]);
    expect(seen).toHaveLength(7);
    expect(report.summary[0].modes).toEqual({ retrieval: { keyword: 1, semantic: 1, hybrid: 0 }, engines: { direct: 0, smol: 0, judge: 2 }, deep: 1,
      semanticSkipped: 1, unknown: 0 });
  } finally {
    delete process.env.OMPA_EMBED_WORKER;
  }
});

test("direct ranking scores an unanswerable case by whether retrieval returned any candidate", async () => {
  const report = await runBenchmark(kitchen(), "kitchen.toml", { cache: false, deps: noModels });
  expect(report.cases.map(c => [c.id, c.unanswerableEmpty, c.unanswerableCorrect]))
    .toEqual([["kettle", null, null], ["no-toaster", false, null], ["no-car", true, null]]);
  expect(report.summary[0]).toMatchObject({ unanswerableEmpty: 0.5, unanswerableEmptyCases: 2, unanswerableCorrect: null, unanswerableCases: 0 });
});

test("a file rejects duplicate, contradictory and unreachable labels and settings that would raise the user's limits", async () => {
  const problems = (overrides: Record<string, unknown>) => {
    const parsed = BenchmarkFile.safeParse({ ...kitchen(), ...overrides });
    return parsed.success ? [] : parsed.error.issues.map(i => i.message);
  };
  const [kettle] = kitchen().cases;
  expect(problems({ cases: [kettle, kettle] })).toEqual(["Case kettle is listed twice"]);
  expect(problems({ cases: [{ ...kettle, negatives: ["kettle-choice/steel-choice"] }] })).toEqual(["kettle-choice/steel-choice is labeled both direct and negative"]);
  expect(problems({ cases: [{ ...kettle, direct: [] }] })).toEqual(["An answerable case lists at least one direct fact"]);
  expect(problems({ cases: [{ id: "x", question: "q", answerable: false, sources: ["k1@kettle-choice"] }] }))
    .toEqual(["An unanswerable case lists no relevant facts, direct facts or sources"]);
  expect(problems({ limit: 1, cases: [kettle] })).toEqual(["Lists 2 relevant facts, more than limit (1) can show"]);
  expect(problems({ search: { judge: { model: "paid/large" } } })).not.toEqual([]);
  expect(problems({ search: { maxCostUsd: -1 } })).not.toEqual([]);
  expect(problems({ search: { autoDeepLimit: 500 } })).toEqual([expect.stringContaining("set deep = true on a case")]);
  const file = join(dir, "broken.toml");
  writeFileSync(file, "name = ");
  await expect(loadBenchmark(file)).rejects.toThrow("is not valid TOML");
});

test("references are resolved to facts before labels are compared, and unreachable labels are reported", async () => {
  const bench = kitchen();
  const archive = await BenchmarkArchive.open(bench, "kitchen.toml");
  try {
    const shortId = archive.store.fact("kettle-choice/steel-reason").id.toString();
    const [kettle] = bench.cases;
    const variant = (changes: Record<string, unknown>) => checkReferences({ ...bench, cases: [{ ...kettle, ...changes }] }, archive.store);
    expect(variant({ negatives: [shortId] })).toEqual([]);
    const chosen = archive.store.fact("kettle-choice/steel-choice").id.toString();
    expect(variant({ negatives: [chosen] })).toEqual([`kettle: fact ${chosen} is labeled both direct and negative`]);
    expect(variant({ relevant: [...kettle.relevant, shortId] })).toEqual([`kettle: fact ${shortId} is listed twice as relevant`]);
    expect(variant({ negatives: ["kettle-choice/no-such-fact"] })).toEqual([expect.stringContaining("kettle: fact kettle-choice/no-such-fact")]);
    expect(variant({ sources: ["k1@kettle-choice"] })).toEqual(["kettle: message k1@kettle-choice is not a source of any relevant fact, so its evidence can never be found"]);
    expect(variant({ kinds: ["finding"] })).toEqual(["kettle: relevant fact kettle-choice/steel-choice is outside the case's filters, so it can never be found"]);
    expect(variant({ since: "2026-04-01", until: "2026-03-01" })).toEqual(expect.arrayContaining([expect.stringContaining("later than")]));
  } finally {
    archive.close();
  }
});

test("a named archive is read into memory and neither it nor its directory changes", async () => {
  const archiveDir = join(dir, "named");
  const archiveFile = join(archiveDir, "archive.sqlite");
  const store = new Store(archiveFile);
  const settings = Settings.parse({});
  const messages: Message[] = [
    { id: EntryId.parse("m1"), parent: null, role: "user", text: "Which kettle should I buy?", timestamp: Date.parse("2026-03-01T09:00") },
    { id: EntryId.parse("m2"), parent: EntryId.parse("m1"), role: "assistant", text: "Buy the steel kettle.", timestamp: Date.parse("2026-03-01T09:01") },
  ];
  store.save({ id: SessionId.parse("s1"), project: "/home/robin", title: "Kettle", created: messages[0].timestamp, modified: messages[1].timestamp,
    file: "s1.jsonl", messages }, await Promise.all(messages.map(m => preserve(m, settings))), {
    summary: "Kettle", tags: [], slugs: [SessionSlug.parse("kettle-advice")], models: [model],
    facts: [{ kind: "recommendation", status: "proposed", subject: "Kettle", content: "Buy the steel kettle.", slug: FactSlug.parse("steel-kettle"), sources: [messages[1].id] }],
  });
  store.close();
  const before = readFileSync(archiveFile);
  const listing = readdirSync(archiveDir).sort();
  const file = join(dir, "personal.toml");
  writeFileSync(file, `name = "named"\narchive = "named/archive.sqlite"\n[[cases]]\nid = "kettle"\nquestion = "Which kettle?"\n`
    + `relevant = ["kettle-advice/steel-kettle"]\ndirect = ["kettle-advice/steel-kettle"]\nsources = ["m2@kettle-advice"]\n`);
  const report = await runBenchmark(await loadBenchmark(file), file, { cache: false, deps: noModels });
  expect(report.cases[0]).toMatchObject({ recallAtK: 1, reciprocalRank: 1, evidence: true });
  expect(readFileSync(archiveFile).equals(before)).toBe(true);
  expect(readdirSync(archiveDir).sort()).toEqual(listing);
});

test("model engines run cold then warm and measure classes against the labels", async () => {
  const { state, deps } = scriptedJudge(kettleRule);
  const report = await runBenchmark(kitchen(), "kitchen.toml", { engine: "judge", cache: true, deps });
  const cold = report.summary.find(s => s.pass === "cold")!;
  const warm = report.summary.find(s => s.pass === "warm")!;
  expect(report.complete).toBe(true);
  expect(cold).toMatchObject({ cases: 3, errors: 0, falsePositives: 2, unanswerableCorrect: 0.5, unanswerableCases: 2, cacheHits: 0, requests: state.sent });
  expect(warm).toMatchObject({ errors: 0, falsePositives: 2, cacheHits: state.sent, requests: 0 });
  expect(report.cases.find(c => c.id === "kettle" && c.pass === "cold"))
    .toMatchObject({ recallAtK: 1, evidence: true, directPrecision: 0.5, directRecall: 1, falsePositives: 1 });
});

test("failed evaluations are errors with no scores, never a perfect result", async () => {
  const { deps } = scriptedJudge(() => new Error("provider unavailable"));
  // Both cases have keyword candidates; a case without candidates sends nothing, so nothing can fail.
  const report = await runBenchmark(kitchen({ cases: kitchen().cases.slice(0, 2) }), "kitchen.toml", { engine: "judge", cache: false, deps });
  expect(report.complete).toBe(false);
  for (const c of report.cases) {
    expect(c.error).toMatch(/^\d+ of \d+ candidate evaluations failed or stopped at the cost limit$/);
    expect(c).toMatchObject({ pass: "uncached", recallAtK: null, falsePositives: null, unanswerableCorrect: null, unanswerableEmpty: null, directRecall: null,
      engine: "judge", retrieval: "keyword" });
  }
  const [summary] = report.summary;
  expect(summary).toMatchObject({ cases: 2, errors: 2, recallAtK: null, mrr: null, unanswerableCorrect: null, unanswerableCases: 0, falsePositives: 0,
    modes: { retrieval: { keyword: 2, semantic: 0, hybrid: 0 }, engines: { direct: 0, smol: 0, judge: 2 }, unknown: 0 } });
  expect(summary.failedCandidates).toBeGreaterThan(0);
});

test("a judge calling every choice an alternative has zero direct recall despite finding the evidence", async () => {
  const { deps } = scriptedJudge(() => "alternative");
  const report = await runBenchmark(kitchen(), "kitchen.toml", { engine: "judge", cache: false, deps });
  expect(report.summary[0]).toMatchObject({ evidence: 1, directRecall: 0 });
  expect(renderBenchmark(report)).toContain("direct recall 0%");
});

test("a single allowance covers all benchmark cases, including later warm passes", async () => {
  const { deps, state } = scriptedJudge(kettleRule, 1);
  const bench = kitchen();
  const initial = await runBenchmark({ ...bench, cases: bench.cases.slice(0, 1) }, "kitchen.toml", { engine: "judge", cache: false, deps });
  const estimate = initial.cases[0].cost.estimatedUsd!;
  const attempts = state.sent;
  const settings = Settings.parse({ search: { maxCostUsd: estimate * 1.5 } });
  const report = await runBenchmark(bench, "kitchen.toml", { engine: "judge", cache: true, deps, settings });
  expect(state.sent - attempts).toBe(attempts);
  expect(report.cases[1]).toMatchObject({ pass: "warm", requests: 0, cacheHits: attempts });
  expect(report.cases[2].error).toContain("already committed");
  expect(report.complete).toBe(false);
  expect(renderBenchmark(report)).toContain("(partial)");
});

test("a file's model engine needs the command to name it", async () => {
  const { state, deps } = scriptedJudge(kettleRule);
  await expect(runBenchmark(kitchen({ engine: "judge" }), "kitchen.toml", { cache: false, deps })).rejects.toThrow("--engine judge");
  expect(state.sent).toBe(0);
});

test("the user's spending, concurrency and cache settings bound the run; the file can only lower them", async () => {
  const strict = Settings.parse({ search: { maxCostUsd: 0, judge: { concurrency: 1 }, cache: { enabled: false }, semantic: { evaluationLimit: 10 } } });
  const lenient = { search: { maxCostUsd: 1000, judge: { concurrency: 64 }, semantic: { evaluationLimit: 50 } }, cases: kitchen().cases.slice(0, 2) };
  const priced = scriptedJudge(kettleRule, 1000);
  const refused = await runBenchmark(kitchen(lenient), "kitchen.toml", { engine: "judge", cache: true, settings: strict, deps: priced.deps });
  expect(priced.state.sent).toBe(0);
  // A refused approval fails the search before it reports how it ran, so its modes stay unknown.
  expect(refused.cases.every(c => c.error && c.pass === "uncached" && c.engine === null && c.retrieval === null)).toBe(true);
  expect(refused.summary[0].modes.unknown).toBe(2);
  expect(refused.search).toMatchObject({ maxCostUsd: 0, judge: { concurrency: 1 }, semantic: { evaluationLimit: 10 }, cache: { enabled: false } });
  const free = scriptedJudge(kettleRule);
  const report = await runBenchmark(kitchen(lenient), "kitchen.toml", { engine: "judge", cache: true, settings: strict, deps: free.deps });
  expect(report.cases.every(c => !c.error && c.pass === "uncached")).toBe(true);
  expect(free.state.peak).toBe(1);
  const lower = await runBenchmark(kitchen({ ...lenient, search: { semantic: { evaluationLimit: 5 } } }), "kitchen.toml",
    { engine: "judge", cache: false, settings: strict, deps: free.deps });
  expect(lower.search.semantic.evaluationLimit).toBe(5);
});

test("a local rank cut is reported as truncation, not as a model error", async () => {
  const bench = kitchen({ search: { directLimit: 1, llmLimit: 2, judgeLimit: 2, autoDeepLimit: 0, deep: { batchSize: 2 } } });
  const { deps } = scriptedJudge(kettleRule);
  const report = await runBenchmark({ ...bench, cases: bench.cases.slice(0, 1) }, "kitchen.toml", { engine: "judge", cache: false, deps });
  expect(report.cases[0]).toMatchObject({ complete: false, skipped: 1, failed: 0 });
  expect(report.cases[0].error).toBeUndefined();
  expect(report.summary[0]).toMatchObject({ errors: 0, truncated: 1, skippedCandidates: 1, failedCandidates: 0 });
  expect(report.complete).toBe(false);
});

test("recall and precision count the file's limit, not a fixed ten", async () => {
  const bench = kitchen({ limit: 2 });
  const report = await runBenchmark({ ...bench, cases: bench.cases.slice(0, 1) }, "kitchen.toml", { cache: false, deps: noModels });
  expect(report.k).toBe(2);
  expect(report.cases[0]).toMatchObject({ candidates: 3, recallAtK: 1, precisionAtK: 1, falsePositives: 0 });
});
