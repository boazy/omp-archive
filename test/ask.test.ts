import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setImmediate as nextTurn } from "node:timers/promises";
import { Database } from "bun:sqlite";
import { ask, type AskDeps, type AskRequest, type Classification, type JudgeEvaluator, questionTerms, RunBudget } from "../src/ask";
import { SearchCache } from "../src/cache";
import { Settings } from "../src/config";
import { renderQuery } from "../src/display";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import type { Fact } from "../src/extract";
import type { ModelClient, Pricing } from "../src/models";
import { preserve } from "../src/preserve";
import { Store } from "../src/store";
import { memoryReader, SemanticSearch } from "../src/semantic";
import { type Embedder } from "../src/embed-client";
import { profileHash, profileOf } from "../src/embed-model";

const model = ModelId.parse("example/small");
const base = Settings.parse({});
let store: Store;
let dir: string;

/** One session per project with `count` facts; every fact mentions "teapot", and `extra` adds more words. */
async function seed(id: string, project: string, count: number, word: (i: number) => string) {
  const messages: Message[] = Array.from({ length: count }, (_, i) => ({
    id: EntryId.parse(`${id}-${i}`), parent: i ? EntryId.parse(`${id}-${i - 1}`) : null, role: "assistant", text: `Message ${i}`, timestamp: 1_700_000_000_000 + i,
  }));
  const facts: Fact[] = messages.map((m, i) => ({ kind: "recommendation", subject: `Teapot ${word(i)}`, content: `The ${word(i)} teapot ${i}.`,
    status: "proposed", sources: [m.id] }));
  store.save({ id: SessionId.parse(id), project, title: id, created: 1, modified: 2, file: "x", messages },
    await Promise.all(messages.map(m => preserve(m, base))), { summary: id, tags: [], facts, models: [model] });
}

beforeAll(async () => {
  dir = mkdtempSync(join(tmpdir(), "omp-archive-ask-"));
  store = new Store(":memory:");
  // Words appear in nested blocks so that each count below matches exactly that many facts.
  await seed("s-big", "/big", 501, i => [i < 14 && "copper", i < 15 && "brass", i < 100 && "iron", i < 101 && "clay", i < 500 && "glass", "steel"].filter(Boolean).join(" "));
  await seed("s-small", "/small", 20, i => i === 3 ? "chosen porcelain" : i === 4 ? "maybe porcelain" : "porcelain");
});
afterAll(() => { store.close(); rmSync(dir, { recursive: true, force: true }); });

const priced: Pricing = { model, known: true, input: 0.1, output: 0.1 };

/** Fake evaluators: "chosen" is direct, "maybe" an alternative, everything else irrelevant. */
function fakes(options: { pricing?: Pricing[]; costPerCall?: number; approve?: boolean; cache?: SearchCache; failIds?: string[];
  /** Provider attempts per judgment: earlier ones fail and bill, as a fallback chain does. */
  attempts?: number; deferBilling?: boolean;
  /** The model that answers; the first priced model by default. */
  answeredBy?: ModelId; runBudget?: RunBudget; tryPrimary?: boolean } = {}) {
  const calls = { llm: 0, judge: 0, attempts: 0, confirms: 0, opened: [] as string[], prompts: [] as string[], maxInFlight: 0 };
  const answering = options.answeredBy ?? options.pricing?.[0]?.model ?? model;
  let inFlight = 0;
  const classify = (content: string): Classification => content.includes("chosen") ? "direct" : content.includes("maybe") ? "alternative" : "irrelevant";
  const usage = { input: 0, output: 0, cost: 0 };
  const llm: ModelClient = {
    pricing: options.pricing ?? [priced], usage, inferenceFor: () => ({}),
    async complete(_, input, decode, gate) {
      if (gate?.authorize) await gate.authorize(answering);
      else gate?.admit(answering);
      calls.llm++;
      calls.prompts.push(input);
      usage.input += 100;
      usage.cost += options.costPerCall ?? 0;
      gate?.record(options.costPerCall ?? 0, answering);
      const { facts } = JSON.parse(input) as { facts: { id: string; content: string }[] };
      const results = facts.filter(f => classify(f.content) !== "irrelevant" || options.failIds?.includes(f.id))
        .map(f => ({ id: options.failIds?.includes(f.id) ? "zzz" : f.id, class: classify(f.content) }));
      return { model: answering, value: decode(JSON.stringify({ results })) };
    },
    close() {},
  };
  const judge: JudgeEvaluator = {
    model, pricing: options.pricing ?? [priced], usage,
    async classify(_, fact, gate) {
      calls.judge++;
      for (let attempt = 1; attempt <= (options.attempts ?? 1); attempt++) {
        if (options.tryPrimary) {
          const first = options.pricing![0].model;
          gate.admit(first);
          gate.record(0, first);
        }
        if (gate.authorize) await gate.authorize(answering);
        else gate.admit(answering);
        calls.attempts++;
        calls.maxInFlight = Math.max(calls.maxInFlight, ++inFlight);
        // Billing arrives only after every concurrent worker has started its own attempt: each worker
        // reaches its first await within microtasks, so waiting for the next event-loop turn lets all of them admit first.
        if (options.deferBilling) await nextTurn();
        inFlight--;
        usage.cost += options.costPerCall ?? 0;
        gate.record(options.costPerCall ?? 0, answering);
      }
      return { class: classify(fact.content), confidence: 0.9, model: answering };
    },
    close() {},
  };
  const deps: AskDeps = {
    cache: options.cache,
    llm: async () => { calls.opened.push("llm"); return llm; },
    judge: async () => { calls.opened.push("judge"); return judge; },
    confirm: async () => {
      calls.confirms++;
      return options.approve ?? false;
    },
    runBudget: options.runBudget,
  };
  return { calls, deps };
}

const request = (question: string, extra: Partial<AskRequest> = {}): AskRequest =>
  ({ question, keywords: [], filters: {}, engine: "auto", deep: false, context: false, limit: 20, ...extra });
const noAutoDeep = Settings.parse({ search: { autoDeepLimit: 0 } });

describe("automatic engine thresholds", () => {
  test.each([
    ["copper", 14, "direct", 0, 0],
    ["brass", 15, "smol", 15, 0],
    ["iron", 100, "smol", 100, 0],
    ["clay", 101, "judge", 101, 0],
    ["glass", 500, "judge", 500, 0],
    ["steel", 501, "judge", 500, 1],
  ] as const)("%s: %d candidates use %s", async (word, candidates, engine, evaluated, skipped) => {
    const { calls, deps } = fakes();
    const result = await ask(store, request(`Which ${word} one?`, { filters: { project: "/big" } }), noAutoDeep, deps);
    expect(result).toMatchObject({ engine, candidates, evaluated, skipped, complete: skipped === 0 });
    expect(calls.llm).toBe(engine === "smol" ? 1 : 0);
    expect(calls.judge).toBe(engine === "judge" ? evaluated : 0);
  });

  test("--deep evaluates every fact in scope, beyond the judge limit and beyond keyword matches", async () => {
    const { calls, deps } = fakes();
    const result = await ask(store, request("Which copper one?", { filters: { project: "/big" }, deep: true }), noAutoDeep, deps);
    expect(result).toMatchObject({ engine: "judge", candidates: 501, evaluated: 501, skipped: 0, complete: true, deep: true });
    expect(calls.judge).toBe(501);
  });

  test("a small scope is evaluated whole automatically, and filters bound what is sent", async () => {
    const { calls, deps } = fakes();
    const result = await ask(store, request("Which porcelain one did I pick?", { filters: { project: "/small" } }), base, deps);
    expect(result).toMatchObject({ deep: true, scope: 20, candidates: 20, engine: "smol", complete: true });
    expect(result.explain.deep).toBe("automatic");
    expect(calls.prompts.join("")).not.toContain("steel");
    expect(result.results.map(r => [r.class, r.fact.content])).toEqual([["direct", "The chosen porcelain teapot 3."], ["alternative", "The maybe porcelain teapot 4."]]);
    expect(result.counts).toMatchObject({ direct: 1, alternative: 1, irrelevant: 18 });
  });

  test("candidates that exceed the grouped token limit go to the judge instead", async () => {
    const tight = Settings.parse({ search: { autoDeepLimit: 0, llmInputTokenLimit: 1000 } });
    const { calls, deps } = fakes();
    expect((await ask(store, request("Which iron one?", { filters: { project: "/big" } }), tight, deps)).engine).toBe("judge");
    expect(calls.llm).toBe(0);
  });
});

test("automatic evaluation caps additional semantic work without truncating local or deep results", async () => {
  const profile = profileOf("multilingual-e5-small", "int8");
  const embedder: Embedder = {
    profile, profileHash: profileHash(profile), pid: 0, loadMs: 0, dimensions: 384,
    async embed(_, texts) { return texts.map(() => new Float32Array(384).fill(1, 0, 1)); },
    async close() {},
  };
  const reader = await memoryReader(store, base, embedder, "int8", new Map());
  try {
    const options = { embedder, reader, cache: false };
    const { deps } = fakes();
    deps.semantic = options;
    const narrow = await ask(store, request("chosen", { retrieval: "hybrid" }), base, deps);
    expect(narrow).toMatchObject({ engine: "direct", evaluated: 0, explain: { keywordMatches: 1 } });
    const query = request("porcelain", { retrieval: "hybrid", limit: 5 });
    const result = await ask(store, query, base, deps);
    expect(result.explain).toMatchObject({ engine: "smol", keywordMatches: 20, candidates: 30, semanticExcluded: 90 });
    expect(result.evaluated).toBe(30);
    const direct = await ask(store, { ...query, engine: "direct" }, base, deps);
    expect(direct.candidates).toBe(120);
    const uncapped = await ask(store, { ...query, deep: true }, base, deps);
    expect(uncapped.evaluated).toBe(521);
    const limited = Settings.parse({ search: { semantic: { evaluationLimit: 5 } } });
    const free = await ask(store, { ...query, retrieval: "semantic" }, limited, deps);
    expect(free).toMatchObject({ engine: "direct", candidates: 100, evaluated: 0 });
    expect(free.explain.keywordMatches).toBeNull();
    expect(renderQuery("ask", free)).not.toContain("Keyword matches");
    // The stale entry ranks well below the first K. It still must not count as covered.
    const staleReader = { ...reader, hashes: (kind: "fact" | "session", ids: string[]) => {
      const hashes = reader.hashes(kind, ids);
      hashes.set("500", "changed");
      return hashes;
    } };
    const search = SemanticSearch.open(store, limited, { ...options, reader: staleReader });
    const runs = search.facts(await search.query("teapot"), {}, 1);
    expect(runs).toMatchObject({ stale: 1, inScope: 521, indexed: 520 });
    await search.close();
  } finally { reader.close(); }
});

describe("explicit engines", () => {
  test("direct never opens a model and the limit caps only what is shown", async () => {
    const { calls, deps } = fakes();
    const result = await ask(store, request("Which clay one?", { engine: "direct", limit: 3 }), noAutoDeep, deps);
    expect(result).toMatchObject({ engine: "direct", candidates: 101, complete: true });
    expect(result.results).toHaveLength(3);
    expect(calls.opened).toEqual([]);
  });

  test("smol splits a large set into bounded batches", async () => {
    const { calls, deps } = fakes();
    const result = await ask(store, request("Which clay one?", { engine: "smol" }), noAutoDeep, deps);
    expect(result).toMatchObject({ evaluated: 101, complete: true });
    expect(calls.llm).toBe(3);
  });

  test("an invalid grouped reply is reported as incomplete, not hidden", async () => {
    const { deps } = fakes({ failIds: ["3"] });
    const result = await ask(store, request("Which brass one?", { engine: "smol" }), noAutoDeep, deps);
    expect(result).toMatchObject({ complete: false, failed: 15, evaluated: 0 });
    expect(result.notes.join(" ")).toContain("could not be evaluated");
  });
});

describe("cost guard", () => {
  const expensive: Pricing[] = [{ model, known: true, input: 1000, output: 1000 }];

  test("an estimate over the limit needs approval and fails clearly without it", async () => {
    const { calls, deps } = fakes({ pricing: expensive });
    await expect(ask(store, request("Which clay one?"), noAutoDeep, deps)).rejects.toThrow("Nothing was sent");
    expect(calls.judge).toBe(0);
    const approved = fakes({ pricing: expensive, approve: true });
    expect((await ask(store, request("Which clay one?"), noAutoDeep, approved.deps)).complete).toBe(true);
    const raised = fakes({ pricing: expensive });
    expect((await ask(store, request("Which clay one?", { maxCost: 100 }), noAutoDeep, raised.deps)).complete).toBe(true);
  });

  test("an unknown price is limited by candidate count", async () => {
    const unknown: Pricing[] = [{ model, known: false, input: 0, output: 0 }];
    const strict = Settings.parse({ search: { autoDeepLimit: 0, maxUnpricedCandidates: 100 } });
    await expect(ask(store, request("Which clay one?"), strict, fakes({ pricing: unknown }).deps)).rejects.toThrow("maxUnpricedCandidates");
    expect((await ask(store, request("Which iron one?"), strict, fakes({ pricing: unknown }).deps)).complete).toBe(true);
  });

  test("reported spending stops the run at the approved limit and marks it incomplete", async () => {
    const { calls, deps } = fakes({ costPerCall: 0.05 });
    const result = await ask(store, request("Which clay one?", { engine: "judge" }), Settings.parse({ search: { autoDeepLimit: 0, judge: { concurrency: 1 } } }), deps);
    expect(calls.attempts).toBe(2);
    expect(result).toMatchObject({ complete: false, evaluated: 2, failed: 99 });
  });

  test.each(["judge", "smol"] as const)("an unused expensive fallback does not block a cheap %s primary", async engine => {
    const cheap = { model, known: true, input: 0.01, output: 0.01 };
    const pricey = { model: ModelId.parse("example/large"), known: true, input: 50, output: 50 };
    const q = request("Which iron one?", { engine });
    const primary = await ask(store, q, noAutoDeep, fakes({ pricing: [cheap] }).deps);
    const { calls, deps } = fakes({ pricing: [cheap, pricey] });
    const result = await ask(store, q, noAutoDeep, deps);
    expect(result.complete).toBe(true);
    expect(result.explain.plan.primary).toBe(cheap.model);
    expect(result.explain.costUsd.estimated).toBe(primary.explain.costUsd.estimated);
    expect(calls.confirms).toBe(0);
    const conservative = Settings.parse({ search: { autoDeepLimit: 0,
      [engine === "judge" ? "judge" : "llm"]: { fallbackPolicy: "conservative" } } });
    await expect(ask(store, q, conservative, deps)).rejects.toThrow("Worst-case");
  });

  test.each([false, true])("concurrent fallback escalation asks once before spending (approved=%s)", async approve => {
    const first: Pricing = { model, known: true, input: 0, output: 0 };
    const fallback: Pricing = { model: ModelId.parse("example/costly"), known: true, input: 500, output: 500 };
    const { deps, calls } = fakes({ pricing: [first, fallback], answeredBy: fallback.model, approve, tryPrimary: true });
    const settings = Settings.parse({ search: { maxCostUsd: 0, autoDeepLimit: 0 } });
    const prompts: string[] = [];
    deps.confirm = async message => { prompts.push(message); return approve; };
    const result = await ask(store, request("iron", { engine: "judge" }), settings, deps);
    expect(prompts).toHaveLength(1);
    expect(prompts[0]).toContain("Fallback example/costly");
    expect(result.complete).toBe(approve);
    expect(calls.attempts).toBe(approve ? 100 : 0);
    expect(result.failed).toBe(approve ? 0 : 100);
  });

  test("an early fallback cannot spend the budget for later primary judgments", async () => {
    const primary = { ...priced, input: 1, output: 1 };
    const fallback = { ...primary, model: ModelId.parse("example/secondary"), input: 2 };
    const q = request("copper", { engine: "judge" });
    const pricing = [primary, fallback];
    const plan = await ask(store, { ...q, dryRun: true }, noAutoDeep, fakes({ pricing }).deps);
    const settings = Settings.parse({ search: { autoDeepLimit: 0, maxCostUsd: plan.explain.costUsd.estimated, judge: { concurrency: 1 } } });
    const { deps, calls } = fakes({ pricing });
    const judge = await deps.judge();
    let primaries = 0;
    judge.classify = async (_, __, gate) => {
      await gate.authorize!(primary.model);
      gate.record(0, primary.model);
      if (++primaries === 1) {
        await gate.authorize!(fallback.model);
        gate.record(0, fallback.model);
      }
      return { class: "irrelevant", confidence: 1, model: primary.model };
    };
    const run = await ask(store, q, settings, deps);
    expect(primaries).toBe(14);
    expect(calls.confirms).toBe(1);
    expect(run).toMatchObject({ failed: 1, evaluated: 13, explain: { requests: 14 } });
    expect(run.notes.join(" ")).toContain("Fallback example/secondary not approved");
  });

  test("a pending fallback prompt does not block concurrent primary requests", async () => {
    const primary = { ...priced, input: 0, output: 0 };
    const fallback = { ...priced, model: ModelId.parse("example/secondary") };
    const settings = Settings.parse({ search: { autoDeepLimit: 0, maxCostUsd: 0, judge: { concurrency: 2 } } });
    const { deps } = fakes({ pricing: [primary, fallback] });
    const judge = await deps.judge();
    const prompting = Promise.withResolvers<void>();
    let first = true, sent = 0, sentBeforeAnswer = 0;
    deps.confirm = async () => {
      prompting.resolve();
      await nextTurn();
      sentBeforeAnswer = sent;
      return false;
    };
    judge.classify = async (_, __, gate) => {
      if (first) {
        first = false;
        await gate.authorize!(fallback.model);
      } else {
        await prompting.promise;
        await gate.authorize!(primary.model);
        sent++;
        gate.record(0, primary.model);
      }
      return { class: "direct", confidence: 1, model: primary.model };
    };
    const run = await ask(store, request("copper", { engine: "judge" }), settings, deps);
    expect(sentBeforeAnswer).toBe(13);
    expect(run).toMatchObject({ failed: 1, evaluated: 13 });
  });

  test("a dry run plans the default judge for a small scope without requesting approval or sending facts", async () => {
    const primary = { ...priced, input: 0.01, output: 0.01 };
    const fallback = { ...priced, model: ModelId.parse("example/expensive"), input: 25, output: 50 };
    const { calls, deps } = fakes({ pricing: [primary, fallback] });
    const result = await ask(store, request("some question", {
      filters: { project: "/big", until: 1_700_000_000_299 }, dryRun: true,
    }), base, deps);
    expect(result).toMatchObject({ deep: true, candidates: 300, engine: "judge", evaluated: 0, results: [],
      explain: { dryRun: true, requests: 0, plan: { primary: model, fallbacks: [fallback.model], requests: 300, requiresApproval: false } } });
    expect(result.explain.costUsd.estimated!).toBeLessThan(0.1);
    expect(calls).toMatchObject({ llm: 0, judge: 0, confirms: 0 });
    expect(renderQuery("ask", result)).toContain("Primary estimate");
  });

  test("16 concurrent workers with unbilled fallback attempts never commit more than the approved amount", async () => {
    // Approval covers exactly one attempt per judgment, with no margin added. Every judgment here needs
    // two billed attempts (primary, then fallback), and no bill arrives until all running workers have
    // started. Unreported costs keep their estimate. Without reservations, workers would keep starting
    // while earlier attempts were unbilled, overshooting by up to a full round of 16.
    const pricey: Pricing[] = [{ model, known: true, input: 50, output: 50 }];
    const { calls, deps } = fakes({ pricing: pricey, approve: true, attempts: 2, deferBilling: true });
    const settings = Settings.parse({ search: { autoDeepLimit: 0, judge: { concurrency: 16 } } });
    const result = await ask(store, request("Which iron one?", { engine: "judge" }), settings, deps);
    expect(calls.maxInFlight).toBe(16);
    // 100 attempts fit in the approval; per-fact estimates differ slightly, so slightly fewer may.
    expect(calls.attempts).toBeGreaterThan(90);
    expect(calls.attempts).toBeLessThanOrEqual(100);
    expect(result).toMatchObject({ complete: false });
    expect(result.explain.requests).toBe(calls.attempts);
    expect(result.explain.costUsd).toMatchObject({ reported: null, unreportedRequests: calls.attempts });
  });

  const unknown: Pricing = { model: ModelId.parse("example/unpriced"), known: false, input: 0, output: 0 };
  const pricedFallback: Pricing = { model: ModelId.parse("example/large"), known: true, input: 50, output: 50 };
  const free: Pricing = { model: ModelId.parse("example/free"), known: true, input: 0, output: 0 };

  test("an unpriced model in the chain does not switch off the USD limit, even at maxCostUsd 0", async () => {
    const zero = Settings.parse({ search: { autoDeepLimit: 0, maxCostUsd: 0 } });
    const { calls, deps } = fakes({ pricing: [unknown, pricedFallback], answeredBy: pricedFallback.model, tryPrimary: true });
    const result = await ask(store, request("Which iron one?", { engine: "judge" }), zero, deps);
    expect(result).toMatchObject({ complete: false, failed: 100 });
    expect(calls.attempts).toBe(0);
    // Free models never need headroom.
    const freeRun = fakes({ pricing: [free] });
    expect((await ask(store, request("Which iron one?", { engine: "judge" }), zero, freeRun.deps)).complete).toBe(true);
    expect(freeRun.calls.confirms).toBe(0);
  });

  test("a priced model in the chain does not switch off the unpriced candidate count", async () => {
    const strict = Settings.parse({ search: { autoDeepLimit: 0, maxUnpricedCandidates: 50, maxCostUsd: 100 } });
    const { calls, deps } = fakes({ pricing: [pricedFallback, unknown], answeredBy: unknown.model, tryPrimary: true });
    const result = await ask(store, request("Which iron one?", { engine: "judge" }), strict, deps);
    expect(result).toMatchObject({ complete: false, evaluated: 50, failed: 50 });
    expect(calls.attempts).toBe(50);
  });

  test("the unpriced count applies to every attempt, fallbacks included, and approval adds no margin", async () => {
    // Approval covers each of the 100 candidates once; a second attempt per judgment uses that up halfway.
    const strict = Settings.parse({ search: { autoDeepLimit: 0, maxUnpricedCandidates: 10, judge: { concurrency: 1 } } });
    const { calls, deps } = fakes({ pricing: [unknown], approve: true, attempts: 2 });
    const result = await ask(store, request("Which iron one?", { engine: "judge" }), strict, deps);
    expect(calls.confirms).toBe(1);
    expect(calls.attempts).toBe(100);
    expect(result).toMatchObject({ complete: false, evaluated: 50, failed: 50 });
    expect(result.explain.costUsd).toEqual({ reported: null, estimated: null, unreportedRequests: 100 });
  });

  test("a free model reports zero cost rather than an unknown one", async () => {
    const result = await ask(store, request("Which brass one?"), noAutoDeep, fakes({ pricing: [free] }).deps);
    expect(result.explain.costUsd).toEqual({ reported: 0, estimated: 0, unreportedRequests: 0 });
  });
});

describe("shared run budget", () => {
  const pricey: Pricing[] = [{ model, known: true, input: 50, output: 50 }];
  const question = request("Which brass one?", { engine: "smol" });

  test("approval and spending accumulate across searches that share a budget, and warm runs spend nothing", async () => {
    const estimate = (await ask(store, question, noAutoDeep, fakes({ pricing: pricey, approve: true }).deps)).explain.costUsd.estimated!;
    const limits = Settings.parse({ search: { autoDeepLimit: 0, maxCostUsd: estimate * 1.5 } });
    // Alone, each search fits its own limit.
    for (let run = 0; run < 2; run++) {
      const alone = fakes({ pricing: pricey });
      expect((await ask(store, question, limits, alone.deps)).complete).toBe(true);
      expect(alone.calls.confirms).toBe(0);
    }
    const shared = new RunBudget(limits.search);
    const cache = new SearchCache(":memory:");
    const first = fakes({ pricing: pricey, runBudget: shared, cache });
    expect((await ask(store, question, limits, first.deps)).complete).toBe(true);
    expect(shared.spent).toBeCloseTo(estimate);
    // A warm repeat is answered from the cache and leaves the budget alone.
    const warm = fakes({ pricing: pricey, runBudget: shared, cache });
    expect((await ask(store, question, limits, warm.deps)).explain.cacheHits).toBe(15);
    expect(warm.calls.llm).toBe(0);
    expect(shared.spent).toBeCloseTo(estimate);
    // A second cold search would take the run past its limit, so it needs approval.
    const declined = fakes({ pricing: pricey, runBudget: shared });
    await expect(ask(store, question, limits, declined.deps)).rejects.toThrow("already committed");
    expect(declined.calls.llm).toBe(0);
    const approved = fakes({ pricing: pricey, runBudget: shared, approve: true });
    expect((await ask(store, question, limits, approved.deps)).complete).toBe(true);
    expect(shared.maxCostUsd).toBeCloseTo(estimate * 2);
    expect(shared.spent).toBeCloseTo(estimate * 2);
    cache.close();
  });

  test("a per-search cost limit cannot be combined with a shared budget", async () => {
    const shared = new RunBudget(noAutoDeep.search);
    await expect(ask(store, request("Which brass one?", { maxCost: 1 }), noAutoDeep, fakes({ runBudget: shared }).deps)).rejects.toThrow("RunBudget");
  });
});

test("the cache answers repeats without model calls, keys on the model, and stores no text", async () => {
  const path = join(dir, "search.sqlite");
  const cache = new SearchCache(path);
  const first = fakes({ cache });
  await ask(store, request("Which   brass one?"), noAutoDeep, first.deps);
  const again = fakes({ cache });
  const result = await ask(store, request("Which brass one?"), noAutoDeep, again.deps);
  expect(again.calls.llm).toBe(0);
  expect(result.explain.cacheHits).toBe(15);
  const judged = fakes({ cache });
  await ask(store, request("Which brass one?", { engine: "judge" }), noAutoDeep, judged.deps);
  expect(judged.calls.judge).toBe(15);
  const rejudged = fakes({ cache });
  await ask(store, request("Which brass one?", { engine: "judge" }), noAutoDeep, rejudged.deps);
  expect(rejudged.calls.judge).toBe(0);
  const otherQuestion = fakes({ cache });
  await ask(store, request("Which brass one did I buy?", { engine: "judge" }), noAutoDeep, otherQuestion.deps);
  expect(otherQuestion.calls.judge).toBe(15);
  cache.close();
  const raw = readFileSync(path, "latin1");
  for (const secret of ["brass", "teapot", "Which"]) expect(raw).not.toContain(secret);
});

describe("cache attribution and expiry", () => {
  const primary: Pricing = { model, known: true, input: 0.1, output: 0.1 };
  const fallback: Pricing = { model: ModelId.parse("example/fallback"), known: true, input: 0.1, output: 0.1 };
  const other: Pricing = { model: ModelId.parse("example/other"), known: true, input: 0.1, output: 0.1 };

  test.each(["smol", "judge"] as const)("%s: a cached answer belongs to the model that gave it", async engine => {
    const cache = new SearchCache(":memory:");
    const brass = request("Which brass one?", { engine });
    const count = (calls: { llm: number; judge: number }) => engine === "smol" ? calls.llm : calls.judge;
    // The fallback answers; explain names it alone, not the configured chain.
    const cold = fakes({ cache, pricing: [primary, fallback], answeredBy: fallback.model });
    expect((await ask(store, brass, noAutoDeep, cold.deps)).explain.models).toEqual([fallback.model]);
    // A chain without the fallback cannot reuse its answer as the primary's.
    const primaryOnly = fakes({ cache, pricing: [primary] });
    const fresh = await ask(store, brass, noAutoDeep, primaryOnly.deps);
    expect(count(primaryOnly.calls)).toBeGreaterThan(0);
    expect(fresh.explain).toMatchObject({ cacheHits: 0, models: [model] });
    // Another chain that includes the fallback reuses it, credited to the fallback.
    const withFallback = fakes({ cache, pricing: [other, fallback] });
    const warm = await ask(store, brass, noAutoDeep, withFallback.deps);
    expect(count(withFallback.calls)).toBe(0);
    expect(warm.explain).toMatchObject({ cacheHits: 15, models: [fallback.model], requests: 0 });
    cache.close();
  });

  test("an expired entry is deleted on read, so no later read revives it", () => {
    const cache = new SearchCache(":memory:");
    const day = 86_400_000;
    cache.put("k", { class: "direct" }, 0);
    expect(cache.get("k", 1, day / 2)).toEqual({ class: "direct" });
    // Used at half a day, so expired once a day and a half has passed with maxAgeDays 1.
    expect(cache.get("k", 1, 2 * day)).toBeUndefined();
    expect(cache.get("k", 90, 2 * day)).toBeUndefined();
    expect(cache.stats().entries).toBe(0);
    cache.close();
  });

  test("searches honor a custom search.cache.maxAgeDays", async () => {
    const path = join(dir, "aged.sqlite");
    const cache = new SearchCache(path);
    await ask(store, request("Which brass one?"), noAutoDeep, fakes({ cache }).deps);
    const raw = new Database(path);
    raw.run("UPDATE entries SET used = used - ?", [2 * 86_400_000]);
    raw.close();
    const oneDay = Settings.parse({ search: { autoDeepLimit: 0, cache: { maxAgeDays: 1 } } });
    const expired = fakes({ cache });
    expect((await ask(store, request("Which brass one?"), oneDay, expired.deps)).explain.cacheHits).toBe(0);
    expect(expired.calls.llm).toBe(1);
    cache.close();
  });

  test("a cache written in the earlier key format is emptied when opened", () => {
    const path = join(dir, "old-format.sqlite");
    const old = new Database(path);
    old.exec("CREATE TABLE entries (key TEXT PRIMARY KEY, value TEXT NOT NULL, created INTEGER NOT NULL, used INTEGER NOT NULL) WITHOUT ROWID");
    old.run("INSERT INTO entries VALUES ('k', '{}', ?, ?)", [Date.now(), Date.now()]);
    old.close();
    const cache = new SearchCache(path);
    expect(cache.stats().entries).toBe(0);
    cache.put("k", {});
    cache.close();
    const reopened = new SearchCache(path);
    expect(reopened.stats().entries).toBe(1);
    reopened.close();
  });
});

test("question terms skip filler and keep words of any script", () => {
  expect(questionTerms("Which tea kettle did I choose for the office?")).toEqual(["tea", "kettle", "choose", "office"]);
  expect(questionTerms("どのポット?")).toEqual(["どのポット"]);
});

test("context and explain are added on request and rendered", async () => {
  const { deps } = fakes();
  const result = await ask(store, request("Which porcelain one did I pick?", { filters: { project: "/small" }, context: true }), base, deps);
  expect(result.context?.map(c => c.anchor)).toEqual([`fact:${result.results[0].fact.id}`]);
  const text = renderQuery("ask", result, 100);
  expect(text).toContain("direct  ");
  expect(text).toContain("Explain");
  expect(text).toContain("Context for fact:");
});
