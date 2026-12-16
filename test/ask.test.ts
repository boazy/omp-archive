import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ask, type AskDeps, type AskRequest, type Classification, type JudgeEvaluator, type LlmEvaluator, questionTerms } from "../src/ask";
import { SearchCache } from "../src/cache";
import { Settings } from "../src/config";
import { renderQuery } from "../src/display";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import type { Fact } from "../src/extract";
import type { Pricing } from "../src/models";
import { preserve } from "../src/preserve";
import { Store } from "../src/store";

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
  attempts?: number; deferBilling?: boolean } = {}) {
  const calls = { llm: 0, judge: 0, attempts: 0, opened: [] as string[], prompts: [] as string[], maxInFlight: 0 };
  let inFlight = 0;
  const classify = (content: string): Classification => content.includes("chosen") ? "direct" : content.includes("maybe") ? "alternative" : "irrelevant";
  const usage = { input: 0, output: 0, cost: 0 };
  const llm: LlmEvaluator = {
    pricing: options.pricing ?? [priced], usage,
    async complete(_, input, decode, gate) {
      gate?.admit();
      calls.llm++;
      calls.prompts.push(input);
      usage.input += 100;
      usage.cost += options.costPerCall ?? 0;
      gate?.record(options.costPerCall ?? 0);
      const { facts } = JSON.parse(input) as { facts: { id: string; content: string }[] };
      const results = facts.filter(f => classify(f.content) !== "irrelevant" || options.failIds?.includes(f.id))
        .map(f => ({ id: options.failIds?.includes(f.id) ? "zzz" : f.id, class: classify(f.content) }));
      return { model, value: decode(JSON.stringify({ results })) };
    },
    close() {},
  };
  const judge: JudgeEvaluator = {
    model, pricing: options.pricing ?? [priced], usage,
    async classify(_, fact, gate) {
      calls.judge++;
      for (let attempt = 1; attempt <= (options.attempts ?? 1); attempt++) {
        gate.admit();
        calls.attempts++;
        calls.maxInFlight = Math.max(calls.maxInFlight, ++inFlight);
        // Billing arrives only after every concurrent worker has started its own attempt: each worker
        // reaches its first await within microtasks, so waiting for the next event-loop turn lets all of them admit first.
        if (options.deferBilling) await new Promise(resolve => setImmediate(resolve));
        inFlight--;
        usage.cost += options.costPerCall ?? 0;
        gate.record(options.costPerCall ?? 0);
      }
      return { class: classify(fact.content), confidence: 0.9, model };
    },
    close() {},
  };
  const deps: AskDeps = {
    cache: options.cache,
    llm: async () => { calls.opened.push("llm"); return llm; },
    judge: async () => { calls.opened.push("judge"); return judge; },
    confirm: async () => options.approve ?? false,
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

  test("an expensive fallback is priced into the estimate, so the run needs approval", async () => {
    const cheap = { model, known: true, input: 0.01, output: 0.01 };
    const pricey = { model: ModelId.parse("example/large"), known: true, input: 50, output: 50 };
    // Priced at the primary alone this run would fit the $0.10 limit.
    await expect(ask(store, request("Which iron one?", { engine: "judge" }), noAutoDeep, fakes({ pricing: [cheap, pricey] }).deps))
      .rejects.toThrow("Nothing was sent");
  });

  test("16 concurrent workers with unbilled fallback attempts never commit more than the approved amount", async () => {
    // Approval covers 1.25 times one attempt per judgment. Every judgment here needs two billed
    // attempts (primary, then fallback), and no bill arrives until all running workers have started.
    // Unreported costs keep their estimate. Without reservations, workers would keep starting while
    // earlier attempts were unbilled, overshooting by up to a full round of 16.
    const pricey: Pricing[] = [{ model, known: true, input: 50, output: 50 }];
    const { calls, deps } = fakes({ pricing: pricey, approve: true, attempts: 2, deferBilling: true });
    const settings = Settings.parse({ search: { autoDeepLimit: 0, judge: { concurrency: 16 } } });
    const result = await ask(store, request("Which iron one?", { engine: "judge" }), settings, deps);
    expect(calls.maxInFlight).toBe(16);
    // 100 judgments at 1.25 attempts each fit in the approval; per-fact estimates differ slightly.
    expect(calls.attempts).toBeGreaterThan(110);
    expect(calls.attempts).toBeLessThanOrEqual(127);
    expect(result).toMatchObject({ complete: false });
    expect(result.explain.requests).toBe(calls.attempts);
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
