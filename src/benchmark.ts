import { homedir } from "node:os";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { z } from "zod";
import { ask, type AskDeps, type AskResult, RunBudget } from "./ask";
import { SearchCache } from "./cache";
import { type Engine, engines, type Precision, type Retrieval, retrievals, Settings } from "./config";
import { EmbeddingUnavailable, type Embedder, openEmbedder } from "./embed-client";
import type { Profile } from "./embed-model";
import { memoryReader, type Used } from "./semantic";
import type { SemanticReader } from "./semantic-index";
import { type DateRange, dateRange, parseDay } from "./dates";
import { EntryId, ModelId, SessionId, type Message } from "./domain";
import { errorMessage } from "./errors";
import { factKinds, factStatuses, type Fact, relationTypes } from "./extract";
import { FactSlug, SessionSlug } from "./ids";
import { preserve } from "./preserve";
import { type FactFilters, Store } from "./store";

/**
 * Benchmarks are explicit TOML files. A file either embeds a synthetic archive (`[[sessions]]`) or
 * names an existing archive (`archive = "…"`), which is read into memory and never changed. Nothing
 * a run creates touches the disk. Reports name cases by ID only, so a private question never appears
 * in the output.
 */

const Ref = z.string().min(1);
const Time = z.string().refine(text => Number.isFinite(Date.parse(text)), "Use an ISO date and time, such as 2026-03-01T10:00");

const duplicates = (values: readonly string[]) => [...new Set(values.filter((v, i) => values.indexOf(v) !== i))];

const Case = z.strictObject({
  id: z.string().regex(/^[a-z0-9][a-z0-9-]*$/, "Use lowercase letters, digits and hyphens"),
  question: z.string().min(1),
  keywords: z.array(z.string()).default([]),
  project: z.string().optional(),
  kinds: z.array(z.enum(factKinds)).optional(),
  statuses: z.array(z.enum(factStatuses)).optional(),
  since: z.string().optional(),
  until: z.string().optional(),
  deep: z.boolean().default(false),
  /** Facts that answer or support the answer: short IDs or SESSION/FACT-SLUG. */
  relevant: z.array(Ref).default([]),
  /** The relevant facts that answer directly. A model engine should class exactly these as direct. */
  direct: z.array(Ref).default([]),
  /** Facts that must not be taken as the answer: alternatives, rejected or superseded options, distractors. */
  negatives: z.array(Ref).default([]),
  /** Messages the answer rests on, as ENTRY@SESSION. Each must be a source of a relevant fact. */
  sources: z.array(Ref).default([]),
  answerable: z.boolean().default(true),
  tags: z.array(z.string()).default([]),
}).superRefine((c, ctx) => {
  const issue = (message: string, field?: string) => ctx.addIssue({ code: "custom", message, path: field ? [field] : [] });
  if (c.answerable && !c.direct.length) issue("An answerable case lists at least one direct fact", "direct");
  if (!c.answerable && (c.relevant.length || c.direct.length || c.sources.length)) {
    issue("An unanswerable case lists no relevant facts, direct facts or sources");
  }
  for (const ref of c.direct) if (!c.relevant.includes(ref)) issue(`Every direct fact must also be relevant: ${ref}`, "direct");
  // A rejected alternative can be relevant evidence, but it cannot be the direct answer.
  for (const ref of c.negatives) if (c.direct.includes(ref)) issue(`${ref} is labeled both direct and negative`, "negatives");
  for (const field of ["relevant", "direct", "negatives", "sources"] as const) {
    for (const ref of duplicates(c[field])) issue(`${ref} is listed twice`, field);
  }
});
type Case = z.infer<typeof Case>;

const Session = z.strictObject({
  id: z.string().min(1),
  slug: SessionSlug,
  title: z.string().min(1),
  project: z.string().min(1),
  messages: z.array(z.strictObject({
    id: z.string().min(1), parent: z.string().optional(), role: z.enum(["user", "assistant", "advisor"]), at: Time, text: z.string().min(1),
  })).min(1),
  facts: z.array(z.strictObject({
    slug: FactSlug, kind: z.enum(factKinds), status: z.enum(factStatuses).default("confirmed"), subject: z.string().min(1),
    content: z.string().min(1), reason: z.string().optional(), sources: z.array(z.string()).min(1),
  })).default([]),
  relations: z.array(z.strictObject({ from: FactSlug, type: z.enum(relationTypes), to: FactSlug })).default([]),
}).superRefine((s, ctx) => {
  const issue = (message: string, field: string) => ctx.addIssue({ code: "custom", message, path: [field] });
  const messages = s.messages.map(m => m.id);
  const facts: string[] = s.facts.map(f => f.slug);
  for (const id of duplicates(messages)) issue(`Message ${id} is listed twice`, "messages");
  for (const m of s.messages) if (m.parent !== undefined && !messages.includes(m.parent)) issue(`Message ${m.id} has an unknown parent ${m.parent}`, "messages");
  for (const slug of duplicates(facts)) issue(`Fact ${slug} is listed twice`, "facts");
  for (const f of s.facts) for (const id of f.sources) if (!messages.includes(id)) issue(`Fact ${f.slug} cites an unknown message ${id}`, "facts");
  for (const r of s.relations) for (const slug of [r.from, r.to]) if (!facts.includes(slug)) issue(`A relation names an unknown fact ${slug}`, "relations");
});

const Scale = z.strictObject({
  name: z.string().min(1),
  /** Extra synthetic facts that share these words with the questions, to move candidate counts around the engine limits. */
  distractors: z.int().min(0).max(100_000),
  words: z.array(z.string().min(1)).default([]),
});

/**
 * Search settings a benchmark may change for its own run. Ranking thresholds replace the user's;
 * the spending, concurrency and evaluation limits can only lower them. Models, caching and the engine
 * stay the user's, so a file can never make a run more expensive than the user's configuration allows.
 * Automatic whole-scope evaluation is always off, so every case measures its retrieval; a case asks
 * for whole-scope evaluation with `deep = true`.
 */
const BenchSearch = z.strictObject({
  directLimit: z.number().optional(),
  llmLimit: z.number().optional(),
  llmInputTokenLimit: z.number().optional(),
  judgeLimit: z.number().optional(),
  autoDeepLimit: z.literal(0, { error: "Benchmarks never evaluate a scope whole automatically; set deep = true on a case instead" }).optional(),
  maxCostUsd: z.number().optional(),
  maxUnpricedCandidates: z.number().optional(),
  judge: z.strictObject({ concurrency: z.number().optional() }).optional(),
  deep: z.strictObject({ batchSize: z.number().optional() }).optional(),
  semantic: z.strictObject({
    candidateLimit: z.number().optional(), minSimilarity: z.number().optional(), evaluationLimit: z.number().optional(),
  }).optional(),
  hybrid: z.strictObject({ keywordWeight: z.number().optional(), semanticWeight: z.number().optional(), rrfConstant: z.number().optional() }).optional(),
});

const DISTRACTOR_PREFIX = "distractor-";

export const BenchmarkFile = z.strictObject({
  name: z.string().min(1),
  description: z.string().optional(),
  archive: z.string().min(1).optional(),
  /** A model engine runs only when the command names it too, so a file never starts paid requests by itself. */
  engine: z.enum(engines).default("direct"),
  /** How candidates are found. Semantic and hybrid retrieval embed the archive in memory with the local model. */
  retrieval: z.enum(retrievals).default("keyword"),
  /** Results counted for recall@K and precision@K. */
  limit: z.int().min(1).max(100).default(10),
  /** Settings for this run only, in the same form as config.toml's [search] section; see BenchSearch. */
  search: BenchSearch.default({}),
  sessions: z.array(Session).default([]),
  scales: z.array(Scale).default([]),
  cases: z.array(Case).min(1),
}).superRefine((b, ctx) => {
  const issue = (message: string, path: (string | number)[] = []) => ctx.addIssue({ code: "custom", message, path });
  if (!!b.archive === b.sessions.length > 0) issue("Set either archive or [[sessions]], not both");
  if (b.archive && b.scales.length) issue("Scales add synthetic facts and apply only to embedded sessions", ["scales"]);
  for (const id of duplicates(b.cases.map(c => c.id))) issue(`Case ${id} is listed twice`, ["cases"]);
  for (const name of duplicates(b.scales.map(s => s.name))) issue(`Scale ${name} is listed twice`, ["scales"]);
  for (const id of duplicates(b.sessions.map(s => s.id))) issue(`Session ${id} is listed twice`, ["sessions"]);
  for (const slug of duplicates(b.sessions.map(s => s.slug))) issue(`Session slug ${slug} is used twice`, ["sessions"]);
  b.sessions.forEach((s, i) => {
    if (s.id.startsWith(DISTRACTOR_PREFIX)) issue(`Session IDs starting with ${DISTRACTOR_PREFIX} are reserved for scales`, ["sessions", i, "id"]);
  });
  b.cases.forEach((c, i) => {
    if (c.relevant.length > b.limit) issue(`Lists ${c.relevant.length} relevant facts, more than limit (${b.limit}) can show`, ["cases", i, "relevant"]);
  });
  const search = Settings.safeParse({ search: b.search });
  if (!search.success) for (const problem of search.error.issues) issue(problem.message, ["search", ...problem.path.slice(1).map(String)]);
});
export type BenchmarkFile = z.infer<typeof BenchmarkFile>;

export async function loadBenchmark(file: string): Promise<BenchmarkFile> {
  const text = await Bun.file(file).text().catch(() => { throw new Error(`Cannot read ${file}`); });
  let raw: unknown;
  try { raw = Bun.TOML.parse(text); } catch (error) { throw new Error(`${file} is not valid TOML: ${errorMessage(error)}`); }
  const parsed = BenchmarkFile.safeParse(raw);
  if (!parsed.success) throw new Error(`Check ${file}:\n${errorMessage(parsed.error)}`);
  return parsed.data;
}

const expand = (path: string, base: string) => {
  const home = path.startsWith("~/") ? join(homedir(), path.slice(2)) : path;
  return isAbsolute(home) ? home : resolve(base, home);
};

/** A private archive for one run, held in memory: embedded sessions, or a snapshot of a named archive. */
export class BenchmarkArchive {
  private constructor(readonly store: Store) {}

  static async open(bench: BenchmarkFile, file: string, distractors?: z.infer<typeof Scale>): Promise<BenchmarkArchive> {
    if (bench.archive) {
      try {
        return new BenchmarkArchive(Store.snapshot(expand(bench.archive, dirname(file))));
      } catch (error) {
        throw new Error(`Cannot read the archive ${bench.archive}: ${errorMessage(error)}`);
      }
    }
    const store = new Store(":memory:");
    try {
      const settings = Settings.parse({});
      const model = ModelId.parse("benchmark/fixture");
      for (const s of bench.sessions) {
        const messages: Message[] = s.messages.map(m => ({ id: EntryId.parse(m.id), parent: m.parent ? EntryId.parse(m.parent) : null,
          role: m.role, text: m.text, timestamp: Date.parse(m.at) }));
        const facts: Fact[] = s.facts.map(f => ({ kind: f.kind, status: f.status, subject: f.subject, content: f.content, reason: f.reason ?? null,
          slug: f.slug, sources: f.sources.map(id => EntryId.parse(id)) }));
        const index = new Map(s.facts.map((f, i) => [f.slug as string, i]));
        const relations = s.relations.map(r => ({ from: index.get(r.from)!, type: r.type, to: index.get(r.to)! }));
        const times = messages.map(m => m.timestamp);
        store.save({ id: SessionId.parse(s.id), project: s.project, title: s.title, created: Math.min(...times), modified: Math.max(...times),
          file: "benchmark", messages }, await Promise.all(messages.map(m => preserve(m, settings))),
          { summary: s.title, tags: [], facts, relations, slugs: [s.slug], models: [model] });
        if (store.show(SessionId.parse(s.id), true).slug !== s.slug) throw new Error(`Session slug ${s.slug} is already taken`);
      }
      if (distractors?.distractors) await addDistractors(store, distractors.distractors, distractors.words, settings, model);
    } catch (error) {
      store.close();
      throw error;
    }
    return new BenchmarkArchive(store);
  }

  close() {
    this.store.close();
  }
}

/** Synthetic facts in their own sessions, mentioning the scale's words with unrelated content. */
async function addDistractors(store: Store, count: number, words: string[], settings: Settings, model: ModelId) {
  const topics = ["garden hose", "paint roller", "travel mug", "phone case", "hiking sock", "label printer", "bread knife", "door mat"];
  const perSession = 100;
  for (let start = 0; start < count; start += perSession) {
    const size = Math.min(perSession, count - start);
    const id = SessionId.parse(`${DISTRACTOR_PREFIX}${start}`);
    const messages: Message[] = Array.from({ length: size }, (_, i) => ({ id: EntryId.parse(`d${i}`), parent: i ? EntryId.parse(`d${i - 1}`) : null,
      role: "assistant" as const, text: `Note ${start + i}`, timestamp: Date.UTC(2025, 0, 1) + (start + i) * 60_000 }));
    const facts: Fact[] = messages.map((m, i) => {
      const n = start + i;
      const word = words.length ? `${words[n % words.length]} ` : "";
      return { kind: "finding", status: "proposed", subject: `${topics[n % topics.length]} note ${n}`,
        content: `A ${word}${topics[n % topics.length]} measured ${n % 97} units.`, sources: [m.id] };
    });
    store.save({ id, project: "/benchmark/distractors", title: `Distractors ${start}`, created: messages[0].timestamp,
      modified: messages.at(-1)!.timestamp, file: "benchmark", messages }, await Promise.all(messages.map(m => preserve(m, settings))),
      { summary: "Distractors", tags: [], facts, models: [model] });
  }
}

/** A case's labels as fact numbers and `ENTRY@SESSION-ID` messages in one archive. */
interface Labels {
  relevant: Set<number>;
  direct: Set<number>;
  negatives: Set<number>;
  sources: string[];
  filters: Omit<FactFilters, "limit">;
}

const messageKey = (entry: string, session: string) => `${entry}@${session}`;

/**
 * Resolves every case against the archive and checks that the labels can be met: each relevant fact
 * is current and inside the case's filters, each source message backs a relevant fact, and no fact is
 * labeled twice under different references. Collects every problem instead of stopping at the first.
 */
function resolveCases(bench: BenchmarkFile, store: Store) {
  const problems: string[] = [];
  const labels = new Map<string, Labels>();
  for (const c of bench.cases) {
    const problem = (message: string) => problems.push(`${c.id}: ${message}`);
    let filters: Omit<FactFilters, "limit"> = { project: c.project, kinds: c.kinds, statuses: c.statuses };
    try {
      const range: DateRange = dateRange(c.since === undefined ? undefined : parseDay(c.since, "start"),
        c.until === undefined ? undefined : parseDay(c.until, "end"));
      filters = { ...filters, ...range };
    } catch (error) { problem(errorMessage(error)); }
    // Different references (short ID, SESSION/SLUG) can name the same fact; labels compare fact numbers.
    const backed = new Set<string>();
    const facts = (refs: string[], role: "relevant" | "direct" | "negative") => {
      const ids = new Set<number>();
      for (const ref of refs) {
        try {
          const fact = store.fact(ref);
          const id = fact.id.value;
          if (ids.has(id)) problem(`fact ${ref} is listed twice as ${role}`);
          ids.add(id);
          if (role !== "relevant") continue;
          for (const entry of fact.sources) backed.add(messageKey(entry, fact.session));
          if (fact.retired !== null) problem(`relevant fact ${ref} is retired, so it can never be found`);
          else if (!store.facts([], { ...filters, session: fact.session, limit: Math.max(store.countFacts({ ...filters, session: fact.session }), 1) })
            .some(f => f.id.value === id)) problem(`relevant fact ${ref} is outside the case's filters, so it can never be found`);
        } catch (error) { problem(`fact ${ref}: ${errorMessage(error)}`); }
      }
      return ids;
    };
    const relevant = facts(c.relevant, "relevant");
    const direct = facts(c.direct, "direct");
    const negatives = facts(c.negatives, "negative");
    for (const id of direct) {
      if (!relevant.has(id)) problem(`direct fact ${id.toString(36)} is not listed as relevant`);
      if (negatives.has(id)) problem(`fact ${id.toString(36)} is labeled both direct and negative`);
    }
    const sources: string[] = [];
    for (const ref of c.sources) {
      const at = ref.lastIndexOf("@");
      try {
        if (at < 1) throw new Error("use ENTRY@SESSION");
        const session = store.resolve(ref.slice(at + 1));
        const entry = EntryId.parse(ref.slice(0, at));
        store.message(session, entry);
        const key = messageKey(entry, session);
        if (sources.includes(key)) problem(`message ${ref} is listed twice`);
        else if (!backed.has(key)) problem(`message ${ref} is not a source of any relevant fact, so its evidence can never be found`);
        sources.push(key);
      } catch (error) { problem(`message ${ref}: ${errorMessage(error)}`); }
    }
    labels.set(c.id, { relevant, direct, negatives, sources, filters });
  }
  return { problems, labels };
}

/** Resolves every reference in the cases. Returns problems instead of stopping at the first one. */
export function checkReferences(bench: BenchmarkFile, store: Store) {
  return resolveCases(bench, store).problems;
}

/** `uncached`: no cache was used. `cold`: on an empty cache. `warm`: the same case again on the cache the cold pass filled. */
export type Pass = "uncached" | "cold" | "warm";

/**
 * Spending on model requests. `reportedUsd` is what providers billed (0 for free models, null when
 * none reported); it leaves out `unreportedRequests`, whose cost is unknown. `estimatedUsd` is the
 * pre-run worst-case estimate for the uncached work from catalog prices; null when no price is known.
 */
export interface Cost {
  reportedUsd: number | null;
  estimatedUsd: number | null;
  unreportedRequests: number;
}

export interface CaseReport {
  id: string;
  scale: string | null;
  pass: Pass;
  /** The engine that ran; for auto, the one it chose. Null when the case failed before reporting it. */
  engine: Exclude<Engine, "auto"> | null;
  /** The case asked for whole-scope evaluation. Null when the case failed before reporting it. */
  deep: boolean | null;
  answerable: boolean;
  /**
   * Quality scores; all null when `error` is set, so a failed evaluation never scores.
   * recall and precision count the first K results (the report's `k`).
   */
  recallAtK: number | null;
  precisionAtK: number | null;
  reciprocalRank: number | null;
  /** Recall within the first 50 results, the depth a downstream evaluation might see. */
  recallAt50: number | null;
  /** Every labeled source message backs a relevant fact in the first K results. */
  evidence: boolean | null;
  /**
   * Negatives taken as the answer. Model engines: negatives classed direct. Direct engine: negatives in
   * the first K results ranked above every direct answer.
   */
  falsePositives: number | null;
  /** Model engines only: nothing was classed direct for an unanswerable case. */
  unanswerableCorrect: boolean | null;
  /** Any engine, unanswerable cases without deep evaluation: retrieval returned no candidate at all. */
  unanswerableEmpty: boolean | null;
  /** Model engines only: share of facts classed direct that are labeled direct. */
  directPrecision: number | null;
  /** Model engines only: share of labeled direct facts that were classed direct. */
  directRecall: number | null;
  /** False when candidates were cut by the local rank limit or failed; see `skipped` and `failed`. */
  complete: boolean;
  candidates: number;
  /** Candidates left out by the local rank limit (search.judgeLimit), not by a model. */
  skipped: number;
  /** Candidates whose evaluation failed or stopped at the cost limit. Any makes this case an error. */
  failed: number;
  latencyMs: number;
  /** The retrieval that ranked the candidates. Null when the case failed before reporting it, never a guess. */
  retrieval: Used | null;
  /**
   * Why candidates were ranked by keywords although semantic or hybrid retrieval was requested, for
   * example because deep evaluation sends every fact to the model; null otherwise.
   */
  retrievalReason: string | null;
  /** Models that answered, cache hits included. */
  models: string[];
  /** Time to embed the question, null when its vector came from the cache or nothing was embedded. */
  queryEmbedMs: number | null;
  /** Time to score the semantic index, null without semantic retrieval. */
  semanticMs: number | null;
  queryCacheHit: boolean;
  requests: number;
  tokens: { input: number; output: number };
  cost: Cost;
  cacheHits: number;
  /** Set when the case could not run or any evaluation failed. A run with an error should exit nonzero. */
  error?: string;
}

export interface BenchmarkSummary {
  pass: Pass;
  scale: string | null;
  cases: number;
  /** Cases with an error, failed evaluations included. Their scores are left out of every mean. */
  errors: number;
  /** Cases without an error that the local rank limit cut short. They are scored as the user would see them. */
  truncated: number;
  skippedCandidates: number;
  failedCandidates: number;
  recallAtK: number | null;
  recallAt50: number | null;
  precisionAtK: number | null;
  mrr: number | null;
  evidence: number | null;
  falsePositives: number;
  /** Share of scored unanswerable cases with nothing classed direct, over `unanswerableCases`. */
  unanswerableCorrect: number | null;
  unanswerableCases: number;
  /** Share of unanswerable cases where retrieval returned no candidate, over `unanswerableEmptyCases`. */
  unanswerableEmpty: number | null;
  unanswerableEmptyCases: number;
  /** How the cases actually ran, failed evaluations included. */
  modes: Modes;
  /** Models that answered in any case, in the order they first answered. */
  models: string[];
  directPrecision: number | null;
  directRecall: number | null;
  /** Mean over cases without an error. */
  latencyMs: number | null;
  /** Means over cases that embedded their question or scored the semantic index. */
  queryEmbedMs: number | null;
  semanticMs: number | null;
  queryCacheHits: number;
  /** Requests, tokens and costs include cases that failed: their spending was real. */
  requests: number;
  tokens: { input: number; output: number };
  cost: {
    reportedUsd: number;
    /** Requests whose cost is unknown: an unpriced model, or a priced one that reported no usage. */
    unreportedRequests: number;
    /** Worst-case estimates for the cases with unreported requests, which bound what `reportedUsd` leaves out. */
    estimatedUsd: number;
    /** Cases with unreported requests and no estimate: their spending is unknown. */
    unknownCases: number;
  };
  cacheHits: number;
}

/** Case counts by how each actually ran. */
export interface Modes {
  /** By the retrieval that ranked the candidates. */
  retrieval: Record<Used, number>;
  /** By the engine that ran. */
  engines: Record<Exclude<Engine, "auto">, number>;
  /** Cases that evaluated their whole scope because they asked for deep evaluation. */
  deep: number;
  /** Cases that ranked by keywords although semantic or hybrid retrieval was requested; see each case's retrievalReason. */
  semanticSkipped: number;
  /** Cases that failed before reporting how they ran; they are in none of the counts above. */
  unknown: number;
}

export interface SemanticReport {
  /** Hash of the full embedding profile: model, revision, weights, runtime and preprocessing. */
  profile: string;
  model: Profile["model"];
  revision: string;
  weights: Profile["weights"];
  dimensions: number;
  precision: Precision;
  modelLoadMs: number;
  /** One in-memory index per scale. */
  indexes: { scale: string | null; documents: number; rows: number; bytes: number; embedded: number; buildMs: number }[];
}

/** The search settings a run used, after the file's changes; context settings do not apply. */
export type BenchmarkSearch = Omit<Settings["search"], "context">;

export interface BenchmarkReport {
  name: string;
  /** The requested engine; each case and summary reports the one that ran. */
  engine: Engine;
  /** The requested retrieval, keyword when automatic retrieval had no model; cases report what ran. */
  retrieval: Retrieval;
  /** Every setting that shapes the results, for reproducing the run. */
  search: BenchmarkSearch;
  /** Why semantic retrieval did not run when it was asked for automatically. */
  retrievalNote?: string;
  semantic: SemanticReport | null;
  /** Results counted for recall and precision. */
  k: number;
  /** True when every case ran without an error and without truncation. */
  complete: boolean;
  cases: CaseReport[];
  summary: BenchmarkSummary[];
}

const mean = (values: number[]) => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

const unscored = {
  recallAtK: null, recallAt50: null, precisionAtK: null, reciprocalRank: null, evidence: null, falsePositives: null,
  unanswerableCorrect: null, unanswerableEmpty: null, directPrecision: null, directRecall: null,
} as const;

function score(c: Case, labels: Labels, result: AskResult, k: number) {
  const id = (r: AskResult["results"][number]) => r.fact.id.value;
  const shown = result.results.slice(0, k);
  const hits = shown.filter(r => labels.relevant.has(id(r)));
  const firstRelevant = result.results.findIndex(r => labels.relevant.has(id(r)));
  const firstAnswer = result.results.findIndex(r => labels.direct.has(id(r)));
  const model = result.engine !== "direct";
  const classedDirect = model ? result.results.filter(r => r.class === "direct") : [];
  const directHits = classedDirect.filter(r => labels.direct.has(id(r))).length;
  const covered = new Set(hits.flatMap(r => r.fact.sources.map(entry => messageKey(entry, r.fact.session))));
  return {
    recallAtK: labels.relevant.size ? hits.length / labels.relevant.size : null,
    recallAt50: labels.relevant.size ? result.results.slice(0, 50).filter(r => labels.relevant.has(id(r))).length / labels.relevant.size : null,
    precisionAtK: shown.length && labels.relevant.size ? hits.length / shown.length : null,
    reciprocalRank: c.answerable ? firstRelevant < 0 ? 0 : 1 / (firstRelevant + 1) : null,
    evidence: labels.sources.length ? labels.sources.every(ref => covered.has(ref)) : null,
    falsePositives: model ? classedDirect.filter(r => labels.negatives.has(id(r))).length
      : shown.filter((r, rank) => labels.negatives.has(id(r)) && (firstAnswer < 0 || rank < firstAnswer)).length,
    // Only a classifying engine can say that nothing answers.
    unanswerableCorrect: model && !c.answerable ? classedDirect.length === 0 : null,
    // Retrieval says it by returning nothing; deep evaluation returns the whole scope, so it cannot.
    unanswerableEmpty: !c.answerable && !result.deep ? result.candidates === 0 : null,
    directPrecision: model && classedDirect.length ? directHits / classedDirect.length : null,
    directRecall: model && labels.direct.size ? directHits / labels.direct.size : null,
  };
}

/** The user's settings with the benchmark's ranking thresholds; spending, concurrency and evaluation limits only go down. */
function runSettings(user: Settings, bench: BenchmarkFile, engine: Engine): Settings {
  const { maxCostUsd, maxUnpricedCandidates, judge, deep, semantic, hybrid, autoDeepLimit: _, ...ranking } = bench.search;
  const { evaluationLimit, ...semanticRanking } = semantic ?? {};
  const own = user.search;
  try {
    return Settings.parse({ ...user, search: { ...own, ...ranking, engine,
      // Every engine measures its retrieval: evaluating the whole scope would hide what retrieval missed
      // and skip semantic retrieval altogether. A case that wants it sets deep = true.
      autoDeepLimit: 0,
      maxCostUsd: Math.min(own.maxCostUsd, maxCostUsd ?? Infinity),
      maxUnpricedCandidates: Math.min(own.maxUnpricedCandidates, maxUnpricedCandidates ?? Infinity),
      judge: { ...own.judge, concurrency: Math.min(own.judge.concurrency, judge?.concurrency ?? Infinity) },
      deep: { ...own.deep, ...deep },
      semantic: { ...own.semantic, ...semanticRanking, evaluationLimit: Math.min(own.semantic.evaluationLimit, evaluationLimit ?? Infinity) },
      hybrid: { ...own.hybrid, ...hybrid } } });
  } catch (error) {
    throw new Error(`The benchmark's [search] settings do not fit your configuration:\n${errorMessage(error)}`);
  }
}

export interface RunOptions {
  /** The engine the command asked for. A file's model engine runs only when this names it. */
  engine?: Engine;
  /** Run cold and then warm on private in-memory caches, if search.cache.enabled allows. */
  cache: boolean;
  /** The user's settings: models, limits, concurrency and caching. Defaults to the built-in defaults. */
  settings?: Settings;
  deps: Omit<AskDeps, "cache" | "runBudget" | "semantic">;
  progress?: (line: string) => void;
  /** Overrides the file's retrieval. */
  retrieval?: Retrieval;
  /** Stored vector precision for the in-memory index; defaults to embedding.index.precision. */
  precision?: Precision;
  /** Starts the local embedder; injected for tests. */
  openEmbedder?: () => Promise<Embedder>;
}

/**
 * Runs every case at every scale. All cases, scales and passes share one spending budget built from
 * the user's limits. With the cache on, a model engine runs each case cold on an empty in-memory
 * cache and then warm on the same cache; the direct engine runs once, uncached.
 */
export async function runBenchmark(bench: BenchmarkFile, file: string, options: RunOptions): Promise<BenchmarkReport> {
  if (!options.engine && bench.engine !== "direct") {
    throw new Error(`The benchmark sets engine = "${bench.engine}", which can send its facts to paid models. `
      + `Run it with --engine ${bench.engine} to allow that, or --engine direct to rank locally.`);
  }
  const engine = options.engine ?? "direct";
  const settings = runSettings(options.settings ?? Settings.parse({}), bench, engine);
  let retrieval = options.retrieval ?? bench.retrieval;
  let retrievalNote: string | undefined;
  // Benchmarks embed their own archive in memory, so they need the model but not an enabled index.
  const embedSettings = { ...settings, embedding: { ...settings.embedding, enabled: true } };
  const precision = options.precision ?? settings.embedding.index.precision;
  let embedder: Embedder | undefined;
  let semantic: SemanticReport | null = null;
  if (retrieval !== "keyword") {
    try {
      embedder = await (options.openEmbedder ?? (() => openEmbedder(embedSettings)))();
      const { model, revision, weights, dimensions } = embedder.profile;
      semantic = { profile: embedder.profileHash, model, revision, weights, dimensions, precision, modelLoadMs: Math.round(embedder.loadMs), indexes: [] };
    } catch (error) {
      if (retrieval !== "auto" || !(error instanceof EmbeddingUnavailable)) throw error;
      retrievalNote = error.message;
      retrieval = "keyword";
    }
  }
  const vectors = new Map<string, Float32Array>();
  const cached = options.cache && settings.search.cache.enabled && (engine !== "direct" || !!embedder);
  const passes: readonly Pass[] = cached ? ["cold", "warm"] : ["uncached"];
  const runBudget = new RunBudget(settings.search);
  const scales = bench.scales.length ? bench.scales : [undefined];
  const cases: CaseReport[] = [];
  try {
    for (const scale of scales) {
      const archive = await BenchmarkArchive.open(bench, file, scale);
      let reader: SemanticReader | undefined;
      try {
        const { problems, labels } = resolveCases(bench, archive.store);
        if (problems.length) throw new Error(`Unresolved references:\n${problems.join("\n")}`);
        if (embedder) {
          options.progress?.(`${scale ? `[${scale.name}] ` : ""}embedding the archive`);
          const started = performance.now();
          const before = vectors.size;
          reader = await memoryReader(archive.store, embedSettings, embedder, precision, vectors);
          semantic!.indexes.push({ scale: scale?.name ?? null, documents: reader.file.docs.factKeys.length, rows: reader.file.header.rows,
            bytes: reader.file.header.sections.vectors[1] + reader.file.header.sections.norms[1], embedded: vectors.size - before,
            buildMs: Math.round(performance.now() - started) });
        }
        for (const c of bench.cases) {
          const label = labels.get(c.id)!;
          const cache = cached && engine !== "direct" ? new SearchCache(":memory:") : undefined;
          // Each case starts with an empty query cache, so its cold pass really embeds the question.
          const queries = new Map<string, Float32Array>();
          const caseReader = reader && { ...reader, cachedQuery: (key: string) => queries.get(key), cacheQuery: (key: string, v: Float32Array) => { queries.set(key, v); } };
          try {
            for (const pass of passes) {
              options.progress?.(`${scale ? `[${scale.name}] ` : ""}${c.id} (${pass})`);
              cases.push(await runCase(archive.store, c, label, { scale: scale?.name ?? null, pass, engine, retrieval, settings: embedSettings, k: bench.limit },
                { ...options.deps, cache, runBudget, semantic: { cache: pass !== "uncached", reader: caseReader, embedder } }));
            }
          } finally {
            cache?.close();
          }
        }
      } finally {
        reader?.close();
        archive.close();
      }
    }
  } finally {
    await embedder?.close();
  }
  const summary = [...Map.groupBy(cases, c => `${c.scale}\0${c.pass}`).values()].map(summarize);
  const { context: _, ...search } = settings.search;
  return { name: bench.name, engine, retrieval, search: { ...search, retrieval, cache: { ...search.cache, enabled: cached } }, retrievalNote, semantic,
    k: bench.limit, complete: cases.every(c => !c.error && c.complete), cases, summary };
}

async function runCase(store: Store, c: Case, labels: Labels,
  run: { scale: string | null; pass: Pass; engine: Engine; retrieval: Retrieval; settings: Settings; k: number }, deps: AskDeps): Promise<CaseReport> {
  const base = { id: c.id, scale: run.scale, pass: run.pass, answerable: c.answerable };
  let result: AskResult;
  try {
    result = await ask(store, {
      question: c.question, keywords: c.keywords, engine: run.engine, retrieval: run.retrieval, deep: c.deep, context: false,
      // Every result, so classes are measured beyond the first K; fusion keeps the head a search showing K results has.
      limit: Number.MAX_SAFE_INTEGER, fusionHead: run.k, filters: labels.filters,
    }, run.settings, deps);
  } catch (error) {
    // How the case would have run is unknown, so its modes are null rather than a guess.
    return { ...base, engine: null, deep: null, ...unscored, complete: false, candidates: 0, skipped: 0, failed: 0,
      latencyMs: 0, retrieval: null, retrievalReason: null, models: [], queryEmbedMs: null, semanticMs: null, queryCacheHit: false, requests: 0,
      tokens: { input: 0, output: 0 }, cost: { reportedUsd: null, estimatedUsd: null, unreportedRequests: 0 }, cacheHits: 0,
      error: errorMessage(error).split("\n")[0] };
  }
  const e = result.explain;
  const attempted = result.evaluated + result.failed;
  const fellBack = e.retrieval.requested !== "keyword" && e.retrieval.used === "keyword";
  return {
    ...base, engine: result.engine, deep: result.deep, ...(result.failed ? unscored : score(c, labels, result, run.k)), complete: result.complete,
    candidates: result.candidates, skipped: result.skipped, failed: result.failed, latencyMs: e.elapsedMs, retrieval: e.retrieval.used,
    retrievalReason: fellBack ? e.retrieval.reason ?? null : null, models: e.models,
    queryEmbedMs: e.retrieval.queryEmbedMs, semanticMs: e.retrieval.scoreMs, queryCacheHit: e.retrieval.queryCache === "hit", requests: e.requests,
    tokens: e.tokens, cost: result.engine === "direct" ? { reportedUsd: 0, estimatedUsd: 0, unreportedRequests: 0 }
      : { reportedUsd: e.costUsd.reported, estimatedUsd: e.costUsd.estimated, unreportedRequests: e.costUsd.unreportedRequests },
    cacheHits: e.cacheHits,
    ...(result.failed ? { error: `${result.failed} of ${attempted} candidate evaluations failed or stopped at the cost limit` } : {}),
  };
}

function summarize(group: CaseReport[]): BenchmarkSummary {
  const ok = group.filter(c => !c.error);
  const values = <K extends keyof CaseReport>(key: K) => ok.flatMap(c => c[key] === null ? [] : [c[key] as NonNullable<CaseReport[K]>]);
  const flags = (key: "evidence" | "unanswerableCorrect" | "unanswerableEmpty") => values(key).map(v => v ? 1 : 0);
  const unreported = group.filter(c => c.cost.unreportedRequests > 0);
  const modes: Modes = { retrieval: { keyword: 0, semantic: 0, hybrid: 0 }, engines: { direct: 0, smol: 0, judge: 0 }, deep: 0, semanticSkipped: 0, unknown: 0 };
  for (const c of group) {
    if (c.retrieval === null || c.engine === null) { modes.unknown++; continue; }
    modes.retrieval[c.retrieval]++;
    modes.engines[c.engine]++;
    if (c.deep) modes.deep++;
    if (c.retrievalReason !== null) modes.semanticSkipped++;
  }
  return {
    pass: group[0].pass, scale: group[0].scale, cases: group.length, errors: group.length - ok.length,
    truncated: ok.filter(c => !c.complete).length,
    skippedCandidates: sum(group.map(c => c.skipped)), failedCandidates: sum(group.map(c => c.failed)),
    recallAtK: mean(values("recallAtK")), recallAt50: mean(values("recallAt50")), precisionAtK: mean(values("precisionAtK")), mrr: mean(values("reciprocalRank")),
    evidence: mean(flags("evidence")), falsePositives: sum(values("falsePositives")),
    unanswerableCorrect: mean(flags("unanswerableCorrect")), unanswerableCases: values("unanswerableCorrect").length,
    unanswerableEmpty: mean(flags("unanswerableEmpty")), unanswerableEmptyCases: values("unanswerableEmpty").length,
    modes, models: [...new Set(group.flatMap(c => c.models))],
    directPrecision: mean(values("directPrecision")), directRecall: mean(values("directRecall")),
    latencyMs: mean(ok.map(c => c.latencyMs)),
    queryEmbedMs: mean(values("queryEmbedMs")),
    semanticMs: mean(values("semanticMs")),
    queryCacheHits: group.filter(c => c.queryCacheHit).length,
    requests: sum(group.map(c => c.requests)),
    tokens: { input: sum(group.map(c => c.tokens.input)), output: sum(group.map(c => c.tokens.output)) },
    cost: {
      reportedUsd: sum(group.flatMap(c => c.cost.reportedUsd ?? [])),
      unreportedRequests: sum(group.map(c => c.cost.unreportedRequests)),
      estimatedUsd: sum(unreported.flatMap(c => c.cost.estimatedUsd ?? [])),
      unknownCases: unreported.filter(c => c.cost.estimatedUsd === null).length,
    },
    cacheHits: sum(group.map(c => c.cacheHits)),
  };
}
