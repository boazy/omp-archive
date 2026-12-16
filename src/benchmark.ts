import { Database } from "bun:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { z } from "zod";
import { ask, type AskDeps, type AskResult } from "./ask";
import { SearchCache } from "./cache";
import { type Engine, engines, Settings } from "./config";
import { dateRange, parseDay } from "./dates";
import { EntryId, ModelId, SessionId, type Message } from "./domain";
import { errorMessage } from "./errors";
import { factKinds, factStatuses, type Fact, relationTypes } from "./extract";
import { FactSlug, SessionSlug } from "./ids";
import { preserve } from "./preserve";
import { Store } from "./store";

/**
 * Benchmarks are explicit TOML files. A file either embeds a synthetic archive (`[[sessions]]`) or
 * names an existing archive (`archive = "…"`), which is read through a disposable copy and never
 * changed. Reports name cases by ID only, so a private question never appears in the output.
 */

const Ref = z.string().min(1);
const Time = z.string().refine(text => Number.isFinite(Date.parse(text)), "Use an ISO date and time, such as 2026-03-01T10:00");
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
  /** The relevant facts that answer directly. */
  direct: z.array(Ref).default([]),
  /** Facts that must not be taken as the answer: alternatives, rejected or superseded options, distractors. */
  negatives: z.array(Ref).default([]),
  /** Messages the answer rests on, as ENTRY@SESSION. */
  sources: z.array(Ref).default([]),
  answerable: z.boolean().default(true),
  tags: z.array(z.string()).default([]),
}).refine(c => c.answerable ? c.relevant.length > 0 : c.relevant.length === 0 && c.direct.length === 0, {
  error: "An answerable case lists relevant facts; an unanswerable case lists none",
}).refine(c => c.direct.every(ref => c.relevant.includes(ref)), { error: "Every direct fact must also be relevant" });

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
});

const Scale = z.strictObject({
  name: z.string().min(1),
  /** Extra synthetic facts that share these words with the questions, to move candidate counts around the engine limits. */
  distractors: z.int().min(0).max(100_000),
  words: z.array(z.string().min(1)).default([]),
});

export const BenchmarkFile = z.strictObject({
  name: z.string().min(1),
  description: z.string().optional(),
  archive: z.string().min(1).optional(),
  engine: z.enum(engines).default("direct"),
  limit: z.int().min(1).max(100).default(10),
  /** Settings for this run only, in the same form as config.toml's [search] section. */
  search: z.record(z.string(), z.unknown()).default({}),
  sessions: z.array(Session).default([]),
  scales: z.array(Scale).default([]),
  cases: z.array(Case).min(1),
}).refine(b => !!b.archive !== (b.sessions.length > 0), { error: "Set either archive or [[sessions]], not both" })
  .refine(b => !b.archive || !b.scales.length, { error: "Scales add synthetic facts and apply only to embedded sessions" });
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

/** A private, disposable archive for one run: embedded sessions in memory, or a copy of a named archive. */
export class BenchmarkArchive {
  private constructor(readonly store: Store, private readonly cleanup: string | undefined) {}

  static async open(bench: BenchmarkFile, file: string, distractors?: z.infer<typeof Scale>): Promise<BenchmarkArchive> {
    if (bench.archive) {
      const dir = mkdtempSync(join(tmpdir(), "ompa-bench-"));
      const copy = join(dir, "archive.sqlite");
      try {
        const source = new Database(expand(bench.archive, dirname(file)), { readonly: true });
        try { source.run("VACUUM INTO ?", [copy]); } finally { source.close(); }
        return new BenchmarkArchive(new Store(copy), dir);
      } catch (error) {
        rmSync(dir, { recursive: true, force: true });
        throw new Error(`Cannot copy the archive ${bench.archive}: ${errorMessage(error)}`);
      }
    }
    const store = new Store(":memory:");
    const settings = Settings.parse({});
    const model = ModelId.parse("benchmark/fixture");
    for (const s of bench.sessions) {
      const messages: Message[] = s.messages.map(m => ({ id: EntryId.parse(m.id), parent: m.parent ? EntryId.parse(m.parent) : null,
        role: m.role, text: m.text, timestamp: Date.parse(m.at) }));
      const facts: Fact[] = s.facts.map(f => ({ kind: f.kind, status: f.status, subject: f.subject, content: f.content, reason: f.reason ?? null,
        slug: f.slug, sources: f.sources.map(id => EntryId.parse(id)) }));
      const index = new Map(s.facts.map((f, i) => [f.slug as string, i]));
      const relations = s.relations.map(r => {
        const from = index.get(r.from);
        const to = index.get(r.to);
        if (from === undefined || to === undefined) throw new Error(`Session ${s.id} relates an unknown fact slug`);
        return { from, type: r.type, to };
      });
      const times = messages.map(m => m.timestamp);
      store.save({ id: SessionId.parse(s.id), project: s.project, title: s.title, created: Math.min(...times), modified: Math.max(...times),
        file: "benchmark", messages }, await Promise.all(messages.map(m => preserve(m, settings))),
        { summary: s.title, tags: [], facts, relations, slugs: [s.slug], models: [model] });
      if (store.show(SessionId.parse(s.id), true).slug !== s.slug) throw new Error(`Session slug ${s.slug} is used twice`);
    }
    if (distractors?.distractors) await addDistractors(store, distractors.distractors, distractors.words, settings, model);
    return new BenchmarkArchive(store, undefined);
  }

  close() {
    this.store.close();
    if (this.cleanup) rmSync(this.cleanup, { recursive: true, force: true });
  }
}

/** Synthetic facts in their own sessions, mentioning the scale's words with unrelated content. */
async function addDistractors(store: Store, count: number, words: string[], settings: Settings, model: ModelId) {
  const topics = ["garden hose", "paint roller", "travel mug", "phone case", "hiking sock", "label printer", "bread knife", "door mat"];
  const perSession = 100;
  for (let start = 0; start < count; start += perSession) {
    const size = Math.min(perSession, count - start);
    const id = SessionId.parse(`distractor-${start}`);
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

/** Resolves every reference in the cases. Returns problems instead of stopping at the first one. */
export function checkReferences(bench: BenchmarkFile, store: Store) {
  const problems: string[] = [];
  for (const c of bench.cases) {
    for (const ref of [...c.relevant, ...c.negatives]) {
      try { store.fact(ref); } catch (error) { problems.push(`${c.id}: fact ${ref}: ${errorMessage(error)}`); }
    }
    for (const ref of c.sources) {
      const at = ref.lastIndexOf("@");
      try {
        if (at < 1) throw new Error("use ENTRY@SESSION");
        store.message(store.resolve(ref.slice(at + 1)), EntryId.parse(ref.slice(0, at)));
      } catch (error) { problems.push(`${c.id}: message ${ref}: ${errorMessage(error)}`); }
    }
    for (const day of [c.since, c.until]) {
      if (day !== undefined) try { parseDay(day, "start"); } catch (error) { problems.push(`${c.id}: ${errorMessage(error)}`); }
    }
  }
  return problems;
}

export interface CaseReport {
  id: string;
  scale: string | null;
  pass: "cold" | "warm";
  engine: AskResult["engine"];
  answerable: boolean;
  recallAt10: number | null;
  precisionAt10: number | null;
  reciprocalRank: number;
  evidence: boolean | null;
  falsePositives: number;
  unanswerableCorrect: boolean | null;
  complete: boolean;
  candidates: number;
  latencyMs: number;
  tokens: { input: number; output: number };
  costUsd: number | null;
  cacheHits: number;
  error?: string;
}

export interface BenchmarkReport {
  name: string;
  engine: Engine;
  cases: CaseReport[];
  summary: { pass: "cold" | "warm"; scale: string | null; cases: number; errors: number; recallAt10: number | null; precisionAt10: number | null;
    mrr: number; evidence: number | null; falsePositives: number; unanswerableCorrect: number | null; latencyMs: number;
    tokens: { input: number; output: number }; costUsd: number | null; cacheHits: number }[];
}

const mean = (values: number[]) => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;

function score(c: z.infer<typeof Case>, store: Store, result: AskResult, top: number) {
  const id = (ref: string) => store.fact(ref).id.value;
  const relevant = new Set(c.relevant.map(id));
  const negatives = new Set(c.negatives.map(id));
  const shown = result.results.slice(0, top);
  const hits = shown.filter(r => relevant.has(r.fact.id.value));
  const firstRelevant = result.results.findIndex(r => relevant.has(r.fact.id.value));
  const modelEngine = result.engine !== "direct";
  const falsePositives = shown.filter((r, rank) => negatives.has(r.fact.id.value)
    && (modelEngine ? r.class === "direct" : firstRelevant < 0 || rank < firstRelevant)).length;
  const covered = new Set(hits.flatMap(r => r.fact.sources.map(entry => `${entry}@${r.fact.session}`)));
  const expected = c.sources.map(ref => {
    const at = ref.lastIndexOf("@");
    return `${ref.slice(0, at)}@${store.resolve(ref.slice(at + 1))}`;
  });
  return {
    recallAt10: relevant.size ? hits.length / relevant.size : null,
    precisionAt10: shown.length && relevant.size ? hits.length / shown.length : null,
    reciprocalRank: firstRelevant < 0 ? 0 : 1 / (firstRelevant + 1),
    evidence: expected.length ? expected.every(ref => covered.has(ref)) : null,
    falsePositives,
    // Only a classifying engine can say that nothing answers; local ranking always returns something.
    unanswerableCorrect: c.answerable || !modelEngine ? null : !shown.some(r => r.class === "direct"),
  };
}

export interface RunOptions {
  engine?: Engine;
  cache: boolean;
  deps: Omit<AskDeps, "cache">;
  progress?: (line: string) => void;
}

/**
 * Runs every case at every scale. With the cache on, each case runs cold on an empty temporary cache
 * and then warm. The cache lives in a temporary directory, so real XDG paths are never used.
 */
export async function runBenchmark(bench: BenchmarkFile, file: string, options: RunOptions): Promise<BenchmarkReport> {
  const engine = options.engine ?? bench.engine;
  const settings = Settings.parse({ search: { ...bench.search, engine } });
  const scales = bench.scales.length ? bench.scales : [undefined];
  const cases: CaseReport[] = [];
  for (const scale of scales) {
    const archive = await BenchmarkArchive.open(bench, file, scale);
    const dir = mkdtempSync(join(tmpdir(), "ompa-bench-cache-"));
    try {
      const problems = checkReferences(bench, archive.store);
      if (problems.length) throw new Error(`Unresolved references:\n${problems.join("\n")}`);
      for (const c of bench.cases) {
        const passes = options.cache && engine !== "direct" ? ["cold", "warm"] as const : ["cold"] as const;
        const cache = options.cache ? new SearchCache(join(dir, `${c.id}.sqlite`)) : undefined;
        try {
          for (const pass of passes) {
            options.progress?.(`${scale ? `[${scale.name}] ` : ""}${c.id} (${pass})`);
            const base = { id: c.id, scale: scale?.name ?? null, pass, answerable: c.answerable };
            try {
              const result = await ask(archive.store, {
                question: c.question, keywords: c.keywords, engine, deep: c.deep, context: false, limit: 100,
                filters: { project: c.project, kinds: c.kinds, statuses: c.statuses,
                  ...dateRange(c.since === undefined ? undefined : parseDay(c.since, "start"), c.until === undefined ? undefined : parseDay(c.until, "end")) },
              }, settings, { ...options.deps, cache });
              const e = result.explain;
              cases.push({ ...base, engine: result.engine, ...score(c, archive.store, result, bench.limit), complete: result.complete,
                candidates: result.candidates, latencyMs: e.elapsedMs, tokens: e.tokens,
                costUsd: result.engine === "direct" ? 0 : e.costUsd.reported ?? e.costUsd.estimated,
                cacheHits: e.cacheHits });
            } catch (error) {
              cases.push({ ...base, engine: engine === "auto" ? "direct" : engine, recallAt10: null, precisionAt10: null, reciprocalRank: 0,
                evidence: null, falsePositives: 0, unanswerableCorrect: null, complete: false, candidates: 0, latencyMs: 0,
                tokens: { input: 0, output: 0 }, costUsd: null, cacheHits: 0, error: errorMessage(error).split("\n")[0] });
            }
          }
        } finally {
          cache?.close();
        }
      }
    } finally {
      archive.close();
      rmSync(dir, { recursive: true, force: true });
    }
  }
  const groups = Map.groupBy(cases, c => `${c.scale}\0${c.pass}`);
  const summary = [...groups.values()].map(group => {
    const ok = group.filter(c => !c.error);
    const costs = ok.map(c => c.costUsd);
    return {
      pass: group[0].pass, scale: group[0].scale, cases: group.length, errors: group.length - ok.length,
      recallAt10: mean(ok.flatMap(c => c.recallAt10 ?? [])), precisionAt10: mean(ok.flatMap(c => c.precisionAt10 ?? [])),
      mrr: mean(ok.filter(c => c.answerable).map(c => c.reciprocalRank)) ?? 0,
      evidence: mean(ok.flatMap(c => c.evidence === null ? [] : [c.evidence ? 1 : 0])),
      falsePositives: ok.reduce((sum, c) => sum + c.falsePositives, 0),
      unanswerableCorrect: mean(ok.flatMap(c => c.unanswerableCorrect === null ? [] : [c.unanswerableCorrect ? 1 : 0])),
      latencyMs: mean(ok.map(c => c.latencyMs)) ?? 0,
      tokens: { input: ok.reduce((s, c) => s + c.tokens.input, 0), output: ok.reduce((s, c) => s + c.tokens.output, 0) },
      costUsd: costs.some(c => c === null) ? null : costs.reduce<number>((s, c) => s + (c ?? 0), 0),
      cacheHits: ok.reduce((s, c) => s + c.cacheHits, 0),
    };
  });
  return { name: bench.name, engine, cases, summary };
}
