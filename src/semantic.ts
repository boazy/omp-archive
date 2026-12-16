import { createHash } from "node:crypto";
import type { Precision, Retrieval, Settings } from "./config";
import { EmbeddingUnavailable, type Embedder, openEmbedder, unavailableReason } from "./embed-client";
import { models, PROJECTION_VERSION } from "./embed-model";
import { currentDocuments, IndexUnavailable, type Kind, openReader, type SemanticReader, textHash } from "./semantic-index";
import type { Concept } from "./query";
import type { FactFilters, FactRecord, Filters, SearchHit, Store } from "./store";
import { encodeGeneration, RowBuilder, topK, VectorFile } from "./vectors";

/**
 * Semantic retrieval over the whole metadata-filtered scope. Filters select eligible documents from
 * the archive first; then every eligible indexed row is scored against one query vector. No keyword
 * shortlist is involved. Chunks and shared vectors collapse to one entry per entity, and a row whose
 * source text changed after the last sync is never returned.
 */

export interface SemanticHit<K> {
  key: K;
  similarity: number;
}

export interface SemanticRun<K> {
  hits: SemanticHit<K>[];
  /** Entities the filters select. */
  inScope: number;
  /** Of those, entities with indexed text. */
  indexed: number;
  /** Neighbours under the similarity floor. */
  weak: number;
  /** Rows skipped because their source changed since the last sync. */
  stale: number;
  scoreMs: number;
}

export interface QueryStats {
  /** Query vectors served from the cache, and computed by the model. */
  cacheHits: number;
  computed: number;
  modelLoadMs: number | null;
  embedMs: number;
}

export interface SemanticOptions {
  /** Read and write the query vector cache. */
  cache: boolean;
  /** Starts the embedder; injected for tests. Closed with the search. */
  open?: () => Promise<Embedder>;
  /** A running embedder the caller owns and closes, such as one shared by every case of a benchmark. */
  embedder?: Embedder;
  /** A prepared reader, such as an in-memory index for a benchmark. */
  reader?: SemanticReader;
}

/** The weakest similarity kept: the configured value, or the model's calibrated floor. */
export function similarityFloor(settings: Settings) {
  return settings.search.semantic.minSimilarity ?? models[settings.embedding.model.name].similarityFloor;
}

export class SemanticSearch {
  readonly stats: QueryStats = { cacheHits: 0, computed: 0, modelLoadMs: null, embedMs: 0 };
  private embedder?: Embedder;

  private constructor(readonly store: Store, readonly settings: Settings, readonly reader: SemanticReader, readonly options: SemanticOptions) {}

  /** Throws EmbeddingUnavailable or IndexUnavailable with an actionable message. Never builds or downloads. */
  static open(store: Store, settings: Settings, options: SemanticOptions): SemanticSearch {
    if (!options.reader) {
      const reason = options.open || options.embedder ? undefined : unavailableReason(settings);
      if (reason) throw new EmbeddingUnavailable(reason);
    }
    return new SemanticSearch(store, settings, options.reader ?? openReader(settings, store.identity()), options);
  }

  get precision(): Precision { return this.reader.precision; }
  get generation() { return this.reader.generation; }

  /** The query vector for a text, from the local cache when allowed, else from the local model. */
  async query(text: string): Promise<Float32Array> {
    const key = createHash("sha256").update(`${this.reader.profileHash}\0query\0${PROJECTION_VERSION}\0${text}`).digest("hex");
    if (this.options.cache) {
      const hit = this.reader.cachedQuery(key, this.settings.search.cache.maxAgeDays);
      if (hit && hit.length === this.reader.file.header.dimensions) { this.stats.cacheHits++; return hit; }
    }
    const embedder = this.options.embedder ?? (this.embedder ??= await (this.options.open ?? (() => openEmbedder(this.settings)))());
    this.stats.modelLoadMs ??= this.options.embedder ? 0 : Math.round(embedder.loadMs);
    const started = performance.now();
    const [vector] = await embedder.embed("query", [text]);
    this.stats.embedMs += performance.now() - started;
    this.stats.computed++;
    if (this.options.cache) this.reader.cacheQuery(key, vector);
    return vector;
  }

  facts(vector: Float32Array, filters: Omit<FactFilters, "limit">, limit: number): SemanticRun<number> {
    const started = performance.now();
    const scope = this.store.factKeys(filters);
    const { factKeys, factRows } = this.reader.file.docs;
    const docs: number[] = [];
    for (let i = 0, j = 0; i < scope.length && j < factKeys.length;) {
      if (scope[i] < factKeys[j]) i++;
      else if (scope[i] > factKeys[j]) j++;
      else docs.push(j++);
    }
    const { keys, best } = this.collapse(vector, docs, d => factKeys[d], d => factRows[d]);
    return this.rank(keys, best, scope.length, limit, started, (a, b) => a - b, picked => {
      const current = new Map(this.store.factTexts(picked).map(f => [String(f.key), textHash(f.text)]));
      return { current, indexed: this.reader.hashes("fact", picked.map(String)) };
    });
  }

  sessions(vector: Float32Array, filters: Omit<Filters, "limit">, limit: number): SemanticRun<string> {
    const started = performance.now();
    const scope = this.store.sessionKeys(filters);
    const { sessionKeys, sessionRows, sessionIds } = this.reader.file.docs;
    const docs: number[] = [];
    for (let d = 0; d < sessionKeys.length; d++) if (scope.has(sessionIds[sessionKeys[d]])) docs.push(d);
    const { keys, best } = this.collapse(vector, docs, d => sessionIds[sessionKeys[d]], d => sessionRows[d]);
    return this.rank(keys, best, scope.size, limit, started, (a, b) => a < b ? -1 : a > b ? 1 : 0, picked => {
      const current = new Map(this.store.sessionTexts(picked).map(s => [s.key as string, textHash(s.text)]));
      return { current, indexed: this.reader.hashes("session", picked) };
    });
  }

  /** Scores each eligible row once and keeps each entity's best chunk. `docs` must be grouped by entity. */
  private collapse<K>(vector: Float32Array, docs: number[], keyOf: (d: number) => K, rowOf: (d: number) => number) {
    const used = new Uint8Array(this.reader.file.header.rows);
    for (const d of docs) used[rowOf(d)] = 1;
    let n = 0;
    for (const u of used) n += u;
    const rows = new Int32Array(n);
    for (let r = 0, i = 0; r < used.length; r++) if (used[r]) rows[i++] = r;
    const scores = this.reader.file.score(vector, rows);
    const byRow = new Float32Array(used.length);
    rows.forEach((r, i) => { byRow[r] = scores[i]; });
    const keys: K[] = [];
    const best: number[] = [];
    for (const d of docs) {
      const key = keyOf(d);
      const score = byRow[rowOf(d)];
      if (keys.length && keys[keys.length - 1] === key) best[best.length - 1] = Math.max(best[best.length - 1], score);
      else { keys.push(key); best.push(score); }
    }
    return { keys, best };
  }

  private rank<K>(keys: K[], best: number[], inScope: number, limit: number, started: number, order: (a: K, b: K) => number,
    hashes: (picked: K[]) => { current: Map<string, string>; indexed: Map<string, string> }): SemanticRun<K> {
    const floor = similarityFloor(this.settings);
    let weak = 0;
    for (const s of best) if (s < floor) weak++;
    const rejected = new Set<K>();
    let hits: SemanticHit<K>[] = [];
    // Normally one pass; a pass repeats only when rows went stale since the last sync.
    for (;;) {
      const top = topK(keys, best, limit, order, i => best[i] < floor || rejected.has(keys[i]));
      const { current, indexed } = hashes(top.map(t => t.key));
      const stale = top.filter(t => current.get(String(t.key)) !== indexed.get(String(t.key)));
      if (!stale.length) { hits = top.map(t => ({ key: t.key, similarity: t.score })); break; }
      for (const t of stale) rejected.add(t.key);
    }
    return { hits, inScope, indexed: keys.length - rejected.size, weak, stale: rejected.size, scoreMs: performance.now() - started };
  }

  async close() {
    await this.embedder?.close();
    if (!this.options.reader) this.reader.close();
  }
}

export interface Fused<K> {
  key: K;
  /** 1-based rank in each channel, in the order given; null when absent. */
  ranks: (number | null)[];
  score: number;
}

/**
 * Weighted reciprocal rank fusion: Σ weight / (k + rank), ranks from 1, absent contributes zero.
 * Ties go to the better best rank, then to the earlier channel. With `head`, each channel's first
 * `reserve` entries are kept within the first `head` results, so strong single-channel evidence is
 * not crowded out by entries both channels found.
 */
export function fuse<K>(channels: { keys: K[]; weight: number }[], k: number, head?: number, reserve = 2): Fused<K>[] {
  const entries = new Map<K, Fused<K> & { first: number }>();
  let order = 0;
  channels.forEach((channel, c) => channel.keys.forEach((key, i) => {
    let e = entries.get(key);
    if (!e) { e = { key, ranks: channels.map(() => null), score: 0, first: order++ }; entries.set(key, e); }
    if (e.ranks[c] !== null) return;
    e.ranks[c] = i + 1;
    e.score += channel.weight / (k + i + 1);
  }));
  const bestRank = (e: Fused<K>) => Math.min(...e.ranks.map(r => r ?? Infinity));
  const fused = [...entries.values()].sort((a, b) => b.score - a.score || bestRank(a) - bestRank(b) || a.first - b.first);
  if (head !== undefined && head < fused.length) {
    const protectedKeys = new Set(channels.flatMap(c => c.keys.slice(0, Math.min(reserve, head))));
    for (const key of protectedKeys) {
      const at = fused.findIndex(e => e.key === key);
      if (at < head) continue;
      // Replace the weakest unprotected entry in the head.
      let victim = head - 1;
      while (victim >= 0 && protectedKeys.has(fused[victim].key)) victim--;
      if (victim < 0) break;
      // The moved entry is weaker than the head, so it goes last in it; the victim follows right after.
      const [moved] = fused.splice(at, 1);
      const [out] = fused.splice(victim, 1);
      fused.splice(head - 1, 0, moved);
      fused.splice(head, 0, out);
    }
  }
  return fused.map(({ first: _, ...e }) => e);
}

export type Used = "keyword" | "semantic" | "hybrid";

export interface RetrievalExplain {
  requested: Retrieval;
  used: Used;
  /** Why auto used keywords only, or why semantic retrieval was skipped. */
  reason?: string;
  keywordMatches: number | null;
  semanticCandidates: number | null;
  semanticWeak: number | null;
  semanticStale: number | null;
  /** Entities in scope, and how many of them have indexed text. */
  coverage: { inScope: number; indexed: number } | null;
  generation: number | null;
  precision: Precision | null;
  similarityFloor: number | null;
  fusion: { k: number; keywordWeight: number; semanticWeight: number } | null;
  queryCache: "hit" | "miss" | "off" | null;
  modelLoadMs: number | null;
  queryEmbedMs: number | null;
  scoreMs: number | null;
}

export function blankExplain(requested: Retrieval, used: Used, reason?: string): RetrievalExplain {
  return {
    requested, used, reason, keywordMatches: null, semanticCandidates: null, semanticWeak: null, semanticStale: null, coverage: null,
    generation: null, precision: null, similarityFloor: null, fusion: null, queryCache: null, modelLoadMs: null, queryEmbedMs: null, scoreMs: null,
  };
}

/**
 * Chooses how to retrieve. Explicit semantic or hybrid retrieval fails with an actionable message when
 * the model or index is unavailable; auto falls back to keywords and says why.
 */
export function openRetrieval(requested: Retrieval, store: Store, settings: Settings, options: SemanticOptions):
  { used: Used; semantic?: SemanticSearch; reason?: string } {
  if (requested === "keyword") return { used: "keyword" };
  try {
    return { used: requested === "auto" ? "hybrid" : requested, semantic: SemanticSearch.open(store, settings, options) };
  } catch (error) {
    if (requested !== "auto" || !(error instanceof EmbeddingUnavailable || error instanceof IndexUnavailable)) throw error;
    return { used: "keyword", reason: error.message };
  }
}

/** Fills the semantic part of an explanation after a run. */
export function describeSemantic(explain: RetrievalExplain, semantic: SemanticSearch, run: SemanticRun<unknown>, settings: Settings) {
  explain.semanticCandidates = run.hits.length;
  explain.semanticWeak = run.weak;
  explain.semanticStale = run.stale;
  explain.coverage = { inScope: run.inScope, indexed: run.indexed };
  explain.generation = semantic.generation;
  explain.precision = semantic.precision;
  explain.similarityFloor = similarityFloor(settings);
  explain.queryCache = !semantic.options.cache ? "off" : semantic.stats.cacheHits ? "hit" : "miss";
  explain.modelLoadMs = semantic.stats.modelLoadMs;
  explain.queryEmbedMs = semantic.stats.computed ? Math.round(semantic.stats.embedMs) : null;
  explain.scoreMs = Math.round(run.scoreMs * 10) / 10;
  if (explain.used === "hybrid") {
    const { rrfConstant: k, keywordWeight, semanticWeight } = settings.search.hybrid;
    explain.fusion = { k, keywordWeight, semanticWeight };
  }
}

export interface SearchRequest<F> {
  /** Parsed search words for the keyword channel. */
  list: Concept[];
  /** The same words as text for the semantic channel. */
  text: string;
  filters: F;
  retrieval: Retrieval;
}

/**
 * One retrieval over keyword and semantic channels, each over the whole filtered scope, fused when
 * both run. `keywordFn` and `semanticFn` return ranked keys; `load` turns keys into results.
 */
async function search<K, R>(store: Store, settings: Settings, request: SearchRequest<{ limit: number }>, options: SemanticOptions,
  keywordFn: (limit: number) => { keys: K[]; rows: Map<K, R> }, semanticFn: (s: SemanticSearch, v: Float32Array, limit: number) => SemanticRun<K>,
  load: (keys: K[]) => R[], keyOf: (r: R) => K): Promise<{ results: R[]; retrieval: RetrievalExplain }> {
  const { limit } = request.filters;
  const pool = request.retrieval === "keyword" ? limit : Math.max(limit, settings.search.semantic.candidateLimit);
  const keyword = keywordFn(pool);
  const keywordOnly = (reason?: string) => {
    const retrieval = blankExplain(request.retrieval, "keyword", reason);
    retrieval.keywordMatches = keyword.keys.length;
    return { results: keyword.keys.slice(0, limit).map(k => keyword.rows.get(k)!), retrieval };
  };
  const opened = openRetrieval(request.retrieval, store, settings, options);
  if (!opened.semantic) return keywordOnly(opened.reason);
  try {
    const semantic = opened.semantic;
    const run = semanticFn(semantic, await semantic.query(request.text), pool);
    if (request.retrieval === "auto" && !run.indexed) return keywordOnly("Nothing in scope is in the semantic index yet. Run 'ompa embedding sync'.");
    const retrieval = blankExplain(request.retrieval, opened.used);
    retrieval.keywordMatches = opened.used === "hybrid" ? keyword.keys.length : null;
    describeSemantic(retrieval, semantic, run, settings);
    const { keywordWeight, semanticWeight, rrfConstant } = settings.search.hybrid;
    const order = (opened.used === "semantic" ? run.hits.map(h => h.key)
      : fuse([{ keys: keyword.keys, weight: keywordWeight }, { keys: run.hits.map(h => h.key), weight: semanticWeight }], rrfConstant, limit).map(f => f.key))
      .slice(0, limit);
    const loaded = new Map(load(order.filter(k => !keyword.rows.has(k))).map(r => [keyOf(r), r]));
    return { results: order.flatMap(k => keyword.rows.get(k) ?? loaded.get(k) ?? []), retrieval };
  } finally {
    await opened.semantic.close();
  }
}

/** `fact search` with any retrieval. Without semantic retrieval the result equals keyword search. */
export function searchFacts(store: Store, settings: Settings, request: SearchRequest<FactFilters>, options: SemanticOptions) {
  const { limit: _, ...scope } = request.filters;
  return search<number, FactRecord>(store, settings, request, options,
    pool => {
      const facts = request.list.length ? store.facts(request.list, { ...request.filters, limit: pool }) : [];
      return { keys: facts.map(f => f.id.value), rows: new Map(facts.map(f => [f.id.value, f])) };
    },
    (s, v, pool) => s.facts(v, scope, pool), keys => store.factsByKey(keys), f => f.id.value);
}

/** `session search` with any retrieval. */
export function searchSessions(store: Store, settings: Settings, request: SearchRequest<Filters>, options: SemanticOptions) {
  const { limit: _, ...scope } = request.filters;
  return search<string, SearchHit>(store, settings, request, options,
    pool => {
      const hits = store.searchSessions(request.list, { ...request.filters, limit: pool });
      return { keys: hits.map(h => h.id as string), rows: new Map(hits.map(h => [h.id as string, h])) };
    },
    (s, v, pool) => s.sessions(v, scope, pool), keys => store.sessionHits(keys), h => h.id as string);
}

/**
 * An in-memory index of an archive's facts, for benchmarks: nothing touches the disk. `vectors`
 * caches embeddings by text across scales and runs of the same benchmark.
 */
export async function memoryReader(store: Store, settings: Settings, embedder: Embedder, precision: Precision,
  vectors: Map<string, Float32Array>): Promise<SemanticReader> {
  const docs = currentDocuments(store, { ...settings, embedding: { ...settings.embedding, index: { ...settings.embedding.index, facts: true, sessions: false } } });
  const missing = [...new Map(docs.filter(d => !vectors.has(d.hash)).map(d => [d.hash, d])).values()];
  for (let i = 0; i < missing.length; i += 32) {
    const slice = missing.slice(i, i + 32);
    const out = await embedder.embed("passage", slice.map(d => d.text));
    slice.forEach((d, j) => vectors.set(d.hash, out[j]));
  }
  const dims = embedder.dimensions;
  const rows = new RowBuilder(precision, dims, Math.max(16, docs.length));
  const rowsOf = new Map<string, number[]>();
  const keys: number[] = [];
  const out: number[] = [];
  const hashes = new Map<string, string>();
  for (const d of [...docs].sort((a, b) => Number(a.entity) - Number(b.entity))) {
    hashes.set(d.entity, d.hash);
    let list = rowsOf.get(d.hash);
    if (!list) {
      const all = vectors.get(d.hash)!;
      list = Array.from({ length: all.length / dims }, (_, c) => rows.add(all.subarray(c * dims, (c + 1) * dims)));
      rowsOf.set(d.hash, list);
    }
    for (const r of list) { keys.push(Number(d.entity)); out.push(r); }
  }
  const parts = encodeGeneration({ profileHash: embedder.profileHash, archive: "memory", projection: PROJECTION_VERSION, generation: 0, created: 0 }, rows,
    { factKeys: Int32Array.from(keys), factRows: Int32Array.from(out), sessionKeys: new Int32Array(0), sessionRows: new Int32Array(0), sessionIds: [] });
  const bytes = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let offset = 0;
  for (const p of parts) { bytes.set(p, offset); offset += p.byteLength; }
  const file = VectorFile.fromBytes(bytes);
  const queries = new Map<string, Float32Array>();
  return {
    file, generation: 0, precision, profileHash: embedder.profileHash,
    hashes: (kind: Kind, entities) => new Map(kind === "fact" ? entities.flatMap(e => hashes.has(e) ? [[e, hashes.get(e)!]] : []) : []),
    cachedQuery: key => queries.get(key),
    cacheQuery: (key, vector) => { queries.set(key, vector); },
    close: () => file.close(),
  };
}
