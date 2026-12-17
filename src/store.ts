import { Database } from "bun:sqlite";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { EntryId, type Conversation, type Message, type ModelId, SessionId } from "./domain";
import { promptVersion, type Fact, type Knowledge, type PriorFact, type RelationType } from "./extract";
import { FactId, factSlug, type FactSlug, type SessionSlug, titleSlugs } from "./ids";
import type { SavedMessage } from "./preserve";
import type { DateRange } from "./dates";
import { type Concept, matchConcepts, type Params, rankingExpression, Where } from "./query";
import { archiveIdentitySql, initializeSchema, pickSessionSlug, reverse, SCHEMA_VERSION, SchemaError, uniqueSlug } from "./schema";

// These ordinal values are part of the file format. Append new levels, never reorder them.
const efforts = ["off", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"] as const;
/** Bump when the way messages are converted or preserved changes. Facts are versioned separately. */
export const preservationVersion = 1;

export interface Filters extends DateRange {
  project?: string;
  tag?: string;
  limit: number;
}

export interface SessionFilters extends Filters {
  /** A slug pattern such as `desk-*`, `*-lamp` or `*-office-*`, or a slug or OMP ID prefix. */
  id?: string;
}

export interface MessageFilters extends Filters {
  session?: SessionId;
  role?: Message["role"];
}

export interface FactFilters extends Filters {
  session?: SessionId;
  subject?: string;
  kinds?: string[];
  statuses?: string[];
}

/** How much of the database file is in use. */
export interface Space {
  /** Database size in bytes. */
  bytes: number;
  /** Bytes in free pages that a VACUUM would give back. */
  freeBytes: number;
}

export interface Stats extends Space {
  sessions: number;
  extracted: number;
  messages: number;
  facts: number;
  tags: number;
}

/** Whether the unused space passes both limits, so that rewriting the whole file is worth it. */
export function vacuumDue({ bytes, freeBytes }: Space, limits: { minFreeMiB: number; minFreePercent: number }) {
  return freeBytes > 0 && freeBytes >= limits.minFreeMiB * 1024 * 1024 && freeBytes * 100 >= bytes * limits.minFreePercent;
}

/** Database sizes in bytes before and after a VACUUM. */
export interface Vacuum {
  before: number;
  after: number;
}

export interface SessionListing {
  id: SessionId;
  slug: SessionSlug;
  title: string;
  project: string;
  modified: number;
  summary: string | null;
}

// A hit without an entry matched the session's title, summary or tags.
export interface SearchHit {
  id: SessionId;
  slug: SessionSlug;
  project: string;
  title: string;
  entry: EntryId | null;
  role: Message["role"] | null;
  snippet: string;
  score: number;
}

export interface FactRecord extends Omit<Fact, "reason" | "sources" | "slug"> {
  id: FactId;
  slug: FactSlug;
  session: SessionId;
  session_slug: SessionSlug;
  reason: string | null;
  /** Time of the latest supporting message. */
  timestamp: number;
  sources: EntryId[];
}

/** `outgoing`: this fact → other (this fact accepts the other). `incoming`: other → this fact. */
export interface FactRelation {
  direction: "outgoing" | "incoming";
  type: RelationType;
  fact: FactRecord & { retired: number | null };
}

export interface RelatedFacts {
  fact: FactDetail;
  relations: FactRelation[];
}

export interface ContextOptions {
  include: "messages" | "facts" | "all";
  before: number;
  after: number;
}

/** One anchor message with its ancestors and each continuation after it, as entry IDs. */
export interface ContextThread {
  anchor: EntryId;
  before: EntryId[];
  branches: EntryId[][];
  omitted_branches: number;
}

export interface ContextView {
  anchor: string;
  session: { id: SessionId; slug: SessionSlug; title: string; project: string };
  anchors: EntryId[];
  threads: ContextThread[];
  /** Every message in the threads once, in archive order. */
  messages?: (ArchivedMessage & { anchor: boolean })[];
  /** Facts citing those messages (`nearby`), plus the anchor fact and directly related facts. */
  facts?: (FactRecord & { retired: number | null; anchor: boolean; cites_anchor: boolean; nearby: boolean })[];
  relations?: { from: FactId; type: RelationType; to: FactId }[];
  omitted: { branches: number; facts: number };
}

export interface CoverageGroup {
  key: string;
  sessions: number;
  messages: number;
  facts: number;
  extracted: number;
  earliest: number;
  latest: number;
}

export interface Coverage {
  earliest: number | null;
  latest: number | null;
  sessions: number;
  messages: number;
  facts: number;
  extraction: Record<ExtractionStatus, number>;
  groups?: CoverageGroup[];
}

export interface RebuildSelection {
  session?: SessionId;
  outdated?: boolean;
  failed?: boolean;
  all?: boolean;
}

export interface RebuildTarget {
  id: SessionId;
  slug: SessionSlug;
  title: string;
  status: ExtractionStatus;
  /** Messages a model shortened at import. Facts can only use their shortened text. */
  shortened: number;
}

/** How re-extracted facts matched earlier ones. */
export interface Reconciliation {
  kept: number;
  added: number;
  retired: number;
}

export interface FactDetail extends FactRecord {
  /** When this fact stopped being current, or null. A retired ID never points to another claim. */
  retired: number | null;
  /** Facts that may replace a retired fact. Check them before relying on one. */
  replacements: FactId[];
}

export interface ArchivedMessage {
  entry: EntryId;
  parent: EntryId | null;
  timestamp: number;
  role: Message["role"];
  advisor: string | null;
  severity: NonNullable<Message["severity"]> | null;
  label: string | null;
  model: ModelId | null;
  effort: (typeof efforts)[number] | null;
  preservation: SavedMessage["preservation"];
  original_bytes: number;
  shortened_by: ModelId | null;
  text: string;
}

const extractionStatuses = ["complete", "outdated", "failed", "none"] as const;
export type ExtractionStatus = (typeof extractionStatuses)[number];

// Prompt changes affect the state of the extracted facts, never the freshness of the source.
const extractionState = `CASE WHEN extraction_status='complete' AND coalesce(extraction_version,0)<${promptVersion}
  THEN 'outdated' ELSE extraction_status END`;
/** Continuations shown per anchor and facts per context, so a busy fork cannot flood the output. */
const BRANCH_LIMIT = 8;
const FACT_LIMIT = 40;

export interface SessionView {
  id: SessionId;
  slug: SessionSlug;
  title: string;
  project: string;
  created: number;
  modified: number;
  archived: number;
  lineage: string | null;
  leaf: EntryId | null;
  summary: string | null;
  extraction_status: ExtractionStatus;
  extraction_version: number | null;
  extraction_models: ModelId[];
  tags: string[];
  messages: ArchivedMessage[];
}

type MessageRow = Omit<ArchivedMessage, "effort"> & { effort: number | null };
type FactRow = Omit<FactRecord, "id" | "sources"> & { public: number; sources: string };

function sessionScope(where: Where, filters: { project?: string; tag?: string }) {
  if (filters.project !== undefined) where.add("s.project=?", filters.project);
  if (filters.tag !== undefined) where.add("EXISTS(SELECT 1 FROM session_tags WHERE session=s.id AND tag=?)", filters.tag.toLowerCase());
  return where;
}

function timeScope(where: Where, column: string, { since, until }: DateRange) {
  if (since !== undefined) where.add(`${column}>=?`, since);
  if (until !== undefined) where.add(`${column}<=?`, until);
  return where;
}

/** Sessions with any archived message in the range. */
function activityScope(where: Where, range: DateRange) {
  if (range.since === undefined && range.until === undefined) return where;
  const inner = timeScope(new Where(), "m.timestamp", range);
  return where.add(`EXISTS(SELECT 1 FROM messages m WHERE m.session=s.id AND ${inner})`, ...inner.params);
}

// Ranking prefers settled outcomes but keeps alternatives, rejected and superseded facts in the list.
const factWeight = `(CASE f.kind WHEN 'decision' THEN 1.5 WHEN 'user_choice' THEN 1.5 WHEN 'user_action' THEN 1.5
  WHEN 'preference' THEN 1.3 WHEN 'finding' THEN 1.3 WHEN 'solution' THEN 1.1 WHEN 'constraint' THEN 1.1
  WHEN 'question' THEN 0.8 ELSE 1.0 END) * (CASE f.status WHEN 'confirmed' THEN 1.2 WHEN 'rejected' THEN 0.7
  WHEN 'superseded' THEN 0.7 ELSE 1.0 END)`;
const factText = "f.subject||' '||f.content||' '||coalesce(f.reason,'')";

function factScope(filters: Omit<FactFilters, "limit">) {
  const where = timeScope(sessionScope(new Where().add("f.retired IS NULL"), filters), "f.timestamp", filters);
  if (filters.session !== undefined) where.add("f.session=?", filters.session);
  if (filters.subject !== undefined) where.add("instr(lower(f.subject),lower(?))>0", filters.subject);
  if (filters.kinds?.length) where.add("f.kind IN (SELECT value FROM json_each(?))", JSON.stringify(filters.kinds));
  if (filters.statuses?.length) where.add("f.status IN (SELECT value FROM json_each(?))", JSON.stringify(filters.statuses));
  return where;
}

const messageColumns = (body: string) => `m.entry,m.parent,m.timestamp,m.role,m.advisor,m.severity,m.label,
  models.name model,m.effort,m.preservation,m.original_bytes,shortener.name shortened_by,${body} text
  FROM messages m LEFT JOIN models ON m.model_id=models.id LEFT JOIN models shortener ON m.shortened_by=shortener.id`;

const factColumns = (extra = "") => `f.public,f.slug,s.id session,s.slug session_slug,f.kind,f.subject,f.content,f.reason,f.status,
  f.timestamp,${extra}(SELECT json_group_array(m.entry) FROM fact_sources fs JOIN messages m ON m.id=fs.message WHERE fs.fact=f.id) sources
  FROM facts f JOIN sessions s ON s.id=f.session`;

const toMessage = (m: MessageRow): ArchivedMessage => ({ ...m, effort: m.effort === null ? null : efforts[m.effort] });
const toFact = ({ public: n, sources, ...row }: FactRow): FactRecord => ({ id: FactId.of(n), ...row, sources: JSON.parse(sources) });

/** The text embedded for a fact. Changing it requires a new PROJECTION_VERSION. */
export function factProjection(f: { subject: string; content: string; reason: string | null }) {
  return [f.subject, f.content, f.reason].filter(Boolean).join("\n");
}

/** The text embedded for a session. Changing it requires a new PROJECTION_VERSION. */
export function sessionProjection(s: { title: string; summary: string | null; tags: string | null }) {
  return [s.title, s.summary, s.tags].filter(Boolean).join("\n");
}

/** Collapses case, Unicode forms and spacing so that a rephrased extraction can match the same claim. */
function normalizeClaim(text: string) {
  return text.normalize("NFKC").toLowerCase().replace(/\s+/g, " ").replace(/[\s.!?。]+$/u, "").trim();
}

export class Store {
  private db: Database;

  /** Snapshot an explicit benchmark input without leaving any private temporary files. */
  static snapshot(file: string) {
    const source = new Store(file, true);
    try { return new Store(source.db.serialize(), true); }
    finally { source.close(); }
  }

  /** Only initialize an empty database. Queries and previews never migrate a user's archive. */
  constructor(file: string | Buffer, readonly = false) {
    if (typeof file === "string") {
      if (!readonly && file !== ":memory:") mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
      this.db = new Database(file, { readonly, create: !readonly, strict: true });
    } else {
      this.db = Database.deserialize(file, { readonly: true, strict: true });
    }
    try {
      this.db.exec("PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000");
      const { user_version: version } = this.db.query<{ user_version: number }, []>("PRAGMA user_version").get()!;
      if (version === 0 && !readonly) initializeSchema(this.db);
      else if (version !== SCHEMA_VERSION) {
        const advice = version > SCHEMA_VERSION ? "Update ompa." :
          "Keep a copy of this file. Move it aside and run 'ompa source import' to start a new archive from original sessions.";
        throw new SchemaError(`Unsupported archive format ${version}. Expected format ${SCHEMA_VERSION}. ${advice}`);
      }
    } catch (error) {
      this.db.close();
      throw error;
    }
  }

  close() { this.db.close(); }

  sourceStatus(info: { id: SessionId; modified: number }) {
    const row = this.db.query<{ modified: number; state: ExtractionStatus }, [string]>(
      `SELECT modified, ${extractionState} state FROM sessions WHERE id=?`).get(info.id);
    if (!row) return "missing";
    if (row.modified !== info.modified) return "outdated";
    switch (row.state) {
      case "complete": return "current";
      case "none": return "messages only";
      case "failed": return "failed";
      case "outdated": return "older extraction";
    }
  }

  current(info: { id: SessionId; modified: number }, needFacts: boolean) {
    const status = this.sourceStatus(info);
    return status !== "missing" && status !== "outdated" && !(needFacts && status === "messages only");
  }

  has(id: SessionId) {
    return !!this.db.query("SELECT 1 FROM sessions WHERE id=?").get(id);
  }

  /** Records a failed extraction. Earlier facts stay until a later extraction succeeds. */
  markFailed(id: SessionId, error: string) {
    this.db.run("UPDATE sessions SET extraction_status='failed',extraction_error=? WHERE id=?", [error.slice(0, 500), id]);
  }

  /** The first candidate slug no other session uses. */
  freeSlug(candidates: SessionSlug[]) {
    return candidates.find(slug => !this.db.query("SELECT 1 FROM sessions WHERE slug=?").get(slug));
  }

  /**
   * Saves a session in place. The session keeps its slug and its facts keep their numbers. Messages
   * that disappeared are removed; facts left without any supporting message are retired.
   * Without new knowledge, earlier facts stay and the extraction is marked outdated.
   */
  save(info: Conversation, messages: SavedMessage[], knowledge?: Knowledge, alternatives: SessionSlug[] = []) {
    const db = this.db;
    const putModel = db.query("INSERT OR IGNORE INTO models(name) VALUES (?)");
    const putMessage = db.query(`INSERT INTO messages(session,entry,parent,timestamp,role,body,model_id,effort,
      advisor,severity,label,original_bytes,preservation,shortened_by)
      VALUES(?1,?2,?3,?4,?5,?6,(SELECT id FROM models WHERE name=?7),?8,?9,?10,?11,?12,?13,(SELECT id FROM models WHERE name=?14))
      ON CONFLICT(session,entry) DO UPDATE SET parent=excluded.parent,timestamp=excluded.timestamp,role=excluded.role,
        body=excluded.body,model_id=excluded.model_id,effort=excluded.effort,advisor=excluded.advisor,severity=excluded.severity,
        label=excluded.label,original_bytes=excluded.original_bytes,preservation=excluded.preservation,shortened_by=excluded.shortened_by
      WHERE (parent,timestamp,role,body,model_id,effort,advisor,severity,label,original_bytes,preservation,shortened_by)
        IS NOT (excluded.parent,excluded.timestamp,excluded.role,excluded.body,excluded.model_id,excluded.effort,excluded.advisor,
        excluded.severity,excluded.label,excluded.original_bytes,excluded.preservation,excluded.shortened_by)`);
    db.transaction(() => {
      const prior = db.query("SELECT modified, extraction_status FROM sessions WHERE id=?").get(info.id) as
        { modified: number; extraction_status: ExtractionStatus } | null;
      if (prior && prior.modified > info.modified) throw new Error(`Newer archive exists for ${info.id}`);
      const now = Date.now();
      if (!prior) {
        const slug = pickSessionSlug(info.id, [...knowledge?.slugs ?? [], ...alternatives, ...titleSlugs(info.title)],
          candidate => !!db.query("SELECT 1 FROM sessions WHERE slug=?").get(candidate));
        db.run(`INSERT INTO sessions(id,slug,slug_reversed,project,title,created,modified,archived,lineage,leaf,
          preservation_version,extraction_status) VALUES(?,?,?,?,?,?,?,?,?,?,?,'none')`,
          [info.id, slug, reverse(slug), info.project, info.title, info.created, info.modified, now,
            info.parentSession ?? null, info.leaf ?? null, preservationVersion]);
        for (const word of slug.split("-")) db.run("INSERT OR IGNORE INTO session_slug_words VALUES(?,?)", [word, info.id]);
      } else {
        db.run(`UPDATE sessions SET project=?,title=?,created=?,modified=?,archived=?,lineage=?,leaf=?,preservation_version=?
          WHERE id=?`, [info.project, info.title, info.created, info.modified, now, info.parentSession ?? null,
          info.leaf ?? null, preservationVersion, info.id]);
      }
      for (const m of messages) {
        if (m.model) putModel.run(m.model);
        if (m.shortenedBy) putModel.run(m.shortenedBy);
        putMessage.run(info.id, m.id, m.parent, m.timestamp, m.role, m.text, m.model ?? null,
          m.effort ? efforts.indexOf(m.effort) : null, m.advisor ?? null, m.severity ?? null, m.label ?? null,
          m.originalBytes, m.preservation, m.shortenedBy ?? null);
      }
      db.run("DELETE FROM messages WHERE session=? AND entry NOT IN (SELECT value FROM json_each(?))",
        [info.id, JSON.stringify(messages.map(m => m.id))]);
      if (knowledge) this.applyKnowledge(info.id, knowledge, now);
      else if (prior?.extraction_status === "complete") db.run("UPDATE sessions SET extraction_status='outdated' WHERE id=?", [info.id]);
      this.refreshFacts(info.id, now);
    }).immediate();
  }

  /** Sessions selected for `fact rebuild`, with their archived messages in tree order. */
  rebuildTargets(selection: RebuildSelection): RebuildTarget[] {
    const where = new Where();
    if (selection.session !== undefined) where.add("id=?", selection.session);
    else if (selection.failed) where.add("extraction_status='failed'");
    else if (selection.outdated) {
      where.add(`(${extractionState}) IN ('none','outdated')`);
    }
    return this.db.query<RebuildTarget, Params>(`SELECT id,slug,title,${extractionState} status,
        (SELECT count(*) FROM messages WHERE session=s.id AND preservation='summarized') shortened
      FROM sessions s WHERE ${where} ORDER BY created,id`).all(...where.params);
  }

  /** Only active claims from this session can be reused by a new extraction. */
  previousFacts(session: SessionId): PriorFact[] {
    return this.db.query<Omit<PriorFact, "id" | "sources"> & { public: number; sources: string }, [string]>(
      `SELECT f.public,f.kind,f.content,f.subject,f.status,
       (SELECT json_group_array(m.entry) FROM fact_sources fs JOIN messages m ON m.id=fs.message WHERE fs.fact=f.id) sources
       FROM facts f WHERE f.session=? AND f.retired IS NULL ORDER BY f.public`).all(session)
      .map(({ public: number, sources, ...claim }) => ({ ...claim, id: FactId.of(number), sources: JSON.parse(sources) }));
  }

  /** A session's archived messages, parents before children, as extraction reads them. */
  archivedMessages(session: SessionId): Message[] {
    return this.db.query<Message, [string]>("SELECT entry id,parent,timestamp,role,body text FROM messages WHERE session=? ORDER BY rowid")
      .all(session);
  }

  /** Replaces a session's derived knowledge in one transaction, after extraction succeeded. */
  rebuild(session: SessionId, knowledge: Knowledge): Reconciliation {
    return this.db.transaction(() => {
      const now = Date.now();
      const result = this.applyKnowledge(session, knowledge, now);
      this.refreshFacts(session, now);
      return result;
    }).immediate();
  }

  /** Replaces a session's summary, tags and facts, keeping the numbers of facts that did not change. */
  private applyKnowledge(session: SessionId, knowledge: Knowledge, now: number): Reconciliation {
    const db = this.db;
    db.run(`UPDATE sessions SET summary=?,extraction_version=?,extraction_models=?,extraction_status='complete',extraction_error=NULL
      WHERE id=?`, [knowledge.summary, promptVersion, JSON.stringify(knowledge.models), session]);
    db.run("DELETE FROM session_tags WHERE session=?", [session]);
    for (const tag of knowledge.tags) db.run("INSERT OR IGNORE INTO session_tags VALUES(?,?)", [session, tag]);

    type Old = { id: number; public: number; kind: string; content: string; sources: string };
    const old = db.query<Old, [string]>(`SELECT f.id,f.public,f.kind,f.content,
        (SELECT json_group_array(m.entry) FROM fact_sources fs JOIN messages m ON m.id=fs.message WHERE fs.fact=f.id) sources
      FROM facts f WHERE f.session=? AND f.retired IS NULL`).all(session)
      .map(row => ({ ...row, claim: `${row.kind}\n${normalizeClaim(row.content)}`, entries: new Set<string>(JSON.parse(row.sources)) }));
    const incoming = knowledge.facts.map(fact => {
      if (!fact.sources.length) throw new Error("Fact without sources");
      return { fact, claim: `${fact.kind}\n${normalizeClaim(fact.content)}`, entries: new Set<string>(fact.sources) };
    });
    // Reuse a number only for the same normalized claim: first with identical sources, then with
    // overlapping sources when the pairing is unambiguous on both sides.
    const matches = new Map<number, (typeof old)[number]>();
    const unused = new Set(old);
    incoming.forEach((n, index) => {
      const same = [...unused].find(o => o.claim === n.claim && o.entries.size === n.entries.size && [...o.entries].every(e => n.entries.has(e)));
      if (same) { matches.set(index, same); unused.delete(same); }
    });
    const overlaps = (a: Set<string>, b: Set<string>) => [...a].some(e => b.has(e));
    incoming.forEach((n, index) => {
      if (matches.has(index)) return;
      const candidates = [...unused].filter(o => o.claim === n.claim && overlaps(o.entries, n.entries));
      if (candidates.length !== 1) return;
      const rivals = incoming.filter((other, i) => !matches.has(i) && other.claim === n.claim && overlaps(candidates[0].entries, other.entries));
      if (rivals.length === 1) { matches.set(index, candidates[0]); unused.delete(candidates[0]); }
    });

    // Explicit comparisons come only from prior claims shown on the same branch.
    // Never infer a replacement from shared sources: a single message may make several unrelated claims.
    const byPublic = new Map(old.map(o => [o.public, o]));
    const declared = knowledge.lineage ?? [];
    const forward = Map.groupBy(declared, edge => edge.prior.value);
    const backward = Map.groupBy(declared, edge => edge.index);
    for (const edge of declared) {
      const before = byPublic.get(edge.prior.value);
      const after = incoming[edge.index];
      if (!before || !after || !overlaps(before.entries, after.entries)) throw new Error("Stale or unrelated previous fact");
      if (edge.type !== "same" || !unused.has(before) || matches.has(edge.index)) continue;
      if (before.kind !== after.fact.kind || forward.get(before.public)!.length !== 1 ||
        backward.get(edge.index)!.some(other => other.type !== "merge" && other !== edge)) continue;
      matches.set(edge.index, before);
      unused.delete(before);
    }

    const putSource = db.query(`INSERT INTO fact_sources(fact,message)
      VALUES(?1,(SELECT id FROM messages WHERE session=?2 AND entry=?3 AND (?4 != 'decision' OR role='assistant')))`);
    const slugTaken = (slug: string) => !!db.query("SELECT 1 FROM facts WHERE session=? AND slug=?").get(session, slug);
    const rows = incoming.map(({ fact, entries }, index) => {
      const match = matches.get(index);
      let id: number;
      if (match) {
        id = match.id;
        db.run("UPDATE facts SET kind=?,subject=?,content=?,reason=?,status=? WHERE id=?",
          [fact.kind, fact.subject, fact.content, fact.reason ?? null, fact.status, id]);
        db.run("DELETE FROM fact_sources WHERE fact=?", [id]);
      } else {
        const { next } = db.query<{ next: number }, []>("UPDATE counters SET next=next+1 WHERE name='fact' RETURNING next-1 next").get()!;
        const slug = uniqueSlug(fact.slug ?? factSlug(fact.subject), slugTaken);
        id = Number(db.run(`INSERT INTO facts(public,session,slug,kind,subject,content,reason,status,timestamp)
          VALUES(?,?,?,?,?,?,?,?,0)`, [next, session, slug, fact.kind, fact.subject, fact.content, fact.reason ?? null, fact.status]).lastInsertRowid);
      }
      for (const entry of entries) putSource.run(id, session, entry, fact.kind);
      return id;
    });
    // Extracted relations replace earlier ones within this session. Links to other sessions stay.
    db.run(`DELETE FROM fact_relations WHERE source IN (SELECT id FROM facts WHERE session=?1)
      AND target IN (SELECT id FROM facts WHERE session=?1)`, [session]);
    for (const { from, type, to } of knowledge.relations ?? []) {
      if (rows[from] === undefined || rows[to] === undefined || rows[from] === rows[to]) throw new Error("Relation between unknown facts");
      db.run("INSERT OR IGNORE INTO fact_relations VALUES(?,?,?)", [rows[from], rows[to], type]);
    }
    for (const retired of unused) {
      db.run("UPDATE facts SET retired=? WHERE id=?", [now, retired.id]);
      const replacements = new Set<number>();
      for (const edge of forward.get(retired.public) ?? []) {
        // An explicit but ambiguous equivalence gives possible successors, not a unique ID owner.
        if (edge.type === "same" && incoming[edge.index].fact.kind === retired.kind) replacements.add(rows[edge.index]);
        if (edge.type === "split" && forward.get(retired.public)!.length > 1) replacements.add(rows[edge.index]);
        if (edge.type === "merge" && (backward.get(edge.index)!.length > 1 || matches.has(edge.index))) replacements.add(rows[edge.index]);
      }
      // A duplicate normalized claim with ambiguous sources gets fresh IDs, not an arbitrary winner.
      incoming.forEach((n, index) => {
        if (n.claim === retired.claim && overlaps(retired.entries, n.entries)) replacements.add(rows[index]);
      });
      for (const replacement of replacements) {
        db.run("INSERT INTO fact_replacements VALUES(?,?)", [retired.id, replacement]);
      }
    }
    return { kept: matches.size, added: rows.length - matches.size, retired: unused.size };
  }

  /** Recomputes evidence times, retires facts without evidence and reindexes the session. */
  private refreshFacts(session: SessionId, now: number) {
    const db = this.db;
    db.run(`UPDATE facts SET retired=? WHERE session=? AND retired IS NULL
      AND NOT EXISTS(SELECT 1 FROM fact_sources WHERE fact=facts.id)`, [now, session]);
    db.run(`UPDATE facts SET timestamp=(SELECT max(m.timestamp) FROM fact_sources fs JOIN messages m ON m.id=fs.message
      WHERE fs.fact=facts.id) WHERE session=? AND retired IS NULL`, [session]);
    const { rowid } = db.query<{ rowid: number }, [string]>("SELECT rowid FROM sessions WHERE id=?").get(session)!;
    db.run("DELETE FROM session_index WHERE rowid=?", [rowid]);
    db.run(`INSERT INTO session_index(rowid,title,summary,tags) SELECT s.rowid,s.title,coalesce(s.summary,''),
      coalesce((SELECT group_concat(tag,' ') FROM session_tags WHERE session=s.id),'') FROM sessions s WHERE s.id=?`, [session]);
  }

  stats(): Stats {
    const counts = this.db.query<Omit<Stats, keyof Space>, []>(`SELECT count(*) sessions,
      count(*) FILTER (WHERE (${extractionState})='complete') extracted,
      (SELECT count(*) FROM messages) messages, (SELECT count(*) FROM facts WHERE retired IS NULL) facts,
      (SELECT count(DISTINCT tag) FROM session_tags) tags FROM sessions`).get()!;
    return { ...counts, ...this.space() };
  }

  space(): Space {
    return this.db.query<Space, []>(`SELECT c.page_count * s.page_size bytes, f.freelist_count * s.page_size freeBytes
      FROM pragma_page_count c, pragma_page_size s, pragma_freelist_count f`).get()!;
  }

  /** Rewrites the file without its free pages. Waits up to the busy timeout for other connections to finish. */
  vacuum(): Vacuum {
    const before = this.space().bytes;
    this.db.exec("VACUUM");
    return { before, after: this.space().bytes };
  }

  verify() {
    const results = this.db.query("PRAGMA integrity_check").values();
    if (results.length !== 1 || results[0][0] !== "ok" || this.db.query("PRAGMA foreign_key_check").get()) {
      throw new Error("Archive integrity check failed");
    }
    // Compares each external-content index with its table. This needs a writable connection but writes nothing.
    for (const index of ["message_index", "fact_index"]) {
      try {
        this.db.run(`INSERT INTO ${index}(${index},rank) VALUES('integrity-check',1)`);
      } catch (error) {
        if (error instanceof Error && /corrupt/i.test(error.message)) throw new Error(`The ${index} search index does not match the archive`);
        throw error;
      }
    }
    return this.stats();
  }

  /** A session by OMP ID, slug, or a unique prefix of either. */
  resolve(ref: string): SessionId {
    const exact = this.db.query<{ id: SessionId }, [string]>("SELECT id FROM sessions WHERE id=?1 OR slug=?1").get(ref);
    if (exact) return exact.id;
    if (!/^[A-Za-z0-9._-]+$/.test(ref)) throw new Error(`Session not found: ${ref}`);
    const rows = this.db.query<{ id: SessionId }, [string]>(`SELECT id FROM sessions WHERE id GLOB ?1||'*'
      UNION SELECT id FROM sessions WHERE slug GLOB lower(?1)||'*' LIMIT 2`).all(ref);
    if (!rows.length) throw new Error(`Session not found: ${ref}`);
    if (rows.length > 1) throw new Error(`Ambiguous session prefix ${ref}. Add more characters or use the full slug.`);
    return rows[0].id;
  }

  /** Recently active sessions first. With dates, only sessions with messages in the range. */
  sessions(filters: SessionFilters): SessionListing[] {
    const where = activityScope(sessionScope(new Where(), filters), filters);
    if (filters.id !== undefined) slugPattern(where, filters.id);
    return this.db.query<SessionListing, Params>(`SELECT s.id,s.slug,s.title,s.project,s.modified,s.summary
      FROM sessions s WHERE ${where} ORDER BY s.modified DESC LIMIT ?`).all(...where.params, filters.limit);
  }

  /** Sessions whose title, summary or tags match, best first. */
  searchSessions(list: Concept[], filters: Filters): SearchHit[] {
    const where = activityScope(sessionScope(new Where(), filters), filters);
    matchConcepts(where, list, "session_index", "s.rowid",
      "s.title||' '||coalesce(s.summary,'')||' '||coalesce((SELECT group_concat(tag,' ') FROM session_tags WHERE session=s.id),'')");
    return this.ranked<SearchHit>(`SELECT s.id,s.slug,s.project,s.title,NULL entry,NULL role,
      coalesce(r.snippet,substr(s.title,1,120)) snippet,coalesce(r.score,0) score FROM sessions s
      LEFT JOIN (SELECT rowid,snippet(session_index,-1,'[',']','…',28) snippet,bm25(session_index,5,3,1) score
        FROM session_index WHERE session_index MATCH ?) r ON r.rowid=s.rowid
      WHERE ${where} ORDER BY score, s.modified DESC LIMIT ?`, list, where, filters.limit);
  }

  /** Messages whose text matches, best first. */
  searchMessages(list: Concept[], filters: MessageFilters): SearchHit[] {
    const where = timeScope(sessionScope(new Where(), filters), "m.timestamp", filters);
    if (filters.session !== undefined) where.add("m.session=?", filters.session);
    if (filters.role !== undefined) where.add("m.role=?", filters.role);
    matchConcepts(where, list, "message_index", "m.id", "m.body");
    return this.ranked<SearchHit>(`SELECT s.id,s.slug,s.project,s.title,m.entry,m.role,
      coalesce(r.snippet,substr(m.body,1,160)) snippet,coalesce(r.score,0) score
      FROM messages m JOIN sessions s ON s.id=m.session
      LEFT JOIN (SELECT rowid,snippet(message_index,0,'[',']','…',28) snippet,rank score
        FROM message_index WHERE message_index MATCH ?) r ON r.rowid=m.id
      WHERE ${where} ORDER BY score, m.timestamp DESC LIMIT ?`, list, where, filters.limit);
  }

  /**
   * Current facts. Without search words, newest evidence first. With words, best match first: subject,
   * content and reason weigh 5, 3 and 1, and settled kinds and statuses rank higher.
   */
  facts(list: Concept[], filters: FactFilters): FactRecord[] {
    const where = factScope(filters);
    if (!list.length) {
      return this.db.query<FactRow, Params>(`SELECT ${factColumns()} WHERE ${where} ORDER BY f.timestamp DESC LIMIT ?`)
        .all(...where.params, filters.limit).map(toFact);
    }
    matchConcepts(where, list, "fact_index", "f.id", factText);
    return this.ranked<FactRow>(`SELECT ${factColumns()} LEFT JOIN (SELECT rowid,bm25(fact_index,5,3,1) score
        FROM fact_index WHERE fact_index MATCH ?) r ON r.rowid=f.id
      WHERE ${where} ORDER BY coalesce(r.score,0)*${factWeight}, f.timestamp DESC LIMIT ?`, list, where, filters.limit).map(toFact);
  }

  /** A database created by an earlier schema-3 release has no semantic identity until its first sync. */
  identity(): string | null {
    if (!this.db.query("SELECT 1 FROM sessions LIMIT 1").get()) return null;
    if (!this.db.query("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='archive_identity'").get()) return null;
    return this.db.query<{ value: string }, []>("SELECT value FROM archive_identity WHERE singleton=1").get()?.value ?? null;
  }

  /** Actual sync only. Never create metadata during a preview, search or status check. */
  ensureIdentity() {
    if (this.identity() || !this.db.query("SELECT 1 FROM sessions LIMIT 1").get()) return;
    const db = new Database(this.db.filename, { readwrite: true, create: false });
    try {
      db.exec("PRAGMA busy_timeout=5000");
      db.transaction(() => {
        if (db.query("PRAGMA user_version").values()[0][0] !== SCHEMA_VERSION) throw new SchemaError("Archive changed during sync");
        db.exec(archiveIdentitySql);
      }).immediate();
    } finally { db.close(); }
    if (!this.identity()) throw new SchemaError("Archive replaced while assigning its identity. Run embedding sync again.");
  }

  /** Text of every current fact, for the semantic index. IDs and structured fields are left out. */
  factTexts(ids?: number[]): { key: number; text: string }[] {
    const where = ids ? "AND public IN (SELECT value FROM json_each(?))" : "";
    return this.db.query<{ key: number; subject: string; content: string; reason: string | null }, string[]>(
      `SELECT public key,subject,content,reason FROM facts WHERE retired IS NULL ${where} ORDER BY public`)
      .all(...ids ? [JSON.stringify(ids)] : []).map(r => ({ key: r.key, text: factProjection(r) }));
  }

  /** Text of every session: title, summary and tags. */
  sessionTexts(ids?: string[]): { key: SessionId; text: string }[] {
    const where = ids ? "WHERE s.id IN (SELECT value FROM json_each(?))" : "";
    return this.db.query<{ key: SessionId; title: string; summary: string | null; tags: string | null }, string[]>(
      `SELECT s.id key,s.title,s.summary,(SELECT group_concat(tag,', ') FROM (SELECT tag FROM session_tags WHERE session=s.id ORDER BY tag)) tags
      FROM sessions s ${where} ORDER BY s.id`).all(...ids ? [JSON.stringify(ids)] : []).map(r => ({ key: r.key, text: sessionProjection(r) }));
  }

  /** Public numbers of the current facts the filters select, ascending. */
  factKeys(filters: Omit<FactFilters, "limit">): Int32Array {
    const where = factScope(filters);
    return Int32Array.from(this.db.query<[number], Params>(`SELECT f.public FROM facts f JOIN sessions s ON s.id=f.session
      WHERE ${where} ORDER BY f.public`).values(...where.params).map(r => r[0]));
  }

  /** IDs of the sessions the filters select, as for session search. */
  sessionKeys(filters: Omit<Filters, "limit">): Set<string> {
    const where = activityScope(sessionScope(new Where(), filters), filters);
    return new Set(this.db.query<{ id: string }, Params>(`SELECT s.id FROM sessions s WHERE ${where}`).all(...where.params).map(r => r.id));
  }

  /** Current facts by public number, in the given order. */
  factsByKey(keys: number[]): FactRecord[] {
    if (!keys.length) return [];
    const rows = this.db.query<FactRow, [string]>(`SELECT ${factColumns()} WHERE f.retired IS NULL AND f.public IN (SELECT value FROM json_each(?))`)
      .all(JSON.stringify(keys)).map(toFact);
    const byKey = new Map(rows.map(f => [f.id.value, f]));
    return keys.flatMap(k => byKey.get(k) ?? []);
  }

  /** Sessions as search hits, in the given order. */
  sessionHits(ids: string[]): SearchHit[] {
    if (!ids.length) return [];
    const rows = this.db.query<SearchHit, [string]>(`SELECT s.id,s.slug,s.project,s.title,NULL entry,NULL role,
      substr(coalesce(s.summary,s.title),1,160) snippet,0 score FROM sessions s WHERE s.id IN (SELECT value FROM json_each(?))`)
      .all(JSON.stringify(ids));
    const byId = new Map(rows.map(r => [r.id as string, r]));
    return ids.flatMap(id => byId.get(id) ?? []);
  }

  /** How many current facts the filters select, before any search words. */
  countFacts(filters: Omit<FactFilters, "limit">): number {
    const where = factScope(filters);
    return this.db.query<{ n: number }, Params>(`SELECT count(*) n FROM facts f JOIN sessions s ON s.id=f.session WHERE ${where}`)
      .get(...where.params)!.n;
  }

  /** Relations that touch any of these facts. */
  relationsOf(ids: FactId[]): { from: FactId; type: RelationType; to: FactId }[] {
    if (!ids.length) return [];
    return this.db.query<{ source: number; type: RelationType; target: number }, [string]>(`SELECT a.public source,r.type,b.public target
      FROM fact_relations r JOIN facts a ON a.id=r.source JOIN facts b ON b.id=r.target
      WHERE a.public IN (SELECT value FROM json_each(?1)) OR b.public IN (SELECT value FROM json_each(?1))
      ORDER BY a.public,r.type,b.public`).all(JSON.stringify(ids.map(id => id.value)))
      .map(e => ({ from: FactId.of(e.source), type: e.type, to: FactId.of(e.target) }));
  }

  /** Runs a query whose first parameter is the ranking expression; substring-only searches rank by time. */
  private ranked<T>(sql: string, list: Concept[], where: Where, limit: number): T[] {
    return this.db.query<T, Params>(sql).all(rankingExpression(list) ?? '""', ...where.params, limit);
  }

  /** A fact by its short ID (`4f4`) or `SESSION/FACT-SLUG`, including retired facts. */
  fact(ref: string): FactDetail {
    type Row = FactRow & { retired: number | null; key: number };
    const select = `SELECT ${factColumns("f.retired,f.id key,")}`;
    const slash = ref.lastIndexOf("/");
    const row = slash < 0
      ? this.db.query<Row, [number]>(`${select} WHERE f.public=?`).get(FactId.parse(ref).value)
      : this.db.query<Row, [string, string]>(`${select} WHERE f.session=? AND f.slug=?`).get(this.resolve(ref.slice(0, slash)), ref.slice(slash + 1));
    if (!row) throw new Error(`Fact not found: ${ref}`);
    const { retired, key, ...fact } = row;
    const replacements = this.db.query<{ public: number }, [number]>(`SELECT f.public FROM fact_replacements r
      JOIN facts f ON f.id=r.replacement WHERE r.retired=? ORDER BY f.public`).all(key).map(r => FactId.of(r.public));
    return { ...toFact(fact), retired, replacements };
  }

  /** Facts explicitly related to a fact, in both directions. */
  related(ref: string): RelatedFacts {
    const fact = this.fact(ref);
    type Row = FactRow & { retired: number | null; direction: "outgoing" | "incoming"; type: RelationType };
    const select = (direction: string) => `SELECT '${direction}' direction,r.type,${factColumns("f.retired,")}`;
    const rows = this.db.query<Row, [number, number]>(`${select("outgoing")} JOIN fact_relations r ON r.target=f.id
        WHERE r.source=(SELECT id FROM facts WHERE public=?1)
      UNION ALL ${select("incoming")} JOIN fact_relations r ON r.source=f.id
        WHERE r.target=(SELECT id FROM facts WHERE public=?2)
      ORDER BY direction DESC, type, public`).all(fact.id.value, fact.id.value);
    return {
      fact,
      relations: rows.map(({ direction, type, retired, ...row }) => ({ direction, type, fact: { ...toFact(row), retired } })),
    };
  }

  /**
   * Messages around an anchor and the facts they support. Distance counts messages on one branch:
   * `before` ancestors, then up to `after` messages along every continuation, each listed separately.
   */
  context(anchor: string, options: ContextOptions): ContextView {
    const db = this.db;
    let session: SessionId;
    let anchors: EntryId[];
    let anchorFacts: number[] = [];
    if (anchor.startsWith("fact:")) {
      const fact = this.fact(anchor.slice(5));
      session = fact.session;
      anchors = fact.sources;
      anchorFacts = [fact.id.value];
    } else if (anchor.startsWith("message:")) {
      const ref = anchor.slice(8);
      const at = ref.lastIndexOf("@");
      if (at < 1) throw new Error("Use message:ENTRY@SESSION, such as message:0a1b2c3d@desk-lamp.");
      session = this.resolve(ref.slice(at + 1));
      anchors = [this.message(session, EntryId.parse(ref.slice(0, at))).entry];
    } else {
      throw new Error("Start the anchor with fact: or message:, such as fact:4f4 or message:0a1b2c3d@desk-lamp.");
    }
    const tree = db.query<{ id: number; entry: EntryId; parent: EntryId | null }, [string]>(
      "SELECT id,entry,parent FROM messages WHERE session=? ORDER BY id").all(session);
    const parents = new Map(tree.map(m => [m.entry, m.parent]));
    const children = Map.groupBy(tree.filter(m => m.parent !== null), m => m.parent!);
    const omitted = { branches: 0, facts: 0 };
    const threads: ContextThread[] = anchors.map(start => {
      const before: EntryId[] = [];
      for (let parent = parents.get(start) ?? null; parent && before.length < options.before; parent = parents.get(parent) ?? null) {
        before.unshift(parent);
      }
      const branches: EntryId[][] = [];
      let dropped = 0;
      const walk = (entry: EntryId, path: EntryId[]) => {
        const next = [...path, entry];
        const kids = children.get(entry) ?? [];
        if (next.length >= options.after || !kids.length) {
          if (branches.length < BRANCH_LIMIT) branches.push(next);
          else dropped++;
          return;
        }
        for (const kid of kids) walk(kid.entry, next);
      };
      if (options.after > 0) for (const kid of children.get(start) ?? []) walk(kid.entry, []);
      omitted.branches += dropped;
      return { anchor: start, before, branches, omitted_branches: dropped };
    });
    const included = new Set(threads.flatMap(t => [...t.before, t.anchor, ...t.branches.flat()]));
    const keys = JSON.stringify(tree.filter(m => included.has(m.entry)).map(m => m.id));
    const info = db.query<ContextView["session"], [string]>("SELECT id,slug,title,project FROM sessions WHERE id=?").get(session)!;
    const view: ContextView = { anchor, session: info, anchors, threads, omitted };
    const anchorSet = new Set<string>(anchors);
    if (options.include !== "facts") {
      view.messages = db.query<MessageRow, [string, string]>(`SELECT ${messageColumns("m.body")}
        WHERE m.session=? AND m.id IN (SELECT value FROM json_each(?)) ORDER BY m.id`).all(session, keys)
        .map(row => ({ ...toMessage(row), anchor: anchorSet.has(row.entry) }));
    }
    if (options.include === "messages") return view;

    type Row = FactRow & { key: number; retired: number | null };
    const select = `SELECT ${factColumns("f.id key,f.retired,")}`;
    // Find anchor facts and both directions of their links before limiting unrelated neighbors.
    const centers = anchorFacts.length ? anchorFacts : db.query<{ public: number }, [string, string]>(`SELECT f.public
      FROM messages m JOIN fact_sources fs ON m.id=fs.message JOIN facts f ON f.id=fs.fact
      WHERE m.session=? AND m.entry=? AND f.retired IS NULL`).all(session, anchors[0]).map(f => f.public);
    const edges = this.relationsOf(centers.map(FactId.of));
    const required = new Set([...centers, ...edges.flatMap(e => [e.from.value, e.to.value])]);
    const nearby = db.query<{ public: number }, [string]>(`SELECT f.public FROM facts f WHERE f.retired IS NULL AND f.id IN
      (SELECT fs.fact FROM fact_sources fs WHERE fs.message IN (SELECT value FROM json_each(?))) ORDER BY f.timestamp, f.public`)
      .all(keys);
    const selected = new Set(required);
    const listed = new Set<number>();
    for (const { public: id } of nearby) {
      if (selected.size >= FACT_LIMIT && !required.has(id)) { omitted.facts++; continue; }
      selected.add(id);
      listed.add(id);
    }
    view.facts = db.query<Row, [string]>(`${select} WHERE f.public IN (SELECT value FROM json_each(?)) ORDER BY f.timestamp,f.public`)
      .all(JSON.stringify([...selected])).map(({ key: _, retired, ...row }) => {
        const fact = toFact(row);
        return { ...fact, retired, anchor: anchorFacts.includes(fact.id.value),
          cites_anchor: fact.session === session && fact.sources.some(e => anchorSet.has(e)), nearby: listed.has(fact.id.value) };
      });
    view.relations = edges;
    return view;
  }

  /** What the archive holds, so that an empty search can be told apart from missing data. */
  coverage(by?: "month" | "project"): Coverage {
    const db = this.db;
    const totals = db.query<Omit<Coverage, "extraction" | "groups">, []>(`SELECT
      (SELECT min(timestamp) FROM messages) earliest, (SELECT max(timestamp) FROM messages) latest,
      (SELECT count(*) FROM sessions) sessions, (SELECT count(*) FROM messages) messages,
      (SELECT count(*) FROM facts WHERE retired IS NULL) facts`).get()!;
    const extraction = Object.fromEntries(extractionStatuses.map(status => [status, 0])) as Record<ExtractionStatus, number>;
    for (const row of db.query<{ status: ExtractionStatus; n: number }, []>(
      `SELECT ${extractionState} status,count(*) n FROM sessions GROUP BY 1`).all()) extraction[row.status] = row.n;
    const coverage: Coverage = { ...totals, extraction };
    if (!by) return coverage;
    const key = by === "month" ? "strftime('%Y-%m',m.timestamp/1000,'unixepoch','localtime')" : "s.project";
    const factKey = by === "month" ? "strftime('%Y-%m',f.timestamp/1000,'unixepoch','localtime')" : "s.project";
    const groups = db.query<Omit<CoverageGroup, "facts">, []>(`SELECT ${key} key,count(DISTINCT m.session) sessions,count(*) messages,
        min(m.timestamp) earliest,max(m.timestamp) latest,
        count(DISTINCT CASE WHEN (${extractionState})='complete' THEN m.session END) extracted
      FROM messages m JOIN sessions s ON s.id=m.session GROUP BY 1 ORDER BY 1`).all();
    const facts = new Map(db.query<{ key: string; n: number }, []>(`SELECT ${factKey} key,count(*) n FROM facts f
      JOIN sessions s ON s.id=f.session WHERE f.retired IS NULL GROUP BY 1`).all().map(r => [r.key, r.n]));
    coverage.groups = groups.map(g => ({ ...g, facts: facts.get(g.key) ?? 0 }));
    return coverage;
  }

  /** One archived message with its full text. */
  message(session: SessionId, entry: EntryId): ArchivedMessage & { session: SessionId } {
    const row = this.db.query<MessageRow, [string, string]>(`SELECT ${messageColumns("m.body")} WHERE m.session=? AND m.entry=?`).get(session, entry);
    if (!row) throw new Error(`Message ${entry} is not in session ${session}`);
    return { ...toMessage(row), session };
  }

  show(session: SessionId, tree: boolean, leaf?: EntryId): SessionView {
    type Info = Omit<SessionView, "extraction_models" | "tags" | "messages"> & { extraction_models: string | null };
    // resolve() returned this ID, so the session row exists.
    const info = this.db.query<Info, [string]>(`SELECT id,slug,title,project,created,modified,archived,lineage,leaf,summary,
      ${extractionState} extraction_status,extraction_version,extraction_models FROM sessions WHERE id=?`).get(session)!;
    const rows = this.db.query<MessageRow, [string]>(`SELECT ${messageColumns(tree ? "substr(m.body,1,96)" : "m.body")}
      WHERE m.session=? ORDER BY m.id`).all(session);
    let selected = rows;
    if (leaf) {
      const index = new Map(rows.map(m => [m.entry, m]));
      selected = [];
      let cursor: EntryId | null = leaf;
      while (cursor) {
        const m = index.get(cursor);
        if (!m || selected.length >= rows.length) throw new Error("Unknown or invalid branch");
        selected.push(m);
        cursor = m.parent;
      }
      selected.reverse();
    }
    return { ...info, extraction_models: JSON.parse(info.extraction_models ?? "[]"),
      tags: this.db.query<{ tag: string }, [string]>("SELECT tag FROM session_tags WHERE session=?").all(session).map(r => r.tag),
      messages: selected.map(toMessage) };
  }
}

/**
 * SQL for a session slug pattern. `*` matches any text. Without `*`, the pattern is a prefix of the slug
 * or the OMP ID. Prefix, suffix and whole-word parts narrow the search through indexes first.
 */
function slugPattern(where: Where, text: string) {
  const pattern = text.toLowerCase();
  if (!/^[a-z0-9*-]+$/.test(pattern)) throw new Error("Use lowercase letters, digits, hyphens and * in --id patterns.");
  if (!pattern.includes("*")) return where.add("(s.slug GLOB ?||'*' OR s.id GLOB ?||'*')", pattern, pattern);
  const parts = pattern.split("*");
  const suffix = parts.at(-1)!;
  where.add("s.slug GLOB ?", pattern);
  if (suffix) where.add("s.slug_reversed GLOB ?||'*'", reverse(suffix));
  for (const word of parts.slice(1, -1).flatMap(part => part.split("-")).filter(Boolean)) {
    where.add("EXISTS(SELECT 1 FROM session_slug_words w WHERE w.session=s.id AND w.word GLOB ?||'*')", word);
  }
  return where;
}

export { EntryId, SessionId };
