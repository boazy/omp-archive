import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readdirSync, renameSync, rmSync, statfsSync, statSync, writeSync } from "node:fs";
import { join } from "node:path";
import { paths, type Precision, type Settings } from "./config";
import { configuredProfile, type Embedder } from "./embed-client";
import { PROJECTION_VERSION, profileHash } from "./embed-model";
import { errorMessage } from "./errors";
import type { Store } from "./store";
import { canDerive, type Documents, encodeGeneration, InvalidIndex, RowBuilder, VectorFile } from "./vectors";

/**
 * The semantic index: derived, disposable and separate from the archive and the judgment cache.
 * `index.sqlite` is the catalog: generations, which documents each holds and with which text hash,
 * resumable fresh vectors, failures, reader leases and cached query vectors. It never stores
 * document text. Vectors live in immutable generation files that are written once, verified and
 * published atomically. Only one writer runs at a time; readers keep a lease on the generation they
 * map, so pruning never removes a file in use.
 */

const CATALOG_FORMAT = 1;
const QUERY_CACHE_ENTRIES = 2000;

export type Kind = "fact" | "session";

export function indexDir() {
  return join(paths().cacheDir, "embeddings");
}

/** Hash of the exact text a document is embedded from. Equal text shares one vector within a profile. */
export function textHash(text: string) {
  return createHash("sha256").update(`${PROJECTION_VERSION}\0${text}`).digest("hex").slice(0, 32);
}

const catalogSchema = `
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS generations (
  id INTEGER PRIMARY KEY, file TEXT NOT NULL, profile TEXT NOT NULL, precision TEXT NOT NULL, archive TEXT NOT NULL,
  rows INTEGER NOT NULL, facts INTEGER NOT NULL, sessions INTEGER NOT NULL, bytes INTEGER NOT NULL, checksum TEXT NOT NULL,
  created INTEGER NOT NULL, state TEXT NOT NULL CHECK(state IN ('active','retired'))
);
CREATE TABLE IF NOT EXISTS documents (
  generation INTEGER NOT NULL REFERENCES generations(id) ON DELETE CASCADE, kind TEXT NOT NULL, entity TEXT NOT NULL,
  chunk INTEGER NOT NULL, text_hash TEXT NOT NULL, row INTEGER NOT NULL, PRIMARY KEY(generation,kind,entity,chunk)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pending (
  profile TEXT NOT NULL, text_hash TEXT NOT NULL, chunks INTEGER NOT NULL, vectors BLOB NOT NULL, created INTEGER NOT NULL,
  PRIMARY KEY(profile,text_hash)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS failures (
  profile TEXT NOT NULL, text_hash TEXT NOT NULL, kind TEXT NOT NULL, entity TEXT NOT NULL, error TEXT NOT NULL, at INTEGER NOT NULL,
  PRIMARY KEY(profile,text_hash)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS readers (token TEXT PRIMARY KEY, pid INTEGER NOT NULL, generation INTEGER NOT NULL, since INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS queries (key TEXT PRIMARY KEY, vector BLOB NOT NULL, created INTEGER NOT NULL, used INTEGER NOT NULL) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS queries_used ON queries(used);`;

export interface GenerationRow {
  id: number;
  file: string;
  profile: string;
  precision: Precision;
  archive: string;
  rows: number;
  facts: number;
  sessions: number;
  bytes: number;
  checksum: string;
  created: number;
  state: "active" | "retired";
}

/** The catalog database. Opening it read-only never creates or changes anything. */
export class Catalog {
  readonly db: Database;

  private constructor(db: Database) { this.db = db; }

  static open(readonly = false): Catalog | undefined {
    const dir = indexDir();
    const file = join(dir, "index.sqlite");
    if (readonly && !existsSync(file)) return undefined;
    if (!readonly) mkdirSync(dir, { recursive: true, mode: 0o700 });
    const mask = process.umask(0o077);
    let db: Database;
    try { db = new Database(file, { readonly, create: !readonly, strict: true }); } finally { process.umask(mask); }
    try {
      db.exec("PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON");
      const { user_version: version } = db.query<{ user_version: number }, []>("PRAGMA user_version").get()!;
      if (readonly) {
        if (version !== CATALOG_FORMAT) { db.close(); return undefined; }
      } else if (version !== CATALOG_FORMAT) {
        // Derived data in another format is discarded, never converted. Orphaned files are removed by the next writer.
        db.transaction(() => {
          for (const { name } of db.query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table'").all()) db.run(`DROP TABLE "${name}"`);
        }).immediate();
        // Checkpointed vectors come and go; incremental vacuum gives their pages back after each publish.
        db.exec("PRAGMA auto_vacuum=INCREMENTAL; VACUUM; PRAGMA journal_mode=WAL");
        db.transaction(() => {
          db.exec(catalogSchema);
          db.exec(`PRAGMA user_version=${CATALOG_FORMAT}`);
        }).immediate();
      }
    } catch (error) {
      db.close();
      throw error;
    }
    return new Catalog(db);
  }

  active(): GenerationRow | null {
    return this.db.query<GenerationRow, []>("SELECT * FROM generations WHERE state='active'").get();
  }

  generations(): GenerationRow[] {
    return this.db.query<GenerationRow, []>("SELECT * FROM generations ORDER BY id").all();
  }

  /** Text hashes per entity of one generation, chunks in order. */
  hashes(generation: number, kind: Kind, entities?: string[]): Map<string, string> {
    const filter = entities ? "AND entity IN (SELECT value FROM json_each(?3))" : "";
    const rows = this.db.query<{ entity: string; text_hash: string }, (string | number)[]>(
      `SELECT entity,text_hash FROM documents WHERE generation=?1 AND kind=?2 AND chunk=0 ${filter}`)
      .all(generation, kind, ...entities ? [JSON.stringify(entities)] : []);
    return new Map(rows.map(r => [r.entity, r.text_hash]));
  }

  queryVector(key: string, maxAgeDays: number, now = Date.now()): Float32Array | undefined {
    try {
      const row = this.db.query<{ vector: Uint8Array }, [number, string, number]>(
        "UPDATE queries SET used=? WHERE key=? AND used>=? RETURNING vector").get(now, key, now - maxAgeDays * 86_400_000);
      return row ? new Float32Array(row.vector.slice().buffer) : undefined;
    } catch { return undefined; }
  }

  putQueryVector(key: string, vector: Float32Array, now = Date.now()) {
    try {
      this.db.run("INSERT OR REPLACE INTO queries VALUES(?,?,?,?)", [key, new Uint8Array(vector.buffer, vector.byteOffset, vector.byteLength), now, now]);
      this.db.run(`DELETE FROM queries WHERE key IN (SELECT key FROM queries ORDER BY used DESC LIMIT -1 OFFSET ${QUERY_CACHE_ENTRIES})`);
    } catch { /* a busy or read-only catalog only loses the cache entry */ }
  }

  close() { this.db.close(); }
}

function alive(pid: number) {
  if (pid === process.pid) return true;
  try { process.kill(pid, 0); return true; } catch (error) { return (error as NodeJS.ErrnoException).code === "EPERM"; }
}

/** A mapped generation for searching. Holds a lease until closed. */
export interface SemanticReader {
  readonly file: VectorFile;
  readonly generation: number;
  readonly precision: Precision;
  readonly profileHash: string;
  /** Text hash of each entity's indexed text; used to reject rows whose source changed since the sync. */
  hashes(kind: Kind, entities: string[]): Map<string, string>;
  /** Cached query vector, if any. */
  cachedQuery(key: string, maxAgeDays: number): Float32Array | undefined;
  cacheQuery(key: string, vector: Float32Array): void;
  close(): void;
}

export class IndexUnavailable extends Error {}

/**
 * Opens the active generation for an archive and profile. Throws IndexUnavailable with an actionable
 * message when there is no usable index; never builds one.
 */
export function openReader(settings: Settings, archive: string | null): SemanticReader {
  const catalog = Catalog.open(true);
  if (!catalog) throw new IndexUnavailable("There is no semantic index yet. Run 'ompa embedding sync' to build it.");
  try {
    const expected = profileHash(configuredProfile(settings));
    for (let attempt = 0; ; attempt++) {
      const active = catalog.active();
      if (!active) throw new IndexUnavailable("There is no semantic index yet. Run 'ompa embedding sync' to build it.");
      if (active.profile !== expected) {
        throw new IndexUnavailable("The semantic index was built with a different model or settings. Run 'ompa embedding rebuild'.");
      }
      if (active.archive !== archive) {
        throw new IndexUnavailable("The semantic index belongs to a different archive. Run 'ompa embedding rebuild'.");
      }
      const token = `${process.pid}-${crypto.randomUUID()}`;
      let leased = false;
      try {
        // A read-only catalog cannot record a lease; the writer keeps the previous generation for such readers.
        const lease = new Database(join(indexDir(), "index.sqlite"), { strict: true });
        try {
          lease.exec("PRAGMA busy_timeout=2000");
          lease.run("INSERT INTO readers VALUES(?,?,?,?)", [token, process.pid, active.id, Date.now()]);
          leased = true;
        } finally { lease.close(); }
      } catch { /* searching still works without a lease */ }
      const release = () => {
        if (!leased) return;
        try {
          const lease = new Database(join(indexDir(), "index.sqlite"), { strict: true });
          try { lease.exec("PRAGMA busy_timeout=2000"); lease.run("DELETE FROM readers WHERE token=?", [token]); } finally { lease.close(); }
        } catch { /* a stale lease is ignored once this process exits */ }
      };
      const path = join(indexDir(), active.file);
      if (!existsSync(path)) {
        release();
        // The writer may have just published and pruned; look at the catalog once more.
        if (attempt === 0) continue;
        throw new IndexUnavailable("The semantic index file is missing. Run 'ompa embedding rebuild'.");
      }
      let file: VectorFile;
      try {
        file = VectorFile.open(path);
      } catch (error) {
        release();
        throw new IndexUnavailable(`The semantic index cannot be read: ${errorMessage(error)}. Run 'ompa embedding verify', then 'ompa embedding rebuild'.`);
      }
      const h = file.header;
      if (h.generation !== active.id || h.profileHash !== active.profile || h.archive !== active.archive || h.rows !== active.rows) {
        file.close();
        release();
        throw new IndexUnavailable("The semantic index file does not match its catalog. Run 'ompa embedding rebuild'.");
      }
      return {
        file, generation: active.id, precision: h.precision, profileHash: active.profile,
        hashes: (kind, entities) => catalog.hashes(active.id, kind, entities),
        // The query cache records each use, so it needs a writable connection; it is best effort.
        cachedQuery: (key, days) => {
          try {
            const writable = Catalog.open(false);
            try { return writable?.queryVector(key, days); } finally { writable?.close(); }
          } catch { return undefined; }
        },
        cacheQuery: (key, vector) => {
          try {
            const writable = Catalog.open(false);
            try { writable?.putQueryVector(key, vector); } finally { writable?.close(); }
          } catch { /* ignore */ }
        },
        close: () => { file.close(); release(); catalog.close(); },
      };
    }
  } catch (error) {
    catalog.close();
    throw error;
  }
}

interface Doc {
  kind: Kind;
  entity: string;
  hash: string;
  text: string;
}

/** Documents the archive currently holds, by the configured kinds. */
export function currentDocuments(store: Store, settings: Settings): Doc[] {
  const docs: Doc[] = [];
  if (settings.embedding.index.facts) for (const f of store.factTexts()) docs.push({ kind: "fact", entity: String(f.key), hash: textHash(f.text), text: f.text });
  if (settings.embedding.index.sessions) for (const s of store.sessionTexts()) docs.push({ kind: "session", entity: s.key, hash: textHash(s.text), text: s.text });
  return docs;
}

export interface SyncPlan {
  archive: string | null;
  profile: string;
  precision: Precision;
  documents: { facts: number; sessions: number };
  /** Unique texts reused from the current generation or an interrupted sync. */
  reused: number;
  /** Unique texts that need local inference. */
  embed: number;
  /** Documents in the current generation that are gone or changed. */
  removed: number;
  /** Texts that failed before; retried by this run. */
  failedBefore: number;
  upToDate: boolean;
}

export interface SyncResult extends SyncPlan {
  dryRun: boolean;
  generation: number | null;
  embedded: number;
  failed: number;
  bytes: number;
  elapsedMs: number;
  modelLoadMs: number | null;
}

export interface SyncOptions {
  dryRun?: boolean;
  /** Build a new generation even if nothing changed, at this precision. */
  rebuild?: { precision: Precision };
  progress?: (line: string) => void;
  /** Starts the embedder; injected for tests. */
  open: () => Promise<Embedder>;
}

/** The single writer. The lock is an exclusive SQLite lock, which the OS releases if the process dies. */
function acquireWriter() {
  mkdirSync(indexDir(), { recursive: true, mode: 0o700 });
  const mask = process.umask(0o077);
  let db: Database;
  try { db = new Database(join(indexDir(), "writer.lock"), { create: true }); } finally { process.umask(mask); }
  try {
    db.exec("PRAGMA busy_timeout=0");
    db.exec("BEGIN EXCLUSIVE");
  } catch {
    db.close();
    throw new Error("Another embedding sync, rebuild or cleanup is running. Try again when it finishes.");
  }
  return { release: () => db.close() };
}

/** Removes scratch files and generation files the catalog does not list. Call only as the writer. */
function removeOrphans(catalog: Catalog) {
  const known = new Set(catalog.generations().map(g => g.file));
  let removed = 0;
  for (const entry of readdirSync(indexDir())) {
    if (entry.includes(".tmp-") || (entry.startsWith("gen-") && entry.endsWith(".vec") && !known.has(entry))) {
      try { rmSync(join(indexDir(), entry), { force: true }); removed++; } catch { /* in use on Windows; next time */ }
    }
  }
  return removed;
}

/**
 * Deletes retired generations no live reader holds. `keep` retired generations stay for readers that
 * could not record a lease.
 */
function pruneGenerations(catalog: Catalog, keep: number) {
  const db = catalog.db;
  for (const r of db.query<{ token: string; pid: number }, []>("SELECT token,pid FROM readers").all()) {
    if (!alive(r.pid)) db.run("DELETE FROM readers WHERE token=?", [r.token]);
  }
  const held = new Set(db.query<{ generation: number }, []>("SELECT DISTINCT generation FROM readers").all().map(r => r.generation));
  const retired = catalog.generations().filter(g => g.state === "retired").reverse();
  let removed = 0;
  for (const g of retired.slice(keep)) {
    if (held.has(g.id)) continue;
    try { rmSync(join(indexDir(), g.file), { force: true }); } catch { continue; }
    db.run("DELETE FROM generations WHERE id=?", [g.id]);
    removed++;
  }
  return removed;
}

/** `exclude` leaves out texts that failed in this run, so an unchanged rest is recognized as up to date. */
function plan(store: Store, settings: Settings, catalog: Catalog | undefined, rebuild?: { precision: Precision }, exclude?: Set<string>) {
  const profile = profileHash(configuredProfile(settings));
  const archive = store.identity();
  const docs = currentDocuments(store, settings).filter(d => !exclude?.has(d.hash));
  const active = catalog?.active() ?? null;
  const base = active && active.profile === profile && active.archive === archive && intact(active) ? active : null;
  // A sync keeps the current precision; only a rebuild changes it.
  const precision = rebuild?.precision ?? base?.precision ?? settings.embedding.index.precision;
  const baseHashes = new Map<string, number>();
  if (base && canDerive(base.precision, precision)) {
    for (const r of catalog!.db.query<{ text_hash: string; n: number }, [number]>(
      "SELECT text_hash,count(*) n FROM documents WHERE generation=? GROUP BY text_hash").all(base.id)) baseHashes.set(r.text_hash, r.n);
  }
  const pendingHashes = new Set(catalog?.db.query<{ text_hash: string }, [string]>("SELECT text_hash FROM pending WHERE profile=?").all(profile).map(r => r.text_hash));
  const failedHashes = new Set(catalog?.db.query<{ text_hash: string }, [string]>("SELECT text_hash FROM failures WHERE profile=?").all(profile).map(r => r.text_hash));
  const unique = new Map<string, Doc>();
  for (const d of docs) if (!unique.has(d.hash)) unique.set(d.hash, d);
  const missing = [...unique.values()].filter(d => !baseHashes.has(d.hash) && !pendingHashes.has(d.hash));
  let removed = 0;
  let same = !!base && base.precision === precision;
  if (base) {
    const current = new Map(docs.map(d => [`${d.kind}\0${d.entity}`, d.hash]));
    const old = catalog!.db.query<{ kind: string; entity: string; text_hash: string }, [number]>(
      "SELECT kind,entity,text_hash FROM documents WHERE generation=? AND chunk=0").all(base.id);
    for (const o of old) if (current.get(`${o.kind}\0${o.entity}`) !== o.text_hash) removed++;
    if (removed || old.length !== docs.length) same = false;
  }
  const result: SyncPlan = {
    archive, profile, precision,
    documents: { facts: docs.filter(d => d.kind === "fact").length, sessions: docs.filter(d => d.kind === "session").length },
    reused: unique.size - missing.length, embed: missing.length, removed,
    failedBefore: missing.filter(d => failedHashes.has(d.hash)).length,
    upToDate: same && !missing.length && !rebuild,
  };
  return { plan: result, docs, missing, base };
}

/** Whether a generation's file exists and matches its checksum, so its rows can be reused. */
function intact(g: GenerationRow) {
  const path = join(indexDir(), g.file);
  try {
    const file = VectorFile.open(path, "buffered");
    try { return file.header.checksum === g.checksum && file.verifyChecksum(path); } finally { file.close(); }
  } catch { return false; }
}

/** Plans without inference or writes. */
export function planSync(store: Store, settings: Settings, rebuild?: { precision: Precision }): SyncPlan {
  const catalog = Catalog.open(true);
  try { return plan(store, settings, catalog, rebuild).plan; } finally { catalog?.close(); }
}

/**
 * Brings the index up to date with the archive. Fresh vectors are checkpointed after every batch, so
 * an interrupted run resumes without repeating inference. The archive is read again after inference
 * and anything that changed meanwhile is embedded before publishing. A failure never replaces the
 * active generation with a partial one: documents that failed stay out, and keyword search still
 * finds them.
 */
export async function syncIndex(store: Store, settings: Settings, options: SyncOptions): Promise<SyncResult> {
  const started = performance.now();
  if (options.dryRun) {
    const p = planSync(store, settings, options.rebuild);
    return { ...p, dryRun: true, generation: null, embedded: 0, failed: 0, bytes: 0, elapsedMs: Math.round(performance.now() - started), modelLoadMs: null };
  }
  const writer = acquireWriter();
  const catalog = Catalog.open(false)!;
  let embedder: Embedder | undefined;
  try {
    removeOrphans(catalog);
    let { plan: p, docs, missing, base } = plan(store, settings, catalog, options.rebuild);
    const result: SyncResult = { ...p, dryRun: false, generation: base?.id ?? null, embedded: 0, failed: 0, bytes: base?.bytes ?? 0, elapsedMs: 0, modelLoadMs: null };
    if (!p.archive) {
      result.elapsedMs = Math.round(performance.now() - started);
      return result;
    }
    const failedNow = new Set<string>();
    // A worker that cannot start says nothing about any document: stop, keeping what was checkpointed.
    const start = async () => {
      try {
        const opened = await options.open();
        result.modelLoadMs ??= Math.round(opened.loadMs);
        return opened;
      } catch (error) {
        throw new SyncStopped(`The embedding model could not start: ${errorMessage(error)}`);
      }
    };
    const putPending = catalog.db.query("INSERT OR REPLACE INTO pending VALUES(?,?,?,?,?)");
    const putFailure = catalog.db.query("INSERT OR REPLACE INTO failures VALUES(?,?,?,?,?,?)");
    const clearFailure = catalog.db.query("DELETE FROM failures WHERE profile=? AND text_hash=?");
    const dims = configuredProfile(settings).dimensions;
    // Reconcile with changes made while inference ran, a bounded number of times.
    for (let round = 0; round < 3 && missing.some(d => !failedNow.has(d.hash)); round++) {
      const todo = missing.filter(d => !failedNow.has(d.hash));
      const batch = settings.embedding.index.batchSize;
      for (let from = 0; from < todo.length; from += batch) {
        const slice = todo.slice(from, from + batch);
        const save = (items: Doc[], vectors: Float32Array[]) => catalog.db.transaction(() => {
          items.forEach((d, i) => {
            putPending.run(p.profile, d.hash, vectors[i].length / dims, new Uint8Array(vectors[i].buffer, vectors[i].byteOffset, vectors[i].byteLength), Date.now());
            clearFailure.run(p.profile, d.hash);
          });
        })();
        try {
          const worker = embedder ??= await start();
          save(slice, await worker.embed("passage", slice.map(d => d.text)));
          result.embedded += slice.length;
        } catch (error) {
          if (error instanceof SyncStopped) throw error;
          if (embedderDead(error)) { await embedder?.close(); embedder = undefined; }
          // Find the culprit one document at a time, on a fresh worker whenever the last one died.
          for (const d of slice) {
            try {
              const worker = embedder ??= await start();
              save([d], await worker.embed("passage", [d.text]));
              result.embedded++;
            } catch (itemError) {
              if (itemError instanceof SyncStopped) throw itemError;
              if (embedderDead(itemError)) { await embedder?.close(); embedder = undefined; }
              failedNow.add(d.hash);
              putFailure.run(p.profile, d.hash, d.kind, d.entity, errorMessage(itemError).split("\n")[0].slice(0, 300), Date.now());
            }
          }
        }
        options.progress?.(`Embedded ${result.embedded} of ${todo.length} texts`);
      }
      ({ plan: p, docs, missing, base } = plan(store, settings, catalog, options.rebuild));
    }
    result.failed = failedNow.size;
    ({ plan: p, docs, base } = plan(store, settings, catalog, options.rebuild, failedNow));
    Object.assign(result, { documents: p.documents, removed: p.removed, upToDate: p.upToDate });
    if (p.upToDate) {
      result.elapsedMs = Math.round(performance.now() - started);
      return result;
    }
    const generation = publish(catalog, p, docs, base, dims);
    result.generation = generation.id;
    result.bytes = generation.bytes;
    // Keep the previous generation for readers that could not record a lease; drop older ones.
    pruneGenerations(catalog, 1);
    catalog.db.exec("PRAGMA incremental_vacuum");
    result.elapsedMs = Math.round(performance.now() - started);
    return result;
  } finally {
    await embedder?.close();
    catalog.close();
    writer.release();
  }
}

class SyncStopped extends Error {}

function embedderDead(error: unknown) {
  return error instanceof Error && /stopped unexpectedly|did not (load|answer)|invalid reply|is closed/.test(error.message);
}

/** Writes, verifies and atomically publishes a new generation. */
function publish(catalog: Catalog, p: SyncPlan, docs: Doc[], base: GenerationRow | null, dims: number): GenerationRow {
  const db = catalog.db;
  const rows = new RowBuilder(p.precision, dims, Math.max(16, docs.length));
  const rowsOf = new Map<string, number[]>();
  let baseFile: VectorFile | undefined;
  const baseRows = new Map<string, number[]>();
  if (base && canDerive(base.precision, p.precision)) {
    baseFile = VectorFile.open(join(indexDir(), base.file));
    for (const r of db.query<{ text_hash: string; chunk: number; row: number }, [number]>(
      "SELECT DISTINCT text_hash,chunk,row FROM documents WHERE generation=? ORDER BY text_hash,chunk").all(base.id)) {
      const list = baseRows.get(r.text_hash) ?? [];
      list[r.chunk] = r.row;
      baseRows.set(r.text_hash, list);
    }
  }
  const pending = db.query<{ chunks: number; vectors: Uint8Array }, [string, string]>("SELECT chunks,vectors FROM pending WHERE profile=? AND text_hash=?");
  try {
    for (const d of docs) {
      if (rowsOf.has(d.hash)) continue;
      const old = baseRows.get(d.hash);
      if (old) { rowsOf.set(d.hash, old.map(r => rows.copy(baseFile!, r))); continue; }
      const fresh = pending.get(p.profile, d.hash);
      if (!fresh) throw new Error("A vector disappeared during the sync. Run 'ompa embedding sync' again.");
      const all = new Float32Array(fresh.vectors.slice().buffer);
      if (all.length !== fresh.chunks * dims) throw new InvalidIndex("A checkpointed vector has the wrong size");
      rowsOf.set(d.hash, Array.from({ length: fresh.chunks }, (_, c) => rows.add(all.subarray(c * dims, (c + 1) * dims))));
    }
  } finally {
    baseFile?.close();
  }
  const facts = docs.filter(d => d.kind === "fact").sort((a, b) => Number(a.entity) - Number(b.entity));
  const sessions = docs.filter(d => d.kind === "session").sort((a, b) => a.entity < b.entity ? -1 : a.entity > b.entity ? 1 : 0);
  const table = (list: Doc[], key: (d: Doc, i: number) => number) => {
    const keys: number[] = [];
    const out: number[] = [];
    list.forEach((d, i) => { for (const r of rowsOf.get(d.hash)!) { keys.push(key(d, i)); out.push(r); } });
    return [Int32Array.from(keys), Int32Array.from(out)];
  };
  const [factKeys, factRows] = table(facts, d => Number(d.entity));
  const [sessionKeys, sessionRows] = table(sessions, (_, i) => i);
  const documents: Documents = { factKeys, factRows, sessionKeys, sessionRows, sessionIds: sessions.map(s => s.entity) };
  const id = (db.query<{ n: number | null }, []>("SELECT max(id) n FROM generations").get()!.n ?? 0) + 1;
  const created = Date.now();
  const parts = encodeGeneration({ profileHash: p.profile, archive: p.archive!, projection: PROJECTION_VERSION, generation: id, created }, rows, documents);
  const bytes = parts.reduce((n, b) => n + b.byteLength, 0);
  const free = statfsSync(indexDir());
  if (free.bavail * free.bsize < bytes * 1.1 + 16 * 1024 * 1024) {
    throw new Error(`Not enough disk space for the semantic index: it needs about ${Math.ceil(bytes / 1048576)} MiB. The current index is unchanged.`);
  }
  const name = `gen-${String(id).padStart(6, "0")}.vec`;
  const scratch = join(indexDir(), `${name}.tmp-${process.pid}`);
  try {
    const fd = openSync(scratch, "w", 0o600);
    try {
      for (const part of parts) for (let offset = 0; offset < part.byteLength;) offset += writeSync(fd, part, offset);
      fsyncSync(fd);
    } finally { closeSync(fd); }
    // Read back what was written before anything points to it.
    const check = VectorFile.open(scratch, "buffered");
    try {
      if (!check.verifyChecksum(scratch) || check.header.rows !== rows.rows) throw new InvalidIndex("The new semantic index failed verification");
    } finally { check.close(); }
    renameSync(scratch, join(indexDir(), name));
  } finally {
    rmSync(scratch, { force: true });
  }
  const insertDoc = db.query("INSERT INTO documents VALUES(?,?,?,?,?,?)");
  const checksum = VectorFile.open(join(indexDir(), name), "buffered");
  const row: GenerationRow = {
    id, file: name, profile: p.profile, precision: p.precision, archive: p.archive!, rows: rows.rows, facts: facts.length,
    sessions: sessions.length, bytes, checksum: checksum.header.checksum, created, state: "active",
  };
  checksum.close();
  db.transaction(() => {
    db.run("UPDATE generations SET state='retired' WHERE state='active'");
    db.run("INSERT INTO generations VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", [row.id, row.file, row.profile, row.precision, row.archive, row.rows,
      row.facts, row.sessions, row.bytes, row.checksum, row.created, row.state]);
    for (const d of docs) rowsOf.get(d.hash)!.forEach((r, chunk) => insertDoc.run(id, d.kind, d.entity, chunk, d.hash, r));
    // Fresh vectors now live in the generation at its precision.
    db.run("DELETE FROM pending WHERE profile=?", [p.profile]);
    db.run("INSERT OR REPLACE INTO meta VALUES('lastSync',?)", [String(created)]);
  })();
  return row;
}

export interface IndexStatus {
  directory: string;
  exists: boolean;
  generation: GenerationRow | null;
  /** False when the active generation was built for another profile or archive. */
  matches: { profile: boolean; archive: boolean } | null;
  configuredPrecision: Precision;
  coverage: { facts: { indexed: number; total: number }; sessions: { indexed: number; total: number } } | null;
  pending: number;
  failures: { count: number; examples: { kind: string; entity: string; error: string }[] };
  interrupted: number;
  bytes: { active: number; other: number; catalog: number };
  generations: number;
  lastSync: number | null;
}

/** What the index holds compared with the archive. Reads only. */
export function indexStatus(store: Store | undefined, settings: Settings): IndexStatus {
  const directory = indexDir();
  const catalog = Catalog.open(true);
  const status: IndexStatus = {
    directory, exists: !!catalog, generation: null, matches: null, configuredPrecision: settings.embedding.index.precision, coverage: null,
    pending: 0, failures: { count: 0, examples: [] }, interrupted: 0, bytes: { active: 0, other: 0, catalog: 0 }, generations: 0, lastSync: null,
  };
  if (!catalog) return status;
  try {
    const profile = profileHash(configuredProfile(settings));
    const active = catalog.active();
    status.generation = active;
    status.generations = catalog.generations().length;
    status.lastSync = Number(catalog.db.query<{ value: string }, []>("SELECT value FROM meta WHERE key='lastSync'").get()?.value ?? 0) || null;
    for (const entry of existsSync(directory) ? readdirSync(directory) : []) {
      const size = statSync(join(directory, entry)).size;
      if (entry === active?.file) status.bytes.active += size;
      else if (entry.startsWith("index.sqlite")) status.bytes.catalog += size;
      else if (entry !== "writer.lock") status.bytes.other += size;
    }
    status.interrupted = catalog.db.query<{ n: number }, [string]>("SELECT count(*) n FROM pending WHERE profile=?").get(profile)!.n;
    const failures = catalog.db.query<{ kind: string; entity: string; error: string }, [string]>(
      "SELECT kind,entity,error FROM failures WHERE profile=? ORDER BY at DESC").all(profile);
    status.failures = { count: failures.length, examples: failures.slice(0, 3) };
    if (store) {
      status.matches = active && { profile: active.profile === profile, archive: active.archive === store.identity() };
      const usable = !!active && active.profile === profile && active.archive === store.identity();
      const docs = currentDocuments(store, settings);
      const indexed = new Map(usable ? catalog.db.query<{ kind: string; entity: string; text_hash: string }, [number]>(
        "SELECT kind,entity,text_hash FROM documents WHERE generation=? AND chunk=0").all(active!.id).map(r => [`${r.kind}\0${r.entity}`, r.text_hash]) : []);
      const count = (kind: Kind) => {
        const list = docs.filter(d => d.kind === kind);
        return { indexed: list.filter(d => indexed.get(`${kind}\0${d.entity}`) === d.hash).length, total: list.length };
      };
      status.coverage = { facts: count("fact"), sessions: count("session") };
      status.pending = status.coverage.facts.total - status.coverage.facts.indexed + status.coverage.sessions.total - status.coverage.sessions.indexed;
    }
    return status;
  } finally {
    catalog.close();
  }
}

/** Checks the catalog, the active file and its agreement with the catalog. Returns problems. */
export function verifyIndex(): { problems: string[]; checked: boolean } {
  const catalog = Catalog.open(true);
  if (!catalog) return { problems: [], checked: false };
  const problems: string[] = [];
  try {
    const integrity = catalog.db.query("PRAGMA integrity_check").values();
    if (integrity.length !== 1 || integrity[0][0] !== "ok") problems.push("The index catalog is damaged");
    const active = catalog.active();
    if (active) {
      const path = join(indexDir(), active.file);
      if (!existsSync(path)) problems.push(`The active index file ${active.file} is missing`);
      else {
        try {
          const file = VectorFile.open(path, "buffered");
          try {
            const h = file.header;
            if (h.rows !== active.rows || h.profileHash !== active.profile || h.archive !== active.archive || h.checksum !== active.checksum) {
              problems.push("The active index file does not match its catalog");
            }
            if (!file.verifyChecksum(path)) problems.push("The active index file is damaged: its checksum does not match");
            const docs = catalog.db.query<{ kind: string; n: number }, [number]>("SELECT kind,count(*) n FROM documents WHERE generation=? GROUP BY kind").all(active.id);
            const count = (kind: string) => docs.find(d => d.kind === kind)?.n ?? 0;
            if (count("fact") !== file.docs.factKeys.length || count("session") !== file.docs.sessionKeys.length) {
              problems.push("The index catalog and file disagree on their documents");
            }
            if (statSync(path).size !== active.bytes) problems.push("The active index file has the wrong size");
          } finally { file.close(); }
        } catch (error) {
          problems.push(errorMessage(error));
        }
      }
    }
  } finally {
    catalog.close();
  }
  return { problems, checked: true };
}

export interface PruneResult {
  generations: number;
  files: number;
  pending: number;
  failures: number;
  queries: number;
}

/**
 * Removes derived data that nothing uses: retired generations no reader holds, orphaned files,
 * checkpoints and failures from other profiles, and old cached queries. Never touches the active
 * generation, models or the archive.
 */
export function pruneIndex(settings: Settings, maxQueryAgeDays: number): PruneResult {
  const result: PruneResult = { generations: 0, files: 0, pending: 0, failures: 0, queries: 0 };
  if (!existsSync(join(indexDir(), "index.sqlite"))) return result;
  const writer = acquireWriter();
  const catalog = Catalog.open(false)!;
  try {
    const profile = profileHash(configuredProfile(settings));
    result.generations = pruneGenerations(catalog, 0);
    result.files = removeOrphans(catalog);
    const db = catalog.db;
    result.pending = db.run("DELETE FROM pending WHERE profile<>?", [profile]).changes;
    result.failures = db.run("DELETE FROM failures WHERE profile<>?", [profile]).changes;
    result.queries = db.run("DELETE FROM queries WHERE used<?", [Date.now() - maxQueryAgeDays * 86_400_000]).changes;
    db.exec("PRAGMA wal_checkpoint(TRUNCATE)");
    return result;
  } finally {
    catalog.close();
    writer.release();
  }
}

/** Deletes the whole semantic index. Models, settings and the archive stay. */
export function clearIndex(): boolean {
  const dir = indexDir();
  if (!existsSync(dir)) return false;
  const writer = acquireWriter();
  try {
    for (const entry of readdirSync(dir)) if (entry !== "writer.lock") rmSync(join(dir, entry), { recursive: true, force: true });
  } finally {
    writer.release();
  }
  rmSync(join(dir, "writer.lock"), { force: true });
  try { if (!readdirSync(dir).length) rmSync(dir, { recursive: true, force: true }); } catch { /* ignore */ }
  return true;
}
