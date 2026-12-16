import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readdirSync, renameSync, rmdirSync, rmSync, statfsSync, statSync, writeSync } from "node:fs";
import { join } from "node:path";
import { paths, type Precision, precisions, type Settings } from "./config";
import { configuredProfile, type Embedder } from "./embed-client";
import { PROJECTION_VERSION, profileHash } from "./embed-model";
import { errorMessage } from "./errors";
import type { Store } from "./store";
import { canDerive, type Documents, encodeGeneration, InvalidIndex, RowBuilder, VectorFile } from "./vectors";

/**
 * The semantic index: derived, disposable and separate from the archive and the judgment cache.
 * `index.sqlite` is the catalog: generations, which documents each holds and with which text hash,
 * resumable fresh vectors, failures, reader leases and cached query vectors. It never stores
 * document text. Vectors live in immutable generation files that are written once, verified against
 * the catalog and published atomically. Only one writer runs at a time; readers keep a lease on the
 * generation they map, so pruning never removes a file in use. Only files and tables ompa names are
 * ever deleted.
 */

const CATALOG_FORMAT = 2;
const QUERY_CACHE_ENTRIES = 2000;
const CATALOG = "index.sqlite";
const LOCK = "writer.lock";
/** Every table any catalog format created. Nothing else in index.sqlite is ever dropped. */
const CATALOG_TABLES: Record<string, true> = { meta: true, generations: true, documents: true, pending: true, failures: true, readers: true, queries: true };
const GENERATION_FILE = /^gen-\d{6,}\.vec$/;
const SCRATCH_FILE = /^gen-\d{6,}\.vec\.tmp-\d+$/;
const TEXT_HASH = /^[0-9a-f]{32}$/;
const NO_INDEX = "There is no semantic index yet. Run 'ompa embedding sync' to build it.";
const OLD_CATALOG = "The semantic index is empty or in an older format. Run 'ompa embedding sync' to rebuild it.";

export type Kind = "fact" | "session";

export function indexDir() {
  return join(paths().cacheDir, "embeddings");
}

/** Hash of the exact text a document is embedded from. Equal text shares one vector within a profile. */
export function textHash(text: string) {
  return createHash("sha256").update(`${PROJECTION_VERSION}\0${text}`).digest("hex").slice(0, 32);
}

/** The only name a generation's file may have. A catalog row naming anything else is never opened or deleted. */
function generationFile(id: number) {
  return `gen-${String(id).padStart(6, "0")}.vec`;
}

/** Files ompa creates in the index directory. Nothing else there is ever deleted. */
function ownFile(entry: string) {
  return entry === LOCK || entry === `${LOCK}-journal` || entry === CATALOG || ["-wal", "-shm", "-journal"].some(s => entry === CATALOG + s)
    || GENERATION_FILE.test(entry) || SCRATCH_FILE.test(entry);
}

const catalogSchema = `
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS generations (
  id INTEGER PRIMARY KEY, file TEXT NOT NULL, profile TEXT NOT NULL, precision TEXT NOT NULL, archive TEXT NOT NULL,
  rows INTEGER NOT NULL, dimensions INTEGER NOT NULL, facts INTEGER NOT NULL, sessions INTEGER NOT NULL, bytes INTEGER NOT NULL,
  checksum TEXT NOT NULL, created INTEGER NOT NULL, state TEXT NOT NULL CHECK(state IN ('active','retired'))
);
CREATE UNIQUE INDEX IF NOT EXISTS generations_active ON generations(state) WHERE state='active';
CREATE TABLE IF NOT EXISTS documents (
  generation INTEGER NOT NULL REFERENCES generations(id) ON DELETE CASCADE, kind TEXT NOT NULL CHECK(kind IN ('fact','session')),
  entity TEXT NOT NULL, chunk INTEGER NOT NULL, text_hash TEXT NOT NULL, row INTEGER NOT NULL, PRIMARY KEY(generation,kind,entity,chunk)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pending (
  profile TEXT NOT NULL, text_hash TEXT NOT NULL, chunks INTEGER NOT NULL, vectors BLOB NOT NULL, created INTEGER NOT NULL,
  target TEXT NOT NULL CHECK(target IN ('int8','fp16','fp32')),
  PRIMARY KEY(profile,text_hash)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS failures (
  profile TEXT NOT NULL, text_hash TEXT NOT NULL, kind TEXT NOT NULL, entity TEXT NOT NULL, error TEXT NOT NULL, at INTEGER NOT NULL,
  PRIMARY KEY(profile,text_hash)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS readers (
  token TEXT PRIMARY KEY, pid INTEGER NOT NULL, generation INTEGER NOT NULL REFERENCES generations(id), since INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS queries (key TEXT PRIMARY KEY, vector BLOB NOT NULL, created INTEGER NOT NULL, used INTEGER NOT NULL) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS queries_used ON queries(used);`;

export interface GenerationRow {
  id: number;
  file: string;
  profile: string;
  precision: Precision;
  archive: string;
  rows: number;
  dimensions: number;
  facts: number;
  sessions: number;
  bytes: number;
  checksum: string;
  created: number;
  state: "active" | "retired";
}

export class IndexUnavailable extends Error {}

type Access = "read" | "write" | "create" | "clear";

/** The catalog database. */
export class Catalog {
  readonly db: Database;

  private constructor(db: Database) { this.db = db; }

  /**
   * Read-only opening never creates or changes anything and gives undefined when there is no usable
   * catalog. Writable opening creates the catalog or replaces one in an older format; only the writer
   * may do it. Both throw IndexUnavailable for a catalog from a newer ompa or a file that is not one.
   */
  static open(readonly = false): Catalog | undefined {
    return Catalog.connect(readonly ? "read" : "create");
  }

  /** Attach to an existing catalog. Only explicit cleanup may restore missing tables to honor remaining leases. */
  static attach(access: "write" | "clear" = "write"): Catalog | undefined {
    try { return Catalog.connect(access); } catch (error) {
      if (error instanceof IndexUnavailable) throw error;
      return undefined;
    }
  }

  private static connect(access: Access): Catalog | undefined {
    const dir = indexDir();
    const file = join(dir, CATALOG);
    if (access !== "create" && !existsSync(file)) return undefined;
    if (access === "create") mkdirSync(dir, { recursive: true, mode: 0o700 });
    const mask = process.umask(0o077);
    let db: Database;
    try {
      db = new Database(file, access === "read" ? { readonly: true, strict: true } : { readwrite: true, create: access === "create", strict: true });
    } catch (error) {
      if (access === "create") throw error;
      // No write access: readers search without a lease or query cache.
      if (access === "write") return undefined;
      throw new IndexUnavailable(`The semantic index catalog cannot be opened: ${errorMessage(error)}`);
    } finally { process.umask(mask); }
    try {
      db.exec("PRAGMA busy_timeout=5000");
      const { user_version: version } = db.query<{ user_version: number }, []>("PRAGMA user_version").get()!;
      if (version === CATALOG_FORMAT) {
        const tables = db.query<{ name: string }, []>("SELECT name FROM sqlite_schema WHERE type='table'").all();
        const missing = Object.keys(CATALOG_TABLES).filter(name => !tables.some(t => t.name === name));
        if (missing.length) {
          if (access !== "clear") {
            throw new IndexUnavailable(`The semantic index catalog is missing tables: ${missing.join(", ")}. Run 'ompa embedding clear', then 'ompa embedding sync'.`);
          }
          // A missing cache or checkpoint table does not invalidate leases on mapped generations.
          // Recreate only absent tables and indexes so clear can retire those generations normally.
          db.transaction(() => db.exec(catalogSchema)).immediate();
        }
      } else {
        const objects = db.query<{ type: string; name: string; tbl_name: string }, []>(
          "SELECT type,name,tbl_name FROM sqlite_master WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\'").all();
        if (version > CATALOG_FORMAT) {
          throw new IndexUnavailable(`The semantic index was written by a newer version of ompa (catalog format ${version}). Update ompa, or run 'ompa embedding clear' to start over.`);
        }
        if (!objects.every(o => (o.type === "table" || o.type === "index") && Object.hasOwn(CATALOG_TABLES, o.tbl_name))) {
          throw new IndexUnavailable(`${file} is not an ompa semantic index catalog. Move it away, or run 'ompa embedding clear' to delete it.`);
        }
        // Empty or an older format: no usable index until the writer replaces it.
        if (access !== "create") { db.close(); return undefined; }
        // Derived data in an older format is discarded, never converted. Its files become orphans the writer removes.
        db.exec("PRAGMA foreign_keys=OFF");
        db.transaction(() => { for (const o of objects) if (o.type === "table") db.run(`DROP TABLE IF EXISTS "${o.name}"`); }).immediate();
        // Checkpointed vectors come and go; incremental vacuum gives their pages back after each publish.
        db.exec("PRAGMA auto_vacuum=INCREMENTAL; VACUUM; PRAGMA journal_mode=WAL");
        db.transaction(() => {
          db.exec(catalogSchema);
          db.exec(`PRAGMA user_version=${CATALOG_FORMAT}`);
        }).immediate();
      }
      db.exec("PRAGMA foreign_keys=ON");
    } catch (error) {
      db.close();
      if (error instanceof IndexUnavailable) throw error;
      throw new IndexUnavailable(`The semantic index catalog cannot be read: ${errorMessage(error)}. Run 'ompa embedding clear', then 'ompa embedding sync'.`);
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
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  if (pid === process.pid) return true;
  try { process.kill(pid, 0); return true; } catch (error) { return (error as NodeJS.ErrnoException).code === "EPERM"; }
}

/** Drops leases of processes that are gone and returns the generations live readers hold. Call inside a write transaction. */
function heldGenerations(db: Database): Set<number> {
  const held = new Set<number>();
  for (const r of db.query<{ token: string; pid: number; generation: number }, []>("SELECT token,pid,generation FROM readers").all()) {
    if (alive(r.pid)) held.add(r.generation);
    else db.run("DELETE FROM readers WHERE token=?", [r.token]);
  }
  return held;
}

/**
 * Records a lease on a generation that is still active. The check and the insert share one write
 * transaction, and the writer removes a generation's row before its file, so a lease never points
 * at a file being deleted. Null when the generation is no longer active; undefined when no lease can
 * be recorded, such as on a read-only catalog.
 */
function takeLease(catalog: Catalog, generation: number): string | null | undefined {
  const token = `${process.pid}-${crypto.randomUUID()}`;
  try {
    return catalog.db.transaction(() => {
      if (!catalog.db.query("SELECT 1 FROM generations WHERE id=? AND state='active'").get(generation)) return null;
      catalog.db.run("INSERT INTO readers VALUES(?,?,?,?)", [token, process.pid, generation, Date.now()]);
      return token;
    }).immediate();
  } catch { return undefined; }
}

function releaseLease(catalog: Catalog, token: string | null | undefined) {
  if (!token) return;
  try { catalog.db.run("DELETE FROM readers WHERE token=?", [token]); } catch { /* a stale lease is dropped once this process exits */ }
}

class MissingIndexFile extends InvalidIndex {}

/**
 * Opens a generation's file and checks all of it against the catalog: its name, every header field,
 * the configured dimensions, the checksum over the whole file and the document table row by row.
 * Throws InvalidIndex naming the first problem.
 */
function openGeneration(catalog: Catalog, g: GenerationRow, dimensions?: number, mode: "auto" | "buffered" = "buffered"): VectorFile {
  if (g.file !== generationFile(g.id)) throw new InvalidIndex(`The catalog names an unexpected file for index generation ${g.id}`);
  const path = join(indexDir(), g.file);
  const stat = statSync(path, { throwIfNoEntry: false });
  if (!stat?.isFile()) throw new MissingIndexFile(`The index file ${g.file} is missing`);
  if (stat.size !== g.bytes) throw new InvalidIndex(`The index file ${g.file} has the wrong size`);
  let file: VectorFile;
  try { file = VectorFile.open(path, mode); } catch (error) {
    throw error instanceof InvalidIndex ? error : new InvalidIndex(`The index file ${g.file} cannot be read: ${errorMessage(error)}`);
  }
  try {
    const h = file.header;
    if (h.generation !== g.id || h.profileHash !== g.profile || h.archive !== g.archive || h.precision !== g.precision || h.rows !== g.rows
      || h.dimensions !== g.dimensions || h.projection !== PROJECTION_VERSION || h.created !== g.created || h.checksum !== g.checksum) {
      throw new InvalidIndex(`The index file ${g.file} does not match its catalog`);
    }
    if (dimensions !== undefined && h.dimensions !== dimensions) {
      throw new InvalidIndex(`The index file ${g.file} has ${h.dimensions} dimensions; the model has ${dimensions}`);
    }
    if (!file.verifyChecksum(path)) throw new InvalidIndex(`The index file ${g.file} is damaged: its checksum does not match`);
    checkDocuments(catalog, g, file);
    return file;
  } catch (error) {
    file.close();
    throw error;
  }
}

/**
 * The catalog and the file must agree on every document: each (kind, entity, chunk) maps to the same
 * row, every row holds exactly one chunk of one text, equal texts share their rows and every row is
 * used. One query and linear work.
 */
function checkDocuments(catalog: Catalog, g: GenerationRow, file: VectorFile) {
  const bad = (what: string) => new InvalidIndex(`The index catalog and ${g.file} disagree on ${what}`);
  const { factKeys, factRows, sessionKeys, sessionRows, sessionIds } = file.docs;
  // Entity groups in the file; opening it checked that keys ascend and rows lie inside the matrix.
  const factStart = new Map<number, number>();
  for (let i = 0; i < factKeys.length; i++) if (!i || factKeys[i] !== factKeys[i - 1]) factStart.set(factKeys[i], i);
  const sessionStart = new Map<string, number>();
  for (let i = 0; i < sessionKeys.length; i++) {
    if (i && sessionKeys[i] === sessionKeys[i - 1]) continue;
    const id = sessionIds[sessionKeys[i]];
    if (sessionStart.has(id)) throw bad("session IDs");
    sessionStart.set(id, i);
  }
  if (factStart.size !== g.facts || sessionStart.size !== g.sessions || sessionIds.length !== g.sessions) throw bad("the number of documents");
  const groupLength = (keys: Int32Array, start: number) => {
    let end = start + 1;
    while (end < keys.length && keys[end] === keys[start]) end++;
    return end - start;
  };
  const rowHash = new Array<string>(g.rows);
  const rowChunk = new Int32Array(g.rows);
  const chunksOf = new Map<string, number>();
  let facts = 0, sessions = 0, rows = 0, pairs = 0;
  for (const d of catalog.db.query<{ kind: string; entity: string; chunk: number; text_hash: string; row: number }, [number]>(
    "SELECT kind,entity,chunk,text_hash,row FROM documents WHERE generation=?").all(g.id)) {
    let keys: Int32Array, table: Int32Array, start: number | undefined, key: number;
    if (d.kind === "fact") {
      key = Number(d.entity);
      if (String(key) !== d.entity) throw bad("fact keys");
      keys = factKeys; table = factRows; start = factStart.get(key); facts++;
    } else if (d.kind === "session") {
      keys = sessionKeys; table = sessionRows; start = sessionStart.get(d.entity); sessions++;
      key = start === undefined ? -1 : sessionKeys[start];
    } else throw bad("document kinds");
    const at = start === undefined || !Number.isInteger(d.chunk) || d.chunk < 0 ? -1 : start + d.chunk;
    if (at < 0 || at >= keys.length || keys[at] !== key || table[at] !== d.row) throw bad(`the rows of ${d.kind} ${d.entity}`);
    if (!TEXT_HASH.test(d.text_hash)) throw bad("text hashes");
    if (d.chunk === 0) {
      const n = groupLength(keys, start!);
      const known = chunksOf.get(d.text_hash);
      if (known === undefined) { chunksOf.set(d.text_hash, n); pairs += n; } else if (known !== n) throw bad("the chunks of equal texts");
    }
    const owner = rowHash[d.row];
    if (owner === undefined) { rowHash[d.row] = d.text_hash; rowChunk[d.row] = d.chunk; rows++; }
    else if (owner !== d.text_hash || rowChunk[d.row] !== d.chunk) throw bad("which text each row holds");
  }
  if (facts !== factKeys.length || sessions !== sessionKeys.length) throw bad("the document table");
  // Every row holds one (text, chunk) and every (text, chunk) one row.
  if (rows !== g.rows || pairs !== g.rows) throw bad("the rows each text uses");
  // Structural checks alone cannot detect two valid source hashes being exchanged.
  const digest = new Bun.CryptoHasher("sha256");
  for (const hash of rowHash) digest.update(hash);
  if (digest.digest("hex") !== file.header.textDigest) throw bad("the source text hashes");
}

/** What is wrong with a generation, or undefined when its file is exactly what the catalog recorded. */
function generationProblem(catalog: Catalog, g: GenerationRow, dimensions?: number): string | undefined {
  try {
    openGeneration(catalog, g, dimensions).close();
    return undefined;
  } catch (error) { return errorMessage(error); }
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

/**
 * Opens the active generation for an archive and profile, verified against the catalog. Throws
 * IndexUnavailable with an actionable message when there is no usable index; never builds one.
 */
export function openReader(settings: Settings, archive: string | null): SemanticReader {
  // A writable connection records the lease and the query cache; a read-only one still searches.
  const catalog = Catalog.attach() ?? Catalog.open(true);
  if (!catalog) throw new IndexUnavailable(NO_INDEX);
  try {
    const profile = configuredProfile(settings);
    const expected = profileHash(profile);
    for (let attempt = 0; ; attempt++) {
      const active = catalog.active();
      if (!active) throw new IndexUnavailable(NO_INDEX);
      if (active.profile !== expected) {
        throw new IndexUnavailable("The semantic index was built with a different model or settings. Run 'ompa embedding rebuild'.");
      }
      if (active.archive !== archive) {
        throw new IndexUnavailable("The semantic index belongs to a different archive. Run 'ompa embedding rebuild'.");
      }
      const lease = takeLease(catalog, active.id);
      // A writer published meanwhile: look at the catalog again.
      if (lease === null) {
        if (attempt < 3) continue;
        throw new IndexUnavailable("The semantic index kept changing while opening it. Try again.");
      }
      let file: VectorFile;
      try {
        file = openGeneration(catalog, active, profile.dimensions, "auto");
      } catch (error) {
        releaseLease(catalog, lease);
        // Without a lease the writer may have just published and pruned.
        if (error instanceof MissingIndexFile && !lease && attempt < 3) continue;
        if (error instanceof MissingIndexFile) throw new IndexUnavailable(`${error.message}. Run 'ompa embedding rebuild'.`);
        throw new IndexUnavailable(`The semantic index cannot be used: ${errorMessage(error)}. Run 'ompa embedding verify', then 'ompa embedding rebuild'.`);
      }
      let closed = false;
      return {
        file, generation: active.id, precision: active.precision, profileHash: active.profile,
        hashes: (kind, entities) => catalog.hashes(active.id, kind, entities),
        cachedQuery: (key, days) => catalog.queryVector(key, days),
        cacheQuery: (key, vector) => catalog.putQueryVector(key, vector),
        close: () => {
          if (closed) return;
          closed = true;
          try { file.close(); } finally {
            releaseLease(catalog, lease);
            catalog.close();
          }
        },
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
  modelLoadMs: null | number;
}

export interface SyncOptions {
  dryRun?: boolean;
  /** Build a new generation even if nothing changed, at this precision. */
  rebuild?: { precision: Precision };
  progress?: (line: string) => void;
  /** Starts the embedder; injected for tests. */
  open: () => Promise<Embedder>;
}

/**
 * A sync or rebuild that did not publish because documents the current generation covers could not
 * be embedded again. The current generation stays active and the vectors embedded so far are kept.
 */
export class IndexIncomplete extends Error {
  constructor(message: string, readonly result: SyncResult) { super(message); }
}

/**
 * The single writer. The lock is an exclusive SQLite lock, which the OS releases if the process dies.
 * A cleanup deletes the lock file while holding it, so a lock is only valid on the file the path still names.
 */
function acquireWriter() {
  const dir = indexDir();
  const path = join(dir, LOCK);
  for (let attempt = 0; ; attempt++) {
    let db: Database;
    let inode: number;
    const mask = process.umask(0o077);
    try {
      mkdirSync(dir, { recursive: true, mode: 0o700 });
      closeSync(openSync(path, "a", 0o600));
      inode = statSync(path).ino;
      db = new Database(path, { readwrite: true, create: false });
    } catch (error) {
      // A cleanup removed the directory or the lock file in between.
      if (error instanceof Error && "code" in error && error.code === "ENOENT" && attempt < 5) continue;
      throw error;
    } finally { process.umask(mask); }
    try {
      db.exec("PRAGMA busy_timeout=0");
      db.exec("BEGIN EXCLUSIVE");
    } catch (error) {
      db.close();
      if (error instanceof Error && "code" in error && error.code === "SQLITE_BUSY") {
        throw new Error("Another embedding sync, rebuild or cleanup is running. Try again when it finishes.");
      }
      throw error;
    }
    if (statSync(path, { throwIfNoEntry: false })?.ino === inode) return { release: () => db.close() };
    db.close();
    if (attempt >= 5) throw new Error("The semantic index directory keeps changing. Try again.");
  }
}

/** Removes scratch files and generation files the catalog does not list. Call only as the writer. */
function removeOrphans(catalog: Catalog) {
  const known = new Set(catalog.generations().map(g => g.file));
  let removed = 0;
  for (const entry of readdirSync(indexDir())) {
    if (SCRATCH_FILE.test(entry) || (GENERATION_FILE.test(entry) && !known.has(entry))) {
      try { rmSync(join(indexDir(), entry)); removed++; } catch { /* in use on Windows, or not a file; next time */ }
    }
  }
  return removed;
}

/**
 * Deletes retired generations no live reader holds. `keep` retired generations stay for readers that
 * could not record a lease. Catalog rows go first, in the transaction that checks the leases.
 */
function pruneGenerations(catalog: Catalog, keep: number) {
  const db = catalog.db;
  const victims = db.transaction(() => {
    const held = heldGenerations(db);
    const out: GenerationRow[] = [];
    for (const g of catalog.generations().filter(g => g.state === "retired").reverse().slice(keep)) {
      if (held.has(g.id)) continue;
      db.run("DELETE FROM generations WHERE id=?", [g.id]);
      out.push(g);
    }
    return out;
  }).immediate();
  for (const g of victims) {
    // A file that stays behind is an orphan the next writer removes.
    if (g.file === generationFile(g.id)) try { rmSync(join(indexDir(), g.file), { force: true }); } catch { /* next time */ }
  }
  return victims.length;
}

/** Retain resumable work and diagnostics only for texts that still exist. */
function dropStaleWork(db: Database, profile: string, docs: Doc[]) {
  const current = new Set<string>();
  for (const doc of docs) current.add(doc.hash);
  const args = [profile, JSON.stringify([...current])];
  const stale = "WHERE profile=?1 AND text_hash NOT IN (SELECT value FROM json_each(?2))";
  return {
    failures: db.run(`DELETE FROM failures ${stale}`, args).changes,
    pending: db.run(`DELETE FROM pending ${stale}`, args).changes,
  };
}

type Checks = Map<number, string | undefined>;

/** `exclude` leaves out texts that failed in this run, so an unchanged rest is recognized as up to date. */
function plan(store: Store, settings: Settings, catalog: Catalog | undefined, checks: Checks, rebuild?: { precision: Precision }, exclude?: Set<string>) {
  const configured = configuredProfile(settings);
  const profile = profileHash(configured);
  const archive = store.identity();
  const all = currentDocuments(store, settings);
  const docs = exclude?.size ? all.filter(d => !exclude.has(d.hash)) : all;
  const active = catalog?.active() ?? null;
  let base: GenerationRow | null = null;
  if (catalog && active && active.profile === profile && active.archive === archive) {
    if (!checks.has(active.id)) checks.set(active.id, generationProblem(catalog, active, configured.dimensions));
    if (!checks.get(active.id)) base = active;
  }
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
  /** Current documents the base generation covers with their current text but a publish would leave out. */
  let lost = 0;
  let same = !!base && base.precision === precision;
  if (base) {
    const covered = new Map(catalog!.db.query<{ kind: string; entity: string; text_hash: string }, [number]>(
      "SELECT kind,entity,text_hash FROM documents WHERE generation=? AND chunk=0").all(base.id).map(o => [`${o.kind}\0${o.entity}`, o.text_hash]));
    const current = new Map(docs.map(d => [`${d.kind}\0${d.entity}`, d.hash]));
    for (const [key, hash] of covered) if (current.get(key) !== hash) removed++;
    if (removed || covered.size !== docs.length) same = false;
    if (exclude?.size) for (const d of all) if (exclude.has(d.hash) && covered.get(`${d.kind}\0${d.entity}`) === d.hash) lost++;
  }
  const result: SyncPlan = {
    archive, profile, precision,
    documents: { facts: docs.filter(d => d.kind === "fact").length, sessions: docs.filter(d => d.kind === "session").length },
    reused: unique.size - missing.length, embed: missing.length, removed,
    failedBefore: missing.filter(d => failedHashes.has(d.hash)).length,
    upToDate: same && !missing.length && !rebuild,
  };
  return { plan: result, all, docs, missing, base, lost };
}

/** Plans without inference or writes. */
export function planSync(store: Store, settings: Settings, rebuild?: { precision: Precision }): SyncPlan {
  const catalog = Catalog.open(true);
  try { return plan(store, settings, catalog, new Map(), rebuild).plan; } finally { catalog?.close(); }
}

/**
 * Brings the index up to date with the archive. Fresh vectors are checkpointed after every batch, so
 * an interrupted run resumes without repeating inference. The archive is read again after inference
 * and anything that changed meanwhile is embedded before publishing. A failure never replaces the
 * active generation with a partial one: new documents that failed stay out, and keyword search still
 * finds them; when documents the current generation covers fail, as in a precision upgrade, nothing
 * is published and IndexIncomplete is thrown.
 */
export async function syncIndex(store: Store, settings: Settings, options: SyncOptions): Promise<SyncResult> {
  const started = performance.now();
  if (options.dryRun) {
    const p = planSync(store, settings, options.rebuild);
    return { ...p, dryRun: true, generation: null, embedded: 0, failed: 0, bytes: 0, elapsedMs: Math.round(performance.now() - started), modelLoadMs: null };
  }
  store.ensureIdentity();
  const writer = acquireWriter();
  let catalog: Catalog | undefined;
  let embedder: Embedder | undefined;
  try {
    catalog = Catalog.open(false)!;
    const db = catalog.db;
    removeOrphans(catalog);
    const checks: Checks = new Map();
    let { plan: p, docs, missing, base } = plan(store, settings, catalog, checks, options.rebuild);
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
    const putPending = db.query("INSERT OR REPLACE INTO pending VALUES(?,?,?,?,?,?)");
    const putFailure = db.query("INSERT OR REPLACE INTO failures VALUES(?,?,?,?,?,?)");
    const clearFailure = db.query("DELETE FROM failures WHERE profile=? AND text_hash=?");
    const dims = configuredProfile(settings).dimensions;
    // Reconcile with changes made while inference ran, a bounded number of times.
    for (let round = 0; round < 3 && missing.some(d => !failedNow.has(d.hash)); round++) {
      const todo = missing.filter(d => !failedNow.has(d.hash));
      const batch = settings.embedding.index.batchSize;
      for (let from = 0; from < todo.length; from += batch) {
        const slice = todo.slice(from, from + batch);
        const save = (items: Doc[], vectors: Float32Array[]) => db.transaction(() => {
          items.forEach((d, i) => {
            putPending.run(p.profile, d.hash, vectors[i].length / dims, new Uint8Array(vectors[i].buffer, vectors[i].byteOffset, vectors[i].byteLength), Date.now(), p.precision);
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
      ({ plan: p, docs, missing, base } = plan(store, settings, catalog, checks, options.rebuild));
    }
    result.failed = failedNow.size;
    const final = plan(store, settings, catalog, checks, options.rebuild, failedNow);
    ({ plan: p, docs, base } = final);
    dropStaleWork(db, p.profile, final.all);
    Object.assign(result, { documents: p.documents, removed: p.removed, upToDate: p.upToDate });
    if (final.lost) {
      result.elapsedMs = Math.round(performance.now() - started);
      const kept = db.query<{ n: number }, [string]>("SELECT count(*) n FROM pending WHERE profile=?").get(p.profile)!.n;
      const resume = options.rebuild ? `rebuild --precision ${p.precision}` : "sync";
      throw new IndexIncomplete(`Could not embed ${final.lost} previously indexed documents at ${p.precision}. Generation ${base!.id} stays active. `
        + `Run 'ompa embedding ${resume}' to resume with ${kept} saved vectors. Run 'ompa embedding status' for details.`, result);
    }
    if (p.upToDate) {
      result.elapsedMs = Math.round(performance.now() - started);
      return result;
    }
    const generation = publish(catalog, p, docs, base, dims);
    result.generation = generation.id;
    result.bytes = generation.bytes;
    // Keep the previous generation for readers that could not record a lease; drop older ones.
    pruneGenerations(catalog, 1);
    db.exec("PRAGMA incremental_vacuum");
    result.elapsedMs = Math.round(performance.now() - started);
    return result;
  } finally {
    try { await embedder?.close(); } finally {
      catalog?.close();
      writer.release();
    }
  }
}

class SyncStopped extends Error {}

function embedderDead(error: unknown) {
  return error instanceof Error && /stopped unexpectedly|did not (load|answer)|invalid reply|is closed/.test(error.message);
}

/** Writes a new generation, verifies it against the catalog rows that describe it and publishes both atomically. */
function publish(catalog: Catalog, p: SyncPlan, docs: Doc[], base: GenerationRow | null, dims: number): GenerationRow {
  const db = catalog.db;
  const rows = new RowBuilder(p.precision, dims, Math.max(16, docs.length));
  const rowsOf = new Map<string, number[]>();
  let baseFile: VectorFile | undefined;
  const baseRows = new Map<string, number[]>();
  if (base && canDerive(base.precision, p.precision)) {
    // The plan verified the base generation against the catalog.
    baseFile = VectorFile.open(join(indexDir(), generationFile(base.id)));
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
      if (!(fresh.chunks > 0) || all.length !== fresh.chunks * dims) throw new InvalidIndex("A checkpointed vector has the wrong size");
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
  // rowsOf is populated in matrix order, once per distinct text. Hash each fixed-width value once per chunk.
  const digest = new Bun.CryptoHasher("sha256");
  for (const [hash, chunks] of rowsOf) for (let i = 0; i < chunks.length; i++) digest.update(hash);
  const parts = encodeGeneration({ profileHash: p.profile, archive: p.archive!, projection: PROJECTION_VERSION,
    generation: id, created, textDigest: digest.digest("hex") }, rows, documents);
  const bytes = parts.reduce((n, b) => n + b.byteLength, 0);
  const free = statfsSync(indexDir());
  if (free.bavail * free.bsize < bytes * 1.1 + 16 * 1024 * 1024) {
    throw new Error(`Not enough disk space for the semantic index: it needs about ${Math.ceil(bytes / 1048576)} MiB. The current index is unchanged.`);
  }
  const name = generationFile(id);
  const path = join(indexDir(), name);
  const scratch = `${path}.tmp-${process.pid}`;
  let published = false;
  try {
    const fd = openSync(scratch, "w", 0o600);
    try {
      for (const part of parts) for (let offset = 0; offset < part.byteLength;) offset += writeSync(fd, part, offset);
      fsyncSync(fd);
    } finally { closeSync(fd); }
    renameSync(scratch, path);
    const written = VectorFile.open(path, "buffered");
    const checksum = written.header.checksum;
    written.close();
    const row: GenerationRow = {
      id, file: name, profile: p.profile, precision: p.precision, archive: p.archive!, rows: rows.rows, dimensions: dims, facts: facts.length,
      sessions: sessions.length, bytes, checksum, created, state: "active",
    };
    const insertDoc = db.query("INSERT INTO documents(generation,kind,entity,chunk,text_hash,row) VALUES(?,?,?,?,?,?)");
    db.transaction(() => {
      db.run("UPDATE generations SET state='retired' WHERE state='active'");
      db.run(`INSERT INTO generations(id,file,profile,precision,archive,rows,dimensions,facts,sessions,bytes,checksum,created,state)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)`, [row.id, row.file, row.profile, row.precision, row.archive, row.rows, row.dimensions,
        row.facts, row.sessions, row.bytes, row.checksum, row.created, row.state]);
      for (const d of docs) rowsOf.get(d.hash)!.forEach((r, chunk) => insertDoc.run(id, d.kind, d.entity, chunk, d.hash, r));
      // Read back everything that was written, as every reader will, before anything points to it.
      openGeneration(catalog, row, dims).close();
      // A routine int8 sync cannot replace full-precision checkpoints saved for an interrupted upgrade.
      for (const target of precisions) {
        if (canDerive(p.precision, target)) db.run("DELETE FROM pending WHERE profile=? AND target=?", [p.profile, target]);
      }
      db.run("INSERT OR REPLACE INTO meta VALUES('lastSync',?)", [String(created)]);
    }).immediate();
    published = true;
    return row;
  } finally {
    rmSync(scratch, { force: true });
    if (!published) rmSync(path, { force: true });
  }
}

export interface IndexStatus {
  directory: string;
  exists: boolean;
  generation: GenerationRow | null;
  /** False when the active generation was built for another profile or archive. */
  matches: { profile: boolean; archive: boolean } | null;
  configuredPrecision: Precision;
  /** Only documents a search can actually use count as indexed. */
  coverage: { facts: { indexed: number; total: number }; sessions: { indexed: number; total: number } } | null;
  pending: number;
  failures: { count: number; examples: { kind: string; entity: string; error: string }[] };
  interrupted: number;
  bytes: { active: number; other: number; catalog: number };
  generations: number;
  lastSync: number | null;
  /** Why the index cannot be used, such as a missing or damaged file or an unreadable catalog. */
  problem?: string;
}

/** What the index holds compared with the archive. Reads only. */
export function indexStatus(store: Store | undefined, settings: Settings): IndexStatus {
  const directory = indexDir();
  const status: IndexStatus = {
    directory, exists: existsSync(join(directory, CATALOG)), generation: null, matches: null, configuredPrecision: settings.embedding.index.precision,
    coverage: null, pending: 0, failures: { count: 0, examples: [] }, interrupted: 0, bytes: { active: 0, other: 0, catalog: 0 }, generations: 0, lastSync: null,
  };
  if (!status.exists) return status;
  let catalog: Catalog | undefined;
  try { catalog = Catalog.open(true); } catch (error) {
    status.problem = errorMessage(error);
    return status;
  }
  if (!catalog) {
    status.problem = OLD_CATALOG;
    return status;
  }
  try {
    const configured = configuredProfile(settings);
    const profile = profileHash(configured);
    const active = catalog.active();
    status.generation = active;
    status.generations = catalog.generations().length;
    status.lastSync = Number(catalog.db.query<{ value: string }, []>("SELECT value FROM meta WHERE key='lastSync'").get()?.value ?? 0) || null;
    for (const entry of readdirSync(directory)) {
      if (!ownFile(entry) || entry.startsWith(LOCK)) continue;
      const size = statSync(join(directory, entry), { throwIfNoEntry: false })?.size ?? 0;
      if (active && entry === generationFile(active.id)) status.bytes.active += size;
      else if (entry.startsWith(CATALOG)) status.bytes.catalog += size;
      else status.bytes.other += size;
    }
    if (active) status.problem = generationProblem(catalog, active, active.profile === profile ? configured.dimensions : undefined);
    status.interrupted = catalog.db.query<{ n: number }, [string]>("SELECT count(*) n FROM pending WHERE profile=?").get(profile)!.n;
    let failures = catalog.db.query<{ text_hash: string; kind: string; entity: string; error: string }, [string]>(
      "SELECT text_hash,kind,entity,error FROM failures WHERE profile=? ORDER BY at DESC").all(profile);
    if (store) {
      const archive = store.identity();
      status.matches = active && { profile: active.profile === profile, archive: active.archive === archive };
      const usable = !!active && active.profile === profile && active.archive === archive && !status.problem;
      const docs = currentDocuments(store, settings);
      const indexed = new Map(usable ? catalog.db.query<{ kind: string; entity: string; text_hash: string }, [number]>(
        "SELECT kind,entity,text_hash FROM documents WHERE generation=? AND chunk=0").all(active!.id).map(r => [`${r.kind}\0${r.entity}`, r.text_hash]) : []);
      const current = new Set<string>();
      const coverage = { facts: { indexed: 0, total: 0 }, sessions: { indexed: 0, total: 0 } };
      for (const d of docs) {
        const c = d.kind === "fact" ? coverage.facts : coverage.sessions;
        c.total++;
        if (indexed.get(`${d.kind}\0${d.entity}`) === d.hash) c.indexed++;
        current.add(d.hash);
      }
      status.coverage = coverage;
      status.pending = coverage.facts.total - coverage.facts.indexed + coverage.sessions.total - coverage.sessions.indexed;
      // A failure matters only while the archive still holds that text.
      failures = failures.filter(f => current.has(f.text_hash));
    }
    status.failures = { count: failures.length, examples: failures.slice(0, 3).map(({ kind, entity, error }) => ({ kind, entity, error })) };
    return status;
  } finally {
    catalog.close();
  }
}

/**
 * Checks the catalog, the active file and their full agreement. Returns problems. With settings, the
 * file's dimensions are also checked against the configured model.
 */
export function verifyIndex(settings?: Settings): { problems: string[]; checked: boolean } {
  if (!existsSync(join(indexDir(), CATALOG))) return { problems: [], checked: false };
  let catalog: Catalog | undefined;
  try { catalog = Catalog.open(true); } catch (error) {
    return { problems: [errorMessage(error)], checked: true };
  }
  if (!catalog) return { problems: [OLD_CATALOG], checked: true };
  const problems: string[] = [];
  try {
    const integrity = catalog.db.query("PRAGMA integrity_check").values();
    if (integrity.length !== 1 || integrity[0][0] !== "ok") problems.push("The index catalog is damaged");
    if (catalog.db.query("PRAGMA foreign_key_check").all().length) problems.push("The index catalog has dangling references");
    const active = catalog.active();
    if (active) {
      const configured = settings && configuredProfile(settings);
      const problem = generationProblem(catalog, active, configured && profileHash(configured) === active.profile ? configured.dimensions : undefined);
      if (problem) problems.push(problem);
    }
  } catch (error) {
    problems.push(errorMessage(error));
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
 * checkpoints and failures from other profiles, failures of texts the archive no longer holds (given
 * the store) and old cached queries. Never touches the active generation, models or the archive.
 */
export function pruneIndex(settings: Settings, maxQueryAgeDays: number, store?: Store): PruneResult {
  const result: PruneResult = { generations: 0, files: 0, pending: 0, failures: 0, queries: 0 };
  if (!existsSync(join(indexDir(), CATALOG))) return result;
  const writer = acquireWriter();
  let catalog: Catalog | undefined;
  try {
    catalog = Catalog.open(false)!;
    const profile = profileHash(configuredProfile(settings));
    result.generations = pruneGenerations(catalog, 0);
    result.files = removeOrphans(catalog);
    const db = catalog.db;
    result.pending = db.run("DELETE FROM pending WHERE profile<>?", [profile]).changes;
    result.failures = db.run("DELETE FROM failures WHERE profile<>?", [profile]).changes;
    if (store) {
      const stale = dropStaleWork(db, profile, currentDocuments(store, settings));
      result.failures += stale.failures;
      result.pending += stale.pending;
    }
    result.queries = db.run("DELETE FROM queries WHERE used<?", [Date.now() - maxQueryAgeDays * 86_400_000]).changes;
    db.exec("PRAGMA wal_checkpoint(TRUNCATE)");
    return result;
  } finally {
    catalog?.close();
    writer.release();
  }
}

/**
 * Deletes the semantic index. Models, settings and the archive stay, and so does anything in the
 * directory ompa did not create. Generations live readers hold stay until they close; the rest of
 * the index is emptied, and a later prune removes them.
 */
export function clearIndex(): boolean {
  const dir = indexDir();
  if (!existsSync(dir)) return false;
  const writer = acquireWriter();
  try {
    let catalog: Catalog | undefined;
    // An unreadable catalog has no leases to honour.
    try { catalog = Catalog.attach("clear"); } catch { catalog = undefined; }
    let held = false;
    if (catalog) {
      const db = catalog.db;
      try {
        held = db.transaction(() => {
          // Stop new leases before checking existing ones, even when the entire catalog will be removed.
          db.run("UPDATE generations SET state='retired'");
          if (!heldGenerations(db).size) return false;
          db.run("DELETE FROM generations WHERE id NOT IN (SELECT generation FROM readers)");
          for (const t of ["pending", "failures", "queries", "meta"]) db.run(`DELETE FROM ${t}`);
          return true;
        }).immediate();
        if (held) removeOrphans(catalog);
      } finally { catalog.close(); }
    }
    if (!held) {
      for (const entry of readdirSync(dir)) if (ownFile(entry) && entry !== LOCK) rmSync(join(dir, entry), { force: true });
      // Deleted while held, so no other process can lock this file anymore; see acquireWriter.
      rmSync(join(dir, LOCK), { force: true });
    }
  } finally {
    writer.release();
  }
  try { rmdirSync(dir); } catch { /* not empty: something else lives there, or a writer started */ }
  return true;
}
