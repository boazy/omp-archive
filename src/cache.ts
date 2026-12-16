import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, rmSync, statSync } from "node:fs";
import { dirname } from "node:path";

/**
 * Disposable cache of search evaluations. Keys are hashes of the normalized question, the exact
 * evaluator input, the model that answered, the rubric version and parameters; values are only
 * classifications and fact IDs, never question or fact text. Deleting the file loses nothing but time.
 */

/**
 * Bump when the meaning of keys or values changes. Opening a cache written in an older format empties
 * it, and the format is part of every key.
 */
const FORMAT = 2;
export type CachedClass = { class: string; confidence: number | null };

/** Unicode form and spacing only: case, punctuation, numbers and negation keep their meaning. */
export function normalizeQuestion(question: string) {
  return question.normalize("NFC").replace(/\s+/g, " ").trim();
}

export function cacheKey(parts: Record<string, unknown>) {
  return createHash("sha256").update(JSON.stringify({ format: FORMAT, ...parts })).digest("hex");
}

export interface CacheStats {
  path: string;
  entries: number;
  bytes: number;
  oldest: number | null;
}

const DAY_MS = 86_400_000;

export class SearchCache {
  private db: Database;

  constructor(readonly path: string, private readonly preview = false) {
    if (preview) {
      this.db = new Database(path, { readonly: true, strict: true });
      return;
    }
    if (path !== ":memory:") mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
    const mask = process.umask(0o077);
    try {
      this.db = new Database(path, { create: true, strict: true });
    } finally {
      process.umask(mask);
    }
    this.db.exec(`PRAGMA busy_timeout=5000;
      CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value TEXT NOT NULL, created INTEGER NOT NULL, used INTEGER NOT NULL) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS entries_used ON entries(used);`);
    this.db.transaction(() => {
      const { user_version } = this.db.query<{ user_version: number }, []>("PRAGMA user_version").get()!;
      if (user_version >= FORMAT) return;
      this.db.run("DELETE FROM entries");
      this.db.run(`PRAGMA user_version=${FORMAT}`);
    }).immediate();
  }

  /**
   * The entry, if it was used within `maxAgeDays`; reading it counts as a use. An expired entry is
   * deleted instead, so no read revives it, whatever age a later read allows.
   */
  get<T>(key: string, maxAgeDays: number, now = Date.now()): T | undefined {
    const cutoff = now - maxAgeDays * DAY_MS;
    if (this.preview) {
      const row = this.db.query<{ value: string }, [string, number]>(
        "SELECT value FROM entries WHERE key=? AND used>=?").get(key, cutoff);
      return row ? JSON.parse(row.value) as T : undefined;
    }
    const row = this.db.query<{ value: string }, [number, string, number]>("UPDATE entries SET used=? WHERE key=? AND used>=? RETURNING value")
      .get(now, key, cutoff);
    if (row) return JSON.parse(row.value) as T;
    this.db.run("DELETE FROM entries WHERE key=? AND used<?", [key, cutoff]);
    return undefined;
  }

  put(key: string, value: unknown, now = Date.now()) {
    this.db.run("INSERT OR REPLACE INTO entries VALUES(?,?,?,?)", [key, JSON.stringify(value), now, now]);
  }

  /** Removes entries unused for `days`, then the least recently used ones until the file fits `maxMiB`. */
  prune(days: number, maxMiB: number, now = Date.now()) {
    const removed = this.db.run("DELETE FROM entries WHERE used<?", [now - days * DAY_MS]).changes;
    let extra = 0;
    const limit = maxMiB * 1024 * 1024;
    const size = () => {
      const { pages, page } = this.db.query<{ pages: number; page: number }, []>(
        "SELECT (SELECT page_count FROM pragma_page_count) - (SELECT freelist_count FROM pragma_freelist_count) pages, (SELECT page_size FROM pragma_page_size) page").get()!;
      return pages * page;
    };
    while (size() > limit) {
      const batch = this.db.run("DELETE FROM entries WHERE key IN (SELECT key FROM entries ORDER BY used LIMIT 500)").changes;
      if (!batch) break;
      extra += batch;
    }
    if (removed + extra) this.db.exec("VACUUM");
    return removed + extra;
  }

  stats(): CacheStats {
    const row = this.db.query<{ entries: number; oldest: number | null }, []>("SELECT count(*) entries, min(created) oldest FROM entries").get()!;
    return { path: this.path, ...row, bytes: this.path === ":memory:" ? 0 : statSync(this.path).size };
  }

  close() { this.db.close(); }
}

/** Deletes the cache file. Returns false when there was none. */
export function clearCache(path: string) {
  if (!existsSync(path)) return false;
  for (const suffix of ["", "-wal", "-shm", "-journal"]) rmSync(`${path}${suffix}`, { force: true });
  return true;
}
