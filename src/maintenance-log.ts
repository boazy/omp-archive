import { Database } from "bun:sqlite";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { SessionId, SessionInfo } from "./domain";
import type { DateRange } from "./dates";

/**
 * History of maintenance runs, kept apart from the archive: which sessions each run archived or
 * compressed and how much disk space it gave back. Dry runs are never recorded. Deleting the file
 * loses only this history.
 */

const FORMAT = 1;

/** A maintenance run's number. Allocated by the log and never reused. */
export class RunId {
  private constructor(readonly value: number) {}

  /** Wraps a stored run number. */
  static of(value: number): RunId {
    if (!Number.isSafeInteger(value) || value < 1) throw new Error(`Invalid run number ${value}`);
    return new RunId(value);
  }

  static parse(text: string): RunId {
    if (!/^[1-9]\d{0,14}$/.test(text)) throw new Error(`Invalid run "${text}". Use a run number from 'ompa maintenance list'.`);
    return RunId.of(Number(text));
  }

  toString(): string { return String(this.value); }
  toJSON(): number { return this.value; }
}

/** `running` also covers a run that was killed before it could record its end. */
export type RunStatus = "running" | "completed" | "failed";
/** `facts failed`: the messages are archived, but fact extraction failed. `failed`: nothing was saved. */
export type ArchiveOutcome = "archived" | "facts failed" | "failed";

export interface RunSettings {
  archiveAfterDays: number;
  compressAfterDays: number;
  /** Whether the run sent text to the extraction model. */
  extract: boolean;
}

/** Disk use of the files compression rewrote in one session, in allocated bytes. */
export interface SessionCompression {
  files: number;
  before: number;
  after: number;
}

export interface SessionRecord {
  session: SessionId;
  project: string;
  title: string;
  archive: ArchiveOutcome | null;
  /** Messages saved to the archive by this run. */
  messages: number;
  error: string | null;
  compression: SessionCompression | null;
}

export interface RunSummary extends RunSettings {
  id: RunId;
  started: number;
  finished: number | null;
  status: RunStatus;
  error: string | null;
  /** Why compression did not run, when it did not. */
  compressionSkipped: string | null;
  vacuum: { before: number; after: number } | null;
  /** Texts embedded into the semantic index, when the run updated it. */
  embedded: number | null;
  archived: number;
  messages: number;
  archiveFailed: number;
  factsFailed: number;
  compressed: SessionCompression & { sessions: number };
}

export interface RunDetail extends RunSummary {
  sessions: SessionRecord[];
}

export interface MaintenanceStats extends DateRange {
  runs: { total: number; completed: number; failed: number; running: number };
  first: number | null;
  last: number | null;
  lastCompleted: number | null;
  /** Average wall time of finished runs. */
  averageMs: number | null;
  archived: { sessions: number; messages: number; failed: number; factsFailed: number };
  compressed: SessionCompression & { sessions: number };
  vacuum: { runs: number; freed: number };
  embedded: number;
}

type RunRow = {
  id: number; started: number; finished: number | null; status: RunStatus; error: string | null; archive_after_days: number;
  compress_after_days: number; extract: number; compression_skipped: string | null; vacuum_before: number | null;
  vacuum_after: number | null; embedded: number | null; archived: number; messages: number; archive_failed: number;
  facts_failed: number; compressed_sessions: number; compressed_files: number; bytes_before: number; bytes_after: number;
};

type SessionRow = {
  session: string; project: string; title: string; archive: ArchiveOutcome | null; messages: number; error: string | null;
  compressed_files: number; bytes_before: number; bytes_after: number;
};

const sessionTotals = `SELECT run,
  sum(archive IN ('archived','facts failed')) archived, sum(messages) messages, sum(archive='failed') archive_failed,
  sum(archive='facts failed') facts_failed, sum(compressed_files>0) compressed_sessions, sum(compressed_files) compressed_files,
  sum(bytes_before) bytes_before, sum(bytes_after) bytes_after
  FROM run_sessions GROUP BY run`;

const runColumns = `r.*, coalesce(t.archived,0) archived, coalesce(t.messages,0) messages, coalesce(t.archive_failed,0) archive_failed,
  coalesce(t.facts_failed,0) facts_failed, coalesce(t.compressed_sessions,0) compressed_sessions,
  coalesce(t.compressed_files,0) compressed_files, coalesce(t.bytes_before,0) bytes_before, coalesce(t.bytes_after,0) bytes_after`;

const bounds = (range: DateRange) => [range.since ?? 0, range.until ?? Number.MAX_SAFE_INTEGER] as const;

export class MaintenanceLog {
  private db: Database;

  /** A missing file reads as an empty log; only writers create it. */
  constructor(readonly path: string, readonly = false) {
    if (!readonly && path !== ":memory:") mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
    this.db = new Database(path, { readonly, create: !readonly, strict: true });
    try {
      this.db.exec("PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000");
      const version = () => this.db.query<{ user_version: number }, []>("PRAGMA user_version").get()!.user_version;
      if (version() === 0 && !readonly) {
        this.db.transaction(() => {
          if (version() !== 0) return;
          this.db.exec(`
            CREATE TABLE runs (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              started INTEGER NOT NULL,
              finished INTEGER,
              status TEXT NOT NULL CHECK (status IN ('running','completed','failed')),
              error TEXT,
              archive_after_days INTEGER NOT NULL,
              compress_after_days INTEGER NOT NULL,
              extract INTEGER NOT NULL,
              compression_skipped TEXT,
              vacuum_before INTEGER,
              vacuum_after INTEGER,
              embedded INTEGER
            );
            CREATE INDEX runs_started ON runs(started);
            CREATE TABLE run_sessions (
              run INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
              session TEXT NOT NULL,
              project TEXT NOT NULL,
              title TEXT NOT NULL,
              archive TEXT CHECK (archive IN ('archived','facts failed','failed')),
              messages INTEGER NOT NULL DEFAULT 0,
              error TEXT,
              compressed_files INTEGER NOT NULL DEFAULT 0,
              bytes_before INTEGER NOT NULL DEFAULT 0,
              bytes_after INTEGER NOT NULL DEFAULT 0,
              PRIMARY KEY (run, session)
            ) WITHOUT ROWID;
            PRAGMA user_version=${FORMAT};`);
        }).immediate();
      }
      const found = version();
      if (found !== FORMAT) {
        throw new Error(`Unsupported maintenance log format ${found} in ${path}. Expected format ${FORMAT}.`
          + (found > FORMAT ? " Update ompa." : " Move the file aside; maintenance starts a new log."));
      }
    } catch (error) {
      this.db.close();
      throw error;
    }
  }

  /** Records the start of a run. Its end is recorded by `RunLog.finish`. */
  start(settings: RunSettings, now = Date.now()): RunLog {
    const { id } = this.db.query<{ id: number }, [number, number, number, number]>(
      "INSERT INTO runs(started,status,archive_after_days,compress_after_days,extract) VALUES(?,'running',?,?,?) RETURNING id")
      .get(now, settings.archiveAfterDays, settings.compressAfterDays, settings.extract ? 1 : 0)!;
    return new RunLog(this.db, RunId.of(id));
  }

  /** Runs that started in the range, newest first. */
  runs(range: DateRange & { limit: number }): RunSummary[] {
    return this.db.query<RunRow, [number, number, number]>(`SELECT ${runColumns} FROM runs r LEFT JOIN (${sessionTotals}) t ON t.run=r.id
      WHERE r.started BETWEEN ? AND ? ORDER BY r.id DESC LIMIT ?`).all(...bounds(range), range.limit).map(summary);
  }

  run(id: RunId): RunDetail {
    const row = this.db.query<RunRow, [number]>(`SELECT ${runColumns} FROM runs r LEFT JOIN (${sessionTotals}) t ON t.run=r.id
      WHERE r.id=?`).get(id.value);
    if (!row) throw new Error(`No maintenance run ${id}. Run 'ompa maintenance list' to see recorded runs.`);
    const sessions = this.db.query<SessionRow, [number]>(
      "SELECT * FROM run_sessions WHERE run=? ORDER BY archive IS NULL, compressed_files=0, title, session").all(id.value);
    return {
      ...summary(row),
      sessions: sessions.map(s => ({
        session: s.session as SessionId, project: s.project, title: s.title, archive: s.archive, messages: s.messages, error: s.error,
        compression: s.compressed_files ? { files: s.compressed_files, before: s.bytes_before, after: s.bytes_after } : null,
      })),
    };
  }

  /** Totals over the runs that started in the range. */
  stats(range: DateRange): MaintenanceStats {
    const params = bounds(range);
    const r = this.db.query<{
      total: number; completed: number; failed: number; running: number; first: number | null; last: number | null;
      last_completed: number | null; average: number | null; vacuums: number; freed: number; embedded: number;
    }, [number, number]>(`SELECT count(*) total, coalesce(sum(status='completed'),0) completed, coalesce(sum(status='failed'),0) failed,
      coalesce(sum(status='running'),0) running, min(started) first, max(started) last,
      max(CASE WHEN status='completed' THEN started END) last_completed, avg(finished-started) average,
      count(vacuum_before) vacuums, coalesce(sum(vacuum_before-vacuum_after),0) freed, coalesce(sum(embedded),0) embedded
      FROM runs WHERE started BETWEEN ? AND ?`).get(...params)!;
    const s = this.db.query<{
      archived: number; messages: number; failed: number; facts_failed: number; sessions: number; files: number; before: number; after: number;
    }, [number, number]>(`SELECT coalesce(sum(archive IN ('archived','facts failed')),0) archived, coalesce(sum(messages),0) messages,
      coalesce(sum(archive='failed'),0) failed, coalesce(sum(archive='facts failed'),0) facts_failed,
      coalesce(sum(compressed_files>0),0) sessions, coalesce(sum(compressed_files),0) files,
      coalesce(sum(bytes_before),0) before, coalesce(sum(bytes_after),0) after
      FROM run_sessions s JOIN runs r ON r.id=s.run WHERE r.started BETWEEN ? AND ?`).get(...params)!;
    return {
      since: range.since, until: range.until,
      runs: { total: r.total, completed: r.completed, failed: r.failed, running: r.running },
      first: r.first, last: r.last, lastCompleted: r.last_completed, averageMs: r.average === null ? null : Math.round(r.average),
      archived: { sessions: s.archived, messages: s.messages, failed: s.failed, factsFailed: s.facts_failed },
      compressed: { sessions: s.sessions, files: s.files, before: s.before, after: s.after },
      vacuum: { runs: r.vacuums, freed: r.freed },
      embedded: r.embedded,
    };
  }

  close() { this.db.close(); }
}

/** Writes the outcome of one run as it happens, so a run that dies keeps what it did. */
export class RunLog {
  constructor(private readonly db: Database, readonly id: RunId) {}

  private session(info: SessionInfo, columns: Record<string, string | number | null>) {
    const names = Object.keys(columns);
    this.db.run(`INSERT INTO run_sessions(run,session,project,title,${names.join(",")}) VALUES(?,?,?,?,${names.map(() => "?").join(",")})
      ON CONFLICT(run,session) DO UPDATE SET ${names.map(n => `${n}=excluded.${n}`).join(",")}`,
    [this.id.value, info.id, info.project, info.title, ...Object.values(columns)]);
  }

  archived(info: SessionInfo, outcome: ArchiveOutcome, messages: number, error: string | null = null) {
    this.session(info, { archive: outcome, messages, error });
  }

  compressed(info: SessionInfo, compression: SessionCompression) {
    this.session(info, { compressed_files: compression.files, bytes_before: compression.before, bytes_after: compression.after });
  }

  compressionSkipped(reason: string) {
    this.db.run("UPDATE runs SET compression_skipped=? WHERE id=?", [reason, this.id.value]);
  }

  vacuumed(before: number, after: number) {
    this.db.run("UPDATE runs SET vacuum_before=?, vacuum_after=? WHERE id=?", [before, after, this.id.value]);
  }

  embedded(texts: number) {
    this.db.run("UPDATE runs SET embedded=? WHERE id=?", [texts, this.id.value]);
  }

  /** Records the end of the run; an error marks it failed. */
  finish(error?: string, now = Date.now()) {
    this.db.run("UPDATE runs SET finished=?, status=?, error=? WHERE id=?", [now, error === undefined ? "completed" : "failed", error ?? null, this.id.value]);
  }
}

function summary(row: RunRow): RunSummary {
  return {
    id: RunId.of(row.id), started: row.started, finished: row.finished, status: row.status, error: row.error,
    archiveAfterDays: row.archive_after_days, compressAfterDays: row.compress_after_days, extract: !!row.extract,
    compressionSkipped: row.compression_skipped,
    vacuum: row.vacuum_before === null || row.vacuum_after === null ? null : { before: row.vacuum_before, after: row.vacuum_after },
    embedded: row.embedded, archived: row.archived, messages: row.messages, archiveFailed: row.archive_failed, factsFailed: row.facts_failed,
    compressed: { sessions: row.compressed_sessions, files: row.compressed_files, before: row.bytes_before, after: row.bytes_after },
  };
}
