import { Database } from "bun:sqlite";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { EntryId, SessionId, type Conversation, type Message, type ModelId, type SessionInfo } from "./domain";
import { promptVersion, type Fact, type Knowledge } from "./extract";
import type { SavedMessage } from "./preserve";

// These ordinal values are part of the file format. Append new levels, never reorder them.
const efforts = ["off", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"] as const;
const schema = `
CREATE TABLE sessions (
  id TEXT PRIMARY KEY, project TEXT NOT NULL, title TEXT NOT NULL, created INTEGER NOT NULL,
  modified INTEGER NOT NULL, archived INTEGER NOT NULL, lineage TEXT, leaf TEXT,
  summary TEXT, prompt_version INTEGER, extraction_models TEXT
);
CREATE TABLE models (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE messages (
  id INTEGER PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  entry TEXT NOT NULL, parent TEXT, timestamp INTEGER NOT NULL, role TEXT NOT NULL,
  body TEXT NOT NULL, model_id INTEGER REFERENCES models(id), effort INTEGER,
  advisor TEXT, severity TEXT, label TEXT, original_bytes INTEGER NOT NULL,
  preservation TEXT NOT NULL, shortened_by INTEGER REFERENCES models(id),
  UNIQUE(session,entry), FOREIGN KEY(session,parent) REFERENCES messages(session,entry) DEFERRABLE INITIALLY DEFERRED
);
CREATE INDEX parent_lookup ON messages(session,parent);
CREATE TABLE session_tags (
  session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, tag TEXT NOT NULL,
  PRIMARY KEY(session,tag)
) WITHOUT ROWID;
CREATE INDEX tag_lookup ON session_tags(tag);
CREATE TABLE facts (
  id INTEGER PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, subject TEXT NOT NULL, content TEXT NOT NULL, reason TEXT, status TEXT NOT NULL
);
CREATE INDEX session_facts ON facts(session);
CREATE TABLE fact_sources (
  fact INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  message INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  PRIMARY KEY(fact,message)
) WITHOUT ROWID;
CREATE INDEX message_facts ON fact_sources(message);
CREATE VIRTUAL TABLE message_index USING fts5(body, content='messages', content_rowid='id');
CREATE TRIGGER index_message AFTER INSERT ON messages BEGIN
  INSERT INTO message_index(rowid,body) VALUES (new.id,new.body);
END;
CREATE TRIGGER unindex_message AFTER DELETE ON messages BEGIN
  INSERT INTO message_index(message_index,rowid,body) VALUES('delete',old.id,old.body);
END;
CREATE VIRTUAL TABLE catalog USING fts5(body);
CREATE TRIGGER unindex_session AFTER DELETE ON sessions BEGIN
  DELETE FROM catalog WHERE rowid=old.rowid;
END;
PRAGMA user_version=1;`;

export interface Filters {
  project?: string;
  tag?: string;
  limit: number;
}

export interface FactFilters extends Filters {
  session?: SessionId;
  subject?: string;
}

export interface Stats {
  sessions: number;
  extracted: number;
  messages: number;
  facts: number;
  tags: number;
}

// Search without words lists recent sessions.
export interface SessionListing {
  id: SessionId;
  title: string;
  project: string;
  modified: number;
  summary: string | null;
}

// A hit without an entry matched the session's title, project, summary, tags or facts.
export interface SearchHit {
  id: SessionId;
  project: string;
  title: string;
  entry: EntryId | null;
  role: Message["role"] | null;
  snippet: string;
  score: number;
}

export interface FactRecord extends Omit<Fact, "reason" | "sources"> {
  session: SessionId;
  reason: string | null;
  timestamp: number;
  sources: EntryId[];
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

export interface SessionView {
  id: SessionId;
  title: string;
  project: string;
  created: number;
  modified: number;
  archived: number;
  lineage: string | null;
  leaf: EntryId | null;
  summary: string | null;
  prompt_version: number | null;
  extraction_models: ModelId[];
  tags: string[];
  messages: ArchivedMessage[];
}

type Params = (string | number | null)[];

// Every word must match. Quoting keeps punctuation and FTS operators literal.
const all = (words: string[]) => words.map(word => `"${word.replaceAll('"', '""')}"`).join(" AND ");

const filterSql = `(?1 IS NULL OR s.project=?1) AND
  (?2 IS NULL OR EXISTS(SELECT 1 FROM session_tags WHERE session=s.id AND tag=?2))`;

export class Store {
  private db: Database;

  constructor(file: string, readonly = false) {
    if (!readonly && file !== ":memory:") mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
    this.db = new Database(file, { readonly, create: !readonly, strict: true });
    this.db.exec("PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000");
    const version = this.db.query("PRAGMA user_version").values()[0][0];
    if (version === 0 && !readonly) this.db.transaction(() => this.db.exec(schema)).immediate();
    else if (version !== 1) throw new Error(`Unsupported archive version ${version}`);
  }

  close() { this.db.close(); }

  current(info: SessionInfo, needFacts: boolean) {
    const row = this.db.query("SELECT modified, prompt_version FROM sessions WHERE id=?").get(info.id) as
      { modified: number; prompt_version: number | null } | null;
    return row?.modified === info.modified && (!needFacts || row.prompt_version === promptVersion);
  }

  save(info: Conversation, messages: SavedMessage[], knowledge?: Knowledge) {
    const db = this.db;
    const putModel = db.query("INSERT OR IGNORE INTO models(name) VALUES (?)");
    const putMessage = db.query(`INSERT INTO messages(session,entry,parent,timestamp,role,body,model_id,effort,
      advisor,severity,label,original_bytes,preservation,shortened_by)
      VALUES(?,?,?,?,?,?,(SELECT id FROM models WHERE name=?),?,?,?,?,?,?,(SELECT id FROM models WHERE name=?))`);
    const putFact = db.query("INSERT INTO facts(session,kind,subject,content,reason,status) VALUES(?,?,?,?,?,?)");
    const putSource = db.query(`INSERT INTO fact_sources(fact,message)
      VALUES(?,(SELECT id FROM messages WHERE session=? AND entry=? AND (? != 'decision' OR role='assistant')))`);
    db.transaction(() => {
      if (db.query("SELECT 1 FROM sessions WHERE id=? AND modified>?").get(info.id, info.modified)) {
        throw new Error(`Newer archive exists for ${info.id}`);
      }
      db.run("DELETE FROM sessions WHERE id=?", [info.id]);
      const { lastInsertRowid } = db.run(`INSERT INTO sessions(id,project,title,created,modified,archived,lineage,
        leaf,summary,prompt_version,extraction_models) VALUES(?,?,?,?,?,?,?,?,?,?,?)`,
        [info.id, info.project, info.title, info.created, info.modified, Date.now(), info.parentSession ?? null,
          info.leaf ?? null, knowledge?.summary ?? null, knowledge ? promptVersion : null,
          knowledge ? JSON.stringify(knowledge.models) : null]);
      for (const m of messages) {
        if (m.model) putModel.run(m.model);
        if (m.shortenedBy) putModel.run(m.shortenedBy);
        putMessage.run(info.id, m.id, m.parent, m.timestamp, m.role, m.text, m.model ?? null,
          m.effort ? efforts.indexOf(m.effort) : null, m.advisor ?? null, m.severity ?? null, m.label ?? null,
          m.originalBytes, m.preservation, m.shortenedBy ?? null);
      }
      const metadata = [info.title, info.project];
      if (knowledge) {
        metadata.push(knowledge.summary, ...knowledge.tags);
        for (const tag of knowledge.tags) db.query("INSERT INTO session_tags VALUES(?,?)").run(info.id, tag);
        for (const f of knowledge.facts) {
          if (!f.sources.length) throw new Error("Fact without sources");
          const fact = putFact.run(info.id, f.kind, f.subject, f.content, f.reason ?? null, f.status);
          for (const entry of f.sources) putSource.run(fact.lastInsertRowid, info.id, entry, f.kind);
          metadata.push(f.subject, f.content, f.reason ?? "");
        }
      }
      db.query("INSERT INTO catalog(rowid,body) VALUES(?,?)").run(lastInsertRowid, metadata.join("\n"));
    }).immediate();
  }

  stats() {
    return this.db.query<Stats, []>(`SELECT count(*) sessions, count(summary) extracted,
      (SELECT count(*) FROM messages) messages, (SELECT count(*) FROM facts) facts,
      (SELECT count(DISTINCT tag) FROM session_tags) tags FROM sessions`).get()!;
  }

  verify() {
    const results = this.db.query("PRAGMA integrity_check").values();
    if (results.length !== 1 || results[0][0] !== "ok" || this.db.query("PRAGMA foreign_key_check").get()) {
      throw new Error("Archive integrity check failed");
    }
    return this.stats();
  }

  resolve(prefix: string): SessionId {
    const rows = this.db.query(`SELECT id FROM sessions WHERE substr(id,1,length(?1))=?1
      ORDER BY id=?1 DESC LIMIT 2`).values(prefix);
    if (!rows.length) throw new Error("Session not found");
    if (rows.length > 1 && rows[0][0] !== prefix) throw new Error("Ambiguous session prefix");
    return SessionId.parse(rows[0][0]);
  }

  has(id: SessionId) {
    return !!this.db.query("SELECT 1 FROM sessions WHERE id=?").get(id);
  }

  /** Recently active sessions first. */
  sessions(filters: Filters): SessionListing[] {
    return this.db.query<SessionListing, Params>(`SELECT s.id,s.title,s.project,s.modified,s.summary
      FROM sessions s WHERE ${filterSql} ORDER BY s.modified DESC LIMIT ?3`)
      .all(filters.project ?? null, filters.tag?.toLowerCase() ?? null, filters.limit);
  }

  searchSessions(words: string[], filters: Filters): SearchHit[] {
    return this.db.query<SearchHit, Params>(`SELECT s.id,s.project,s.title,NULL entry,NULL role,
      snippet(catalog,0,'[',']','…',28) snippet,catalog.rank score
      FROM catalog JOIN sessions s ON s.rowid=catalog.rowid WHERE ${filterSql} AND catalog MATCH ?4
      ORDER BY score LIMIT ?3`).all(filters.project ?? null, filters.tag?.toLowerCase() ?? null, filters.limit, all(words));
  }

  searchMessages(words: string[], filters: Filters & { session?: SessionId; role?: Message["role"] }): SearchHit[] {
    return this.db.query<SearchHit, Params>(`SELECT s.id,s.project,s.title,m.entry,m.role,
      snippet(message_index,0,'[',']','…',28) snippet, message_index.rank score
      FROM message_index JOIN messages m ON m.id=message_index.rowid JOIN sessions s ON s.id=m.session
      WHERE ${filterSql} AND message_index MATCH ?4 AND (?5 IS NULL OR s.id=?5) AND (?6 IS NULL OR m.role=?6)
      ORDER BY score LIMIT ?3`).all(filters.project ?? null, filters.tag?.toLowerCase() ?? null, filters.limit,
      all(words), filters.session ?? null, filters.role ?? null);
  }

  /** Facts containing every word in their subject, content or reason, newest evidence first. */
  facts(words: string[], filters: FactFilters) {
    const text = "lower(f.subject||' '||f.content||' '||coalesce(f.reason,''))";
    const match = words.map((_, i) => `AND instr(${text},lower(?${i + 6}))>0`).join(" ");
    return this.db.query<Omit<FactRecord, "sources"> & { sources: string }, Params>(`SELECT s.id session,f.kind,f.subject,f.content,f.reason,f.status,
        max(m.timestamp) timestamp,json_group_array(m.entry) sources
      FROM facts f JOIN sessions s ON s.id=f.session JOIN fact_sources fs ON fs.fact=f.id JOIN messages m ON m.id=fs.message
      WHERE ${filterSql} AND (?4 IS NULL OR instr(lower(f.subject),lower(?4))>0) AND (?5 IS NULL OR s.id=?5) ${match}
      GROUP BY f.id ORDER BY timestamp DESC LIMIT ?3`)
      .all(filters.project ?? null, filters.tag?.toLowerCase() ?? null, filters.limit, filters.subject ?? null,
        filters.session ?? null, ...words)
      .map((row): FactRecord => ({ ...row, sources: JSON.parse(row.sources) }));
  }

  /** One archived message with its full text. */
  message(session: SessionId, entry: EntryId): ArchivedMessage & { session: SessionId } {
    const view = this.show(session, false, entry);
    return { ...view.messages.at(-1)!, session };
  }

  show(session: SessionId, tree: boolean, leaf?: EntryId): SessionView {
    type Info = Omit<SessionView, "extraction_models" | "tags" | "messages"> & { extraction_models: string | null };
    type Row = Omit<ArchivedMessage, "effort"> & { effort: number | null };
    // resolve() returned this ID, so the session row exists.
    const info = this.db.query<Info, [string]>(`SELECT id,title,project,created,modified,archived,lineage,leaf,summary,
      prompt_version,extraction_models FROM sessions WHERE id=?`).get(session)!;
    const rows = this.db.query<Row, [string]>(`SELECT m.entry,m.parent,m.timestamp,m.role,m.advisor,m.severity,m.label,
      models.name model, m.effort,m.preservation,m.original_bytes,shortener.name shortened_by,
      ${tree ? "substr(m.body,1,96)" : "m.body"} text
      FROM messages m LEFT JOIN models ON m.model_id=models.id LEFT JOIN models shortener ON m.shortened_by=shortener.id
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
      messages: selected.map(m => ({ ...m, effort: m.effort === null ? null : efforts[m.effort] })) };
  }
}
