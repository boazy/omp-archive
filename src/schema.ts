import type { Database } from "bun:sqlite";
import { type SessionSlug, slugSuffix } from "./ids";
import type { SessionId } from "./domain";

/** The archive format this version reads and writes. Archives in any other format are rejected, never converted. */
export const SCHEMA_VERSION = 3;

// Optional metadata for databases created before the semantic index. Never derive it from a session.
export const archiveIdentitySql = `
CREATE TABLE IF NOT EXISTS archive_identity (
  singleton INTEGER PRIMARY KEY CHECK(singleton=1), value TEXT NOT NULL
);
INSERT OR IGNORE INTO archive_identity VALUES(1,lower(hex(randomblob(16))));`;

/**
 * The current format. Sessions are updated in place, so their slug and their facts' public numbers
 * survive a new import. The `fact` counter only grows, so a retired fact's number is never reused.
 * `message_index` and `fact_index` follow their tables through triggers; the store keeps `session_index`.
 */
const schema = `
CREATE TABLE sessions (
  id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, slug_reversed TEXT NOT NULL UNIQUE,
  project TEXT NOT NULL, title TEXT NOT NULL, created INTEGER NOT NULL, modified INTEGER NOT NULL,
  archived INTEGER NOT NULL, lineage TEXT, leaf TEXT, summary TEXT,
  preservation_version INTEGER NOT NULL, extraction_version INTEGER, extraction_models TEXT,
  extraction_status TEXT NOT NULL CHECK(extraction_status IN ('none','complete','outdated','failed')),
  extraction_error TEXT
);
CREATE INDEX slug_suffix ON sessions(slug_reversed);
CREATE TABLE session_slug_words (
  word TEXT NOT NULL, session TEXT NOT NULL REFERENCES sessions(id), PRIMARY KEY(word,session)
) WITHOUT ROWID;
CREATE TABLE session_tags (
  session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, tag TEXT NOT NULL,
  PRIMARY KEY(session,tag)
) WITHOUT ROWID;
CREATE INDEX tag_lookup ON session_tags(tag);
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
CREATE TABLE facts (
  id INTEGER PRIMARY KEY, public INTEGER NOT NULL UNIQUE, session TEXT NOT NULL REFERENCES sessions(id),
  slug TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT NOT NULL, content TEXT NOT NULL, reason TEXT,
  status TEXT NOT NULL, timestamp INTEGER NOT NULL, retired INTEGER, UNIQUE(session,slug)
);
CREATE INDEX session_facts ON facts(session);
CREATE INDEX fact_time ON facts(timestamp);
CREATE TABLE fact_sources (
  fact INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  message INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  PRIMARY KEY(fact,message)
) WITHOUT ROWID;
CREATE INDEX message_facts ON fact_sources(message);
CREATE TABLE fact_replacements (
  retired INTEGER NOT NULL REFERENCES facts(id), replacement INTEGER NOT NULL REFERENCES facts(id),
  PRIMARY KEY(retired,replacement)
) WITHOUT ROWID;
CREATE TABLE fact_relations (
  source INTEGER NOT NULL REFERENCES facts(id), target INTEGER NOT NULL REFERENCES facts(id),
  type TEXT NOT NULL CHECK(type IN ('accepts','rejects','based_on','implements','supersedes','contradicts','supports')),
  PRIMARY KEY(source,type,target), CHECK(source != target)
) WITHOUT ROWID;
CREATE INDEX relation_targets ON fact_relations(target);
CREATE TABLE counters (name TEXT PRIMARY KEY, next INTEGER NOT NULL) WITHOUT ROWID;
INSERT INTO counters VALUES('fact',1);
CREATE VIRTUAL TABLE message_index USING fts5(body, content='messages', content_rowid='id');
CREATE TRIGGER index_message AFTER INSERT ON messages BEGIN
  INSERT INTO message_index(rowid,body) VALUES (new.id,new.body);
END;
CREATE TRIGGER unindex_message AFTER DELETE ON messages BEGIN
  INSERT INTO message_index(message_index,rowid,body) VALUES('delete',old.id,old.body);
END;
CREATE TRIGGER reindex_message AFTER UPDATE OF body ON messages BEGIN
  INSERT INTO message_index(message_index,rowid,body) VALUES('delete',old.id,old.body);
  INSERT INTO message_index(rowid,body) VALUES(new.id,new.body);
END;
CREATE VIRTUAL TABLE session_index USING fts5(title, summary, tags, tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE fact_index USING fts5(subject, content, reason, content='facts', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER index_fact AFTER INSERT ON facts BEGIN
  INSERT INTO fact_index(rowid,subject,content,reason) VALUES(new.id,new.subject,new.content,coalesce(new.reason,''));
END;
CREATE TRIGGER unindex_fact AFTER DELETE ON facts BEGIN
  INSERT INTO fact_index(fact_index,rowid,subject,content,reason) VALUES('delete',old.id,old.subject,old.content,coalesce(old.reason,''));
END;
CREATE TRIGGER reindex_fact AFTER UPDATE OF subject,content,reason ON facts BEGIN
  INSERT INTO fact_index(fact_index,rowid,subject,content,reason) VALUES('delete',old.id,old.subject,old.content,coalesce(old.reason,''));
  INSERT INTO fact_index(rowid,subject,content,reason) VALUES(new.id,new.subject,new.content,coalesce(new.reason,''));
END;`;

export function reverse(text: string) {
  return [...text].reverse().join("");
}

/** The first free candidate, then the shortest candidate with a deterministic suffix. */
export function pickSessionSlug(id: SessionId, candidates: SessionSlug[], taken: (slug: string) => boolean): SessionSlug {
  for (const candidate of candidates) if (!taken(candidate)) return candidate;
  const base = candidates[0] ?? "untitled-session";
  for (let length = 3; ; length++) {
    const slug = `${base}-${slugSuffix(id, length)}` as SessionSlug;
    if (!taken(slug) || length >= 12) return slug;
  }
}

/** `slug`, or `slug-2`, `slug-3` … within one session. */
export function uniqueSlug<T extends string>(slug: T, taken: (slug: string) => boolean): T {
  if (!taken(slug)) return slug;
  for (let n = 2; ; n++) if (!taken(`${slug}-${n}`)) return `${slug}-${n}` as T;
}

export class SchemaError extends Error {}

/**
 * Creates the current format in a new, empty database, in one immediate transaction. A process that
 * lost a race to create the same archive finds it already in the current format and leaves it alone.
 * A database holding anything else is never changed.
 */
export function initializeSchema(db: Database) {
  db.transaction(() => {
    const { user_version: version } = db.query<{ user_version: number }, []>("PRAGMA user_version").get()!;
    if (version === SCHEMA_VERSION) return;
    if (version > SCHEMA_VERSION) {
      throw new SchemaError(`This archive uses format ${version}, which is newer than this version of ompa supports (${SCHEMA_VERSION}). Update ompa.`);
    }
    if (version !== 0) {
      throw new SchemaError(`This archive uses format ${version}, which this version of ompa no longer reads (it needs format ${SCHEMA_VERSION}). The archive was left unchanged.`);
    }
    if (db.query("SELECT 1 FROM sqlite_master").get()) {
      throw new SchemaError("This file already holds a database that is not an ompa archive, so it was left unchanged.");
    }
    db.exec(schema);
    db.exec(archiveIdentitySql);
    db.exec(`PRAGMA user_version=${SCHEMA_VERSION}`);
  }).immediate();
}
