import type { Database } from "bun:sqlite";
import { factSlug, type SessionSlug, slugSuffix, titleSlugs } from "./ids";
import type { SessionId } from "./domain";

/**
 * Archive format versions. Each migration upgrades from the previous version inside one transaction,
 * so a failed upgrade leaves the archive unchanged. A new archive runs every migration in order.
 * Never edit a released migration; append a new one.
 */
const migrations: ((db: Database) => void)[] = [
  // 1: the first released format.
  db => db.exec(`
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
END;`),

  // 2: stable public identities. Sessions are updated in place instead of replaced, so their slug and
  // their facts' numbers survive a new import. Facts get their own full-text index and evidence time.
  db => {
    db.exec(`
CREATE TABLE sessions_v2 (
  id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, slug_reversed TEXT NOT NULL UNIQUE,
  project TEXT NOT NULL, title TEXT NOT NULL, created INTEGER NOT NULL, modified INTEGER NOT NULL,
  archived INTEGER NOT NULL, lineage TEXT, leaf TEXT, summary TEXT,
  preservation_version INTEGER NOT NULL, extraction_version INTEGER, extraction_models TEXT,
  extraction_status TEXT NOT NULL CHECK(extraction_status IN ('none','complete','outdated','failed')),
  extraction_error TEXT
);
CREATE TABLE session_slug_words (
  word TEXT NOT NULL, session TEXT NOT NULL REFERENCES sessions(id), PRIMARY KEY(word,session)
) WITHOUT ROWID;
CREATE TABLE facts_v2 (
  id INTEGER PRIMARY KEY, public INTEGER NOT NULL UNIQUE, session TEXT NOT NULL REFERENCES sessions(id),
  slug TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT NOT NULL, content TEXT NOT NULL, reason TEXT,
  status TEXT NOT NULL, timestamp INTEGER NOT NULL, retired INTEGER, UNIQUE(session,slug)
);
CREATE TABLE fact_replacements (
  retired INTEGER NOT NULL REFERENCES facts(id), replacement INTEGER NOT NULL REFERENCES facts(id),
  PRIMARY KEY(retired,replacement)
) WITHOUT ROWID;
CREATE TABLE counters (name TEXT PRIMARY KEY, next INTEGER NOT NULL) WITHOUT ROWID;`);
    const taken = new Set<string>();
    const putSession = db.query(`INSERT INTO sessions_v2 SELECT id,?2,?3,project,title,created,modified,archived,lineage,
      leaf,summary,1,prompt_version,extraction_models,CASE WHEN prompt_version IS NULL THEN 'none' ELSE 'complete' END,NULL
      FROM sessions WHERE id=?1`);
    const putWord = db.query("INSERT OR IGNORE INTO session_slug_words VALUES(?,?)");
    for (const { id, title } of db.query<{ id: SessionId; title: string }, []>("SELECT id,title FROM sessions ORDER BY created,id").all()) {
      const slug = pickSessionSlug(id, titleSlugs(title), candidate => taken.has(candidate));
      taken.add(slug);
      putSession.run(id, slug, reverse(slug));
      for (const word of slug.split("-")) putWord.run(word, id);
    }
    const putFact = db.query(`INSERT INTO facts_v2 SELECT f.id,f.id,f.session,?2,f.kind,f.subject,f.content,f.reason,f.status,
      coalesce((SELECT max(m.timestamp) FROM fact_sources fs JOIN messages m ON m.id=fs.message WHERE fs.fact=f.id),s.modified),NULL
      FROM facts f JOIN sessions s ON s.id=f.session WHERE f.id=?1`);
    const slugs = new Map<string, Set<string>>();
    for (const { id, session, subject } of db.query<{ id: number; session: string; subject: string }, []>(
      "SELECT id,session,subject FROM facts ORDER BY id").all()) {
      const used = slugs.get(session) ?? slugs.set(session, new Set()).get(session)!;
      const slug = uniqueSlug(factSlug(subject), candidate => used.has(candidate));
      used.add(slug);
      putFact.run(id, slug);
    }
    db.exec(`
DROP TABLE catalog;
DROP TABLE facts;
ALTER TABLE facts_v2 RENAME TO facts;
DROP TABLE sessions;
ALTER TABLE sessions_v2 RENAME TO sessions;
CREATE INDEX session_facts ON facts(session);
CREATE INDEX fact_time ON facts(timestamp);
CREATE INDEX slug_suffix ON sessions(slug_reversed);
INSERT INTO counters SELECT 'fact', coalesce(max(public),0)+1 FROM facts;
CREATE VIRTUAL TABLE session_index USING fts5(title, summary, tags, tokenize='unicode61 remove_diacritics 2');
INSERT INTO session_index(rowid,title,summary,tags) SELECT s.rowid,s.title,coalesce(s.summary,''),
  coalesce((SELECT group_concat(tag,' ') FROM session_tags WHERE session=s.id),'') FROM sessions s;
CREATE VIRTUAL TABLE fact_index USING fts5(subject, content, reason, content='facts', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
INSERT INTO fact_index(fact_index) VALUES('rebuild');
CREATE TRIGGER index_fact AFTER INSERT ON facts BEGIN
  INSERT INTO fact_index(rowid,subject,content,reason) VALUES(new.id,new.subject,new.content,coalesce(new.reason,''));
END;
CREATE TRIGGER unindex_fact AFTER DELETE ON facts BEGIN
  INSERT INTO fact_index(fact_index,rowid,subject,content,reason) VALUES('delete',old.id,old.subject,old.content,coalesce(old.reason,''));
END;
CREATE TRIGGER reindex_fact AFTER UPDATE OF subject,content,reason ON facts BEGIN
  INSERT INTO fact_index(fact_index,rowid,subject,content,reason) VALUES('delete',old.id,old.subject,old.content,coalesce(old.reason,''));
  INSERT INTO fact_index(rowid,subject,content,reason) VALUES(new.id,new.subject,new.content,coalesce(new.reason,''));
END;
CREATE TRIGGER reindex_message AFTER UPDATE OF body ON messages BEGIN
  INSERT INTO message_index(message_index,rowid,body) VALUES('delete',old.id,old.body);
  INSERT INTO message_index(rowid,body) VALUES(new.id,new.body);
END;`);
  },

  // 3: directed relations between facts, such as a user choice accepting a recommendation.
  db => db.exec(`
CREATE TABLE fact_relations (
  source INTEGER NOT NULL REFERENCES facts(id), target INTEGER NOT NULL REFERENCES facts(id),
  type TEXT NOT NULL CHECK(type IN ('accepts','rejects','based_on','implements','supersedes','contradicts','supports')),
  PRIMARY KEY(source,type,target), CHECK(source != target)
) WITHOUT ROWID;
CREATE INDEX relation_targets ON fact_relations(target);`),
];

export const SCHEMA_VERSION = migrations.length;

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
 * Brings the archive to the current version. Foreign keys are checked after the upgrade rather than
 * during it, because tables are rebuilt. Concurrent processes serialize on the immediate transaction.
 */
export function migrate(db: Database) {
  migrateTo(db, SCHEMA_VERSION);
}

/** Upgrades to `target`. Tests use earlier targets to build archives in released formats. */
export function migrateTo(db: Database, target: number) {
  const version = () => db.query<{ user_version: number }, []>("PRAGMA user_version").get()!.user_version;
  const start = version();
  if (start > SCHEMA_VERSION) {
    throw new SchemaError(`This archive uses format ${start}, which is newer than this version of ompa supports (${SCHEMA_VERSION}). Update ompa.`);
  }
  if (start >= target) return;
  db.exec("PRAGMA foreign_keys=OFF");
  try {
    db.transaction(() => {
      for (let v = version(); v < target; v++) migrations[v](db);
      const broken = db.query("PRAGMA foreign_key_check").get();
      if (broken) throw new SchemaError(`The upgrade to format ${target} found broken references, so the archive was left unchanged.`);
      db.exec(`PRAGMA user_version=${target}`);
    }).immediate();
  } finally {
    db.exec("PRAGMA foreign_keys=ON");
  }
}

/** Whether an archive needs an upgrade, or is too new, for this version to read it. */
export function needsMigration(db: Database) {
  return db.query<{ user_version: number }, []>("PRAGMA user_version").get()!.user_version !== SCHEMA_VERSION;
}
