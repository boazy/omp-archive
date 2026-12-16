import { Database } from "bun:sqlite";
import { expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { initializeSchema, SCHEMA_VERSION, SchemaError } from "../src/schema";
import { Store } from "../src/store";

const version = (db: Database) => db.query<{ user_version: number }, []>("PRAGMA user_version").get()!.user_version;

test("a new database gets the current format with its fact counter and search triggers", () => {
  const db = new Database(":memory:", { strict: true });
  initializeSchema(db);
  expect(version(db)).toBe(SCHEMA_VERSION);
  expect(db.query("SELECT name,next FROM counters").all()).toEqual([{ name: "fact", next: 1 }]);
  db.run("INSERT INTO sessions(id,slug,slug_reversed,project,title,created,modified,archived,preservation_version,extraction_status) VALUES('s','pick-a-lamp','pmal-a-kcip','/p','t',1,1,1,1,'none')");
  db.run("INSERT INTO facts(public,session,slug,kind,subject,content,status,timestamp) VALUES(1,'s','lamp','decision','Lamp','Pick the quiet lamp','accepted',1)");
  expect(db.query("SELECT rowid FROM fact_index WHERE fact_index MATCH 'quiet'").all()).toEqual([{ rowid: 1 }]);
  expect(() => db.run("INSERT INTO sessions(id,slug,slug_reversed,project,title,created,modified,archived,preservation_version,extraction_status) VALUES('t','x','x','/p','t',1,1,1,1,'unknown')")).toThrow();
  // A process that lost the race to create the archive finds it current and changes nothing.
  initializeSchema(db);
  expect(db.query("SELECT count(*) n FROM facts").get()).toEqual({ n: 1 });
  db.close();
});

test("independent archives with the same first session have distinct identities, stable on reopen", () => {
  const dir = mkdtempSync(join(tmpdir(), "ompa-identity-"));
  try {
    const ids = ["one", "two"].map(name => {
      const file = join(dir, name);
      const db = new Database(file);
      initializeSchema(db);
      db.run("INSERT INTO sessions(id,slug,slug_reversed,project,title,created,modified,archived,preservation_version,extraction_status) VALUES('s','lamp-light','thgil-pmal','/p','t',1,1,1,1,'none')");
      if (name === "two") db.run("DROP TABLE archive_identity");
      db.close();
      const before = readFileSync(file);
      const reader = new Store(file, true);
      if (name === "two") expect(reader.identity()).toBeNull();
      expect(readFileSync(file).equals(before)).toBe(true);
      reader.ensureIdentity();
      const id = reader.identity();
      reader.close();
      expect(id).toMatch(/^[0-9a-f]{32}$/);
      const reopened = new Store(file, true);
      try { expect(reopened.identity()).toBe(id); } finally { reopened.close(); }
      return id;
    });
    expect(ids[0]).not.toBe(ids[1]);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("obsolete, newer and foreign databases are rejected and left byte for byte unchanged", () => {
  const dir = mkdtempSync(join(tmpdir(), "omp-archive-schema-"));
  try {
    const cases: [string, (db: Database) => void, RegExp][] = [
      ["format 1", db => db.exec("CREATE TABLE sessions(id TEXT PRIMARY KEY, title TEXT); INSERT INTO sessions VALUES('a','Old'); PRAGMA user_version=1"), /format 1, which this version of ompa no longer reads/],
      ["format 2", db => db.exec("CREATE TABLE sessions(id TEXT PRIMARY KEY, slug TEXT); INSERT INTO sessions VALUES('a','old'); PRAGMA user_version=2"), /format 2, which this version of ompa no longer reads/],
      ["newer", db => db.exec("CREATE TABLE future(x); PRAGMA user_version=9"), /format 9, which is newer.*Update ompa/],
      ["foreign", db => db.exec("CREATE TABLE notes(body TEXT); INSERT INTO notes VALUES('keep me')"), /not an ompa archive/],
    ];
    for (const [name, build, message] of cases) {
      const file = join(dir, `${name}.sqlite`);
      const setup = new Database(file, { create: true });
      build(setup);
      setup.close();
      const before = readFileSync(file);
      const db = new Database(file);
      expect(() => initializeSchema(db)).toThrow(SchemaError);
      expect(() => initializeSchema(db)).toThrow(message);
      db.close();
      expect(readFileSync(file).equals(before)).toBe(true);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
