import { Database } from "bun:sqlite";
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Settings } from "../src/config";
import { EntryId, ModelId, SessionId, type Conversation, type Message } from "../src/domain";
import type { Fact, Knowledge } from "../src/extract";
import { FactId, titleSlugs } from "../src/ids";
import { preserve } from "../src/preserve";
import { migrateTo, SCHEMA_VERSION } from "../src/schema";
import { concepts } from "../src/query";
import { Store } from "../src/store";

const settings = Settings.parse({});
const model = ModelId.parse("example/small");
let dir: string;
beforeEach(() => { dir = mkdtempSync(join(tmpdir(), "omp-archive-identity-")); });
afterEach(() => rmSync(dir, { recursive: true, force: true }));

const msg = (id: string, parent: string | null, role: Message["role"], text: string, timestamp: number): Message =>
  ({ id: EntryId.parse(id), parent: parent === null ? null : EntryId.parse(parent), role, text, timestamp });

const ask = msg("m1", null, "user", "Which lamp suits a reading nook?", 1000);
const offer = msg("m2", "m1", "assistant", "A warm 2700K floor lamp with a dimmer.", 2000);
const pick = msg("m3", "m2", "user", "I'll take the floor lamp.", 3000);

function session(id: string, title: string, modified = 3000): Conversation {
  return { id: SessionId.parse(id), project: "/home/reader", title, created: 1000, modified, file: "x.jsonl", messages: [ask, offer, pick] };
}

const fact = (content: string, sources: string[], extra: Partial<Fact> = {}): Fact =>
  ({ kind: "recommendation", subject: "Reading lamp", content, status: "proposed", sources: sources.map(s => EntryId.parse(s)), ...extra });
const knowledge = (...facts: Fact[]): Knowledge => ({ summary: "Picked a floor lamp.", tags: ["lighting"], facts, models: [model] });
const saved = () => Promise.all([ask, offer, pick].map(m => preserve(m, settings)));

test("local slugs come from titles, treat OMP prefixes as hints and stay unique", async () => {
  expect(titleSlugs("LIGHT: Choose a reading lamp")).toEqual(["light-choose", "light-choose-reading", "light-choose-reading-lamp"] as never);
  expect(titleSlugs("Café table comparison 2026")[0]).toBe("cafe-table" as never);
  expect(titleSlugs("会議のメモ")[0]).toBe("untitled-notes" as never);
  const store = new Store(":memory:");
  try {
    const messages = await saved();
    store.save(session("s-1", "Reading lamp"), messages);
    store.save(session("s-2", "Reading lamp"), messages);
    store.save(session("s-3", "Reading lamp ideas"), messages);
    store.save(session("s-4", "Reading lamp"), messages);
    // A two-word title has no longer candidate, so a collision falls back to a short suffix.
    const slugs = store.sessions({ limit: 10 }).map(s => s.slug as string);
    expect(slugs.filter(s => s === "reading-lamp" || s === "reading-lamp-ideas")).toHaveLength(2);
    expect(slugs.filter(s => /^reading-lamp-[0-9a-z]{3}$/.test(s))).toHaveLength(2);
    // A later import with a different title keeps the assigned slug.
    store.save(session("s-1", "Completely different title", 4000), messages);
    expect(store.show(store.resolve("reading-lamp"), true).id).toBe("s-1" as SessionId);
    expect(store.resolve("s-3")).toBe("s-3" as SessionId);
    expect(() => store.resolve("s-")).toThrow("Ambiguous");
    expect(() => store.resolve("reading-lamp-")).toThrow("Ambiguous");
    expect(store.resolve("reading-lamp-id")).toBe("s-3" as SessionId);
    expect(() => store.resolve("nothing")).toThrow("not found");
    expect(store.sessions({ limit: 10, id: "*-ideas" }).map(s => s.id)).toEqual(["s-3"] as never);
    expect(store.sessions({ limit: 10, id: "*-lamp-*" }).length).toBe(3);
    expect(store.sessions({ limit: 10, id: "reading-*-ideas" }).length).toBe(1);
    expect(store.sessions({ limit: 10, id: "s-4" }).length).toBe(1);
    expect(() => store.sessions({ limit: 1, id: "a[b]" })).toThrow("--id");
  } finally { store.close(); }
});

test("fact numbers survive re-extraction of the same claim and are never reused", async () => {
  const store = new Store(":memory:");
  try {
    const messages = await saved();
    const lamp = fact("Use a warm 2700K floor lamp.", ["m2"]);
    const choice = fact("The user chose the floor lamp.", ["m2", "m3"], { kind: "finding", subject: "Lamp choice" });
    store.save(session("s-1", "Reading lamp"), messages, knowledge(lamp, choice));
    const [first, second] = [store.fact("1"), store.fact("2")];
    expect(first).toMatchObject({ slug: "reading-lamp", session_slug: "reading-lamp", timestamp: 2000, retired: null });
    expect(store.fact("reading-lamp/lamp-choice").id).toEqual(second.id);
    expect(JSON.parse(JSON.stringify(first)).id).toBe("1");

    // Spacing and case changes keep the number; a changed claim gets a new one and the old one retires.
    const reworded = fact("use a warm 2700K  floor lamp", ["m2"]);
    const changed = fact("The user chose the brass floor lamp.", ["m3"], { kind: "finding", subject: "Lamp choice" });
    store.save(session("s-1", "Reading lamp"), messages, knowledge(reworded, changed));
    expect(store.fact("1")).toMatchObject({ retired: null, content: "use a warm 2700K  floor lamp" });
    expect(store.fact("2")).toMatchObject({ retired: expect.any(Number), replacements: [FactId.of(3)] });
    expect(store.fact("3")).toMatchObject({ slug: "lamp-choice-2", retired: null });
    expect(store.facts([], { limit: 10 }).map(f => String(f.id)).sort()).toEqual(["1", "3"]);

    // Ambiguous pairings never inherit a number: one old claim split into two identical new ones.
    store.save(session("s-1", "Reading lamp"), messages, knowledge(fact("Use a warm 2700K floor lamp.", ["m2", "m3"]),
      fact("Use a warm 2700K floor lamp.", ["m2", "m1"]), changed));
    expect(store.fact("1").retired).toBeNumber();
    expect(store.fact("1").replacements.map(String)).toEqual(["4", "5"]);
    expect(store.fact("3").retired).toBeNull();
    expect(() => store.fact("zz")).toThrow("not found");
    expect(() => store.fact("Bad!")).toThrow("Invalid fact ID");
    expect(store.verify()).toMatchObject({ facts: 3 });
  } finally { store.close(); }
});

/** A first-format archive with one extracted session, written the way the released version wrote it. */
function versionOneArchive(file: string, broken = false) {
  const db = new Database(file, { strict: true });
  migrateTo(db, 1);
  db.exec("PRAGMA foreign_keys=OFF");
  db.run("INSERT INTO sessions VALUES('s-old','/home/reader','DESK: Standing desk height',1,5,6,NULL,'m2','Raised the desk.',1,'[\"example/small\"]')");
  db.run("INSERT INTO sessions VALUES('s-raw','/home/reader','Desk notes',1,5,6,NULL,NULL,NULL,NULL,NULL)");
  db.run("INSERT INTO messages(session,entry,parent,timestamp,role,body,original_bytes,preservation) VALUES('s-old','m1',NULL,3,'user','How high should the desk be?',28,'verbatim')");
  db.run("INSERT INTO messages(session,entry,parent,timestamp,role,body,original_bytes,preservation) VALUES('s-old','m2','m1',4,'assistant','Set it to elbow height, about 105 cm.',37,'verbatim')");
  db.run("INSERT INTO session_tags VALUES('s-old','ergonomics')");
  db.run("INSERT INTO facts VALUES(7,'s-old','recommendation','Desk height','Set the desk to elbow height.',NULL,'proposed')");
  db.run("INSERT INTO fact_sources VALUES(7,2)");
  db.run("INSERT INTO catalog(rowid,body) VALUES(1,'Standing desk height')");
  if (broken) db.run("INSERT INTO fact_sources VALUES(7,99)");
  db.close();
}

test("a query on a first-format archive upgrades it once, keeps a private backup and preserves identities", () => {
  const file = join(dir, "archive.sqlite");
  versionOneArchive(file);
  const store = new Store(file, true);
  try {
    expect(store.fact("7")).toMatchObject({ slug: "desk-height", session_slug: "standing-desk", timestamp: 4, sources: ["m2"] });
    expect(store.resolve("desk-notes")).toBe("s-raw" as SessionId);
    expect(store.facts(concepts(["elbow"]), { limit: 5 }).map(f => String(f.id))).toEqual(["7"]);
    expect(store.searchSessions(concepts(["ergonomics"]), { limit: 5 })).toMatchObject([{ id: "s-old" }]);
    expect(store.searchMessages(concepts(["105"]), { limit: 5 })).toMatchObject([{ entry: "m2" }]);
    expect(store.show("s-old" as SessionId, false).extraction_status).toBe("complete");
    expect(store.show("s-raw" as SessionId, false).extraction_status).toBe("none");
    expect(store.verify).toBeDefined();
  } finally { store.close(); }
  const backup = `${file}.v1.bak`;
  expect(existsSync(backup)).toBe(true);
  expect(statSync(backup).mode & 0o077).toBe(0);
  const db = new Database(file, { readonly: true });
  expect(db.query("PRAGMA user_version").get()).toEqual({ user_version: SCHEMA_VERSION });
  db.close();
  // Repeat opens are no-ops, and new facts continue after the highest old number.
  const again = new Store(file);
  try {
    expect(again.verify()).toMatchObject({ sessions: 2, facts: 1, messages: 2 });
    again.save({ id: SessionId.parse("s-raw"), project: "/home/reader", title: "Desk notes", created: 1, modified: 7, file: "x",
      messages: [] }, [], { summary: "s", tags: [], facts: [], models: [model] });
  } finally { again.close(); }
});

test("a failed upgrade leaves the archive in its earlier format", () => {
  const file = join(dir, "archive.sqlite");
  versionOneArchive(file, true);
  expect(() => new Store(file, true)).toThrow("broken references");
  const db = new Database(file, { readonly: true });
  expect(db.query("PRAGMA user_version").get()).toEqual({ user_version: 1 });
  expect(db.query("SELECT count(*) n FROM facts").get()).toEqual({ n: 1 });
  expect(db.query("SELECT count(*) n FROM catalog").get()).toEqual({ n: 1 });
  db.close();
});

test("an archive from a newer version is refused without changes", () => {
  const file = join(dir, "archive.sqlite");
  const db = new Database(file);
  db.exec(`PRAGMA user_version=${SCHEMA_VERSION + 1}`);
  db.close();
  expect(() => new Store(file, true)).toThrow("Update ompa");
});
