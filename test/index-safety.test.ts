import { afterAll, beforeEach, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Settings } from "../src/config";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import { type Embedder, openEmbedder } from "../src/embed-client";
import type { Fact } from "../src/extract";
import { preserve } from "../src/preserve";
import { Catalog, clearIndex, IndexIncomplete, indexDir, indexStatus, IndexUnavailable, openReader, pruneIndex, syncIndex, verifyIndex } from "../src/semantic-index";
import { Store } from "../src/store";
import { VectorFile } from "../src/vectors";

const home = mkdtempSync(join(tmpdir(), "ompa-index-safety-"));
const saved = { cache: process.env.XDG_CACHE_HOME, worker: process.env.OMPA_EMBED_WORKER };
process.env.XDG_CACHE_HOME = home;
process.env.OMPA_EMBED_WORKER = join(import.meta.dir, "fixtures/fake-worker.ts");
afterAll(() => {
  if (saved.cache === undefined) delete process.env.XDG_CACHE_HOME;
  else process.env.XDG_CACHE_HOME = saved.cache;
  if (saved.worker === undefined) delete process.env.OMPA_EMBED_WORKER;
  else process.env.OMPA_EMBED_WORKER = saved.worker;
  rmSync(home, { recursive: true, force: true });
});

const settings = Settings.parse({ embedding: { enabled: true, index: { batchSize: 2 } }, search: { semantic: { minSimilarity: 0 } } });
const model = ModelId.parse("example/small");
const day = (d: string) => new Date(`${d}T12:00:00`).getTime();

/** Counts texts sent for inference; texts matching `fail` are rejected like a worker error for that request. */
function embedder(fail?: RegExp) {
  const counter = { texts: 0 };
  const open = async (): Promise<Embedder> => {
    const inner = await openEmbedder(settings);
    return {
      ...inner,
      async embed(kind, texts) {
        if (fail && texts.some(t => fail.test(t))) throw new Error("synthetic failure");
        counter.texts += texts.length;
        return inner.embed(kind, texts);
      },
      close: () => inner.close(),
    };
  };
  return { counter, open };
}

type F = [kind: Fact["kind"], subject: string, content: string, when: string];

async function archive(sessions: Record<string, F[]>, store = new Store(":memory:")) {
  for (const [id, facts] of Object.entries(sessions)) {
    const messages: Message[] = facts.map(([, , , when], i) => ({
      id: EntryId.parse(`m${i}`), parent: i ? EntryId.parse(`m${i - 1}`) : null, role: "assistant", text: `note ${i}`, timestamp: day(when),
    }));
    store.save({ id: SessionId.parse(id), project: "/work/example", title: `${id} notes`, created: messages[0].timestamp,
      modified: messages.at(-1)!.timestamp, file: "x.jsonl", messages }, await Promise.all(messages.map(m => preserve(m, Settings.parse({})))),
    { summary: `${id} summary`, tags: [], models: [model],
      facts: facts.map(([kind, subject, content], i) => ({ kind, status: "confirmed", subject, content, sources: [EntryId.parse(`m${i}`)] })) });
  }
  return store;
}

const furniture: Record<string, F[]> = {
  "s-office": [
    ["user_action", "Office seating", "Purchased the blue fabric armchair for the study.", "2026-03-10"],
    ["recommendation", "Desk lamp", "A warm desk lamp would reduce glare.", "2026-03-11"],
  ],
  "s-kitchen": [
    ["user_choice", "Kettle", "Picked the steel kettle with a temperature dial.", "2026-01-05"],
    ["finding", "Backups", "Nightly backups run at two in the morning.", "2026-01-06"],
  ],
};

function activeFile() {
  const catalog = Catalog.open(true)!;
  try { return join(indexDir(), catalog.active()!.file); } finally { catalog.close(); }
}

function leases() {
  const catalog = Catalog.open(true)!;
  try { return catalog.db.query<{ n: number }, []>("SELECT count(*) n FROM readers").get()!.n; } finally { catalog.close(); }
}

/** Runs SQL against the catalog behind ompa's back. */
function tamper(sql: string) {
  const db = new Database(join(indexDir(), "index.sqlite"));
  try { db.exec(sql); } finally { db.close(); }
}

beforeEach(() => {
  clearIndex();
  rmSync(indexDir(), { recursive: true, force: true });
});

test("a failed precision upgrade keeps the current generation and resumes from its checkpoints", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  const failing = embedder(/armchair/);
  const error = await syncIndex(store, settings, { open: failing.open, rebuild: { precision: "fp16" } }).catch(e => e);
  expect(error).toBeInstanceOf(IndexIncomplete);
  expect((error as IndexIncomplete).result.failed).toBe(1);
  const reader = openReader(settings, store.identity());
  expect(reader.generation).toBe(1);
  expect(reader.precision).toBe("int8");
  reader.close();
  const status = indexStatus(store, settings);
  expect(status.problem).toBeUndefined();
  expect(status.coverage!.facts).toEqual({ indexed: 4, total: 4 });
  expect(status.failures.count).toBe(1);
  expect(status.interrupted).toBe(5);
  const resume = embedder();
  const result = await syncIndex(store, settings, { open: resume.open, rebuild: { precision: "fp16" } });
  expect(resume.counter.texts).toBe(1);
  expect(result.generation).toBe(2);
  expect(result.precision).toBe("fp16");
  expect(indexStatus(store, settings).failures.count).toBe(0);
  expect(verifyIndex(settings).problems).toEqual([]);
});

test("an intervening maintenance sync and prune preserve the progress of a failed upgrade", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  const rebuild = { precision: "fp32" } as const;
  await expect(syncIndex(store, settings, { open: embedder(/armchair/).open, rebuild })).rejects.toBeInstanceOf(IndexIncomplete);
  await archive({ "s-new": [["finding", "Clock", "Replaced the battery.", "2026-04-01"]] }, store);
  const routine = await syncIndex(store, settings, { open: embedder().open });
  expect(routine).toMatchObject({ precision: "int8", generation: 2, embedded: 2 });
  pruneIndex(settings, 90, store);
  expect(indexStatus(store, settings).interrupted).toBe(5);
  const resume = embedder();
  await syncIndex(store, settings, { open: resume.open, rebuild });
  // Only the failed document plus the new fact and session require inference.
  expect(resume.counter.texts).toBe(3);
  expect(indexStatus(store, settings)).toMatchObject({ interrupted: 0, generation: { precision: "fp32" } });
  store.close();
});

test("a new document that fails is left out without losing what is indexed", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  await archive({ "s-bad": [["finding", "Odd", "FAIL-ITEM in this text", "2026-02-01"]] }, store);
  const result = await syncIndex(store, settings, { open: embedder().open });
  expect(result.failed).toBe(1);
  expect(result.generation).toBe(2);
  expect(indexStatus(store, settings).coverage!.facts).toEqual({ indexed: 4, total: 5 });
});

test("same-size damage to the file is caught before searching, and a sync replaces it", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  const file = activeFile();
  const opened = VectorFile.open(file, "buffered");
  const [vectors] = opened.header.sections.vectors;
  opened.close();
  const bytes = readFileSync(file);
  bytes[vectors + 10] ^= 0x01;
  writeFileSync(file, bytes);
  expect(statSync(file).size).toBe(bytes.byteLength);
  expect(() => openReader(settings, store.identity())).toThrow(IndexUnavailable);
  expect(() => openReader(settings, store.identity())).toThrow("checksum");
  expect(leases()).toBe(0);
  expect(verifyIndex(settings).problems.join("\n")).toContain("checksum");
  const status = indexStatus(store, settings);
  expect(status.problem).toContain("checksum");
  expect(status.coverage!.facts.indexed).toBe(0);
  const again = embedder();
  const result = await syncIndex(store, settings, { open: again.open });
  expect(again.counter.texts).toBe(6);
  expect(result.generation).toBe(2);
  expect(verifyIndex(settings).problems).toEqual([]);
});

test("a catalog that disagrees with the file on rows, text hashes or dimensions is never trusted", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  const cases = [
    "UPDATE documents SET row=(SELECT max(row) FROM documents) - row WHERE kind='fact'",
    "UPDATE documents SET text_hash=(SELECT max(text_hash) FROM documents) WHERE kind='session'",
    "UPDATE documents SET text_hash='0123456789abcdef0123456789abcdef' WHERE row=0",
    "UPDATE generations SET dimensions=dimensions+1",
    "UPDATE generations SET file='../outside.vec'",
  ];
  for (const sql of cases) {
    tamper(sql);
    expect(() => openReader(settings, store.identity())).toThrow(IndexUnavailable);
    expect(verifyIndex(settings).problems.length).toBeGreaterThan(0);
    expect(indexStatus(store, settings).problem).toBeDefined();
    // Start over for the next case.
    clearIndex();
    await syncIndex(store, settings, { open: embedder().open });
  }
});

test("sync, prune and clear delete only files ompa names, and never outside the index directory", async () => {
  const store = await archive(furniture);
  mkdirSync(join(indexDir(), "keep"), { recursive: true });
  const sentinels = ["notes.txt", "gen-1.vec", "report.tmp-123", "gen-000009.vec.bak"].map(f => join(indexDir(), f));
  for (const f of sentinels) writeFileSync(f, "sentinel");
  const outside = join(home, "outside.vec");
  writeFileSync(outside, "sentinel");
  await syncIndex(store, settings, { open: embedder().open });
  await syncIndex(store, settings, { open: embedder().open, rebuild: { precision: "fp16" } });
  // A catalog row naming a file outside the directory is dropped without deleting that file.
  tamper("UPDATE generations SET file='../outside.vec' WHERE state='retired'");
  pruneIndex(settings, 90, store);
  expect(existsSync(outside)).toBe(true);
  expect(readdirSync(indexDir()).filter(f => f.startsWith("gen-0") && f.endsWith(".vec"))).toEqual(["gen-000002.vec"]);
  expect(clearIndex()).toBe(true);
  for (const f of [...sentinels, join(indexDir(), "keep")]) expect(existsSync(f)).toBe(true);
  expect(readdirSync(indexDir()).sort()).toEqual(["gen-000009.vec.bak", "gen-1.vec", "keep", "notes.txt", "report.tmp-123"]);
});

test("a catalog file ompa did not write is never converted, and its tables survive", async () => {
  const store = await archive(furniture);
  mkdirSync(indexDir(), { recursive: true });
  const file = join(indexDir(), "index.sqlite");
  const foreign = new Database(file);
  foreign.exec("CREATE TABLE sentinel(x); INSERT INTO sentinel VALUES(1)");
  foreign.close();
  await expect(syncIndex(store, settings, { open: embedder().open })).rejects.toThrow("not an ompa semantic index");
  expect(() => openReader(settings, store.identity())).toThrow(IndexUnavailable);
  expect(indexStatus(store, settings).problem).toContain("not an ompa semantic index");
  expect(verifyIndex().problems.length).toBe(1);
  expect(() => pruneIndex(settings, 90)).toThrow("not an ompa semantic index");
  const after = new Database(file);
  expect(after.query("SELECT x FROM sentinel").values()).toEqual([[1]]);
  // A newer format is refused too.
  after.exec("DROP TABLE sentinel; CREATE TABLE meta(key, value); PRAGMA user_version=99");
  after.close();
  await expect(syncIndex(store, settings, { open: embedder().open })).rejects.toThrow("newer version");
  // An explicit clear starts over.
  clearIndex();
  expect((await syncIndex(store, settings, { open: embedder().open })).generation).toBe(1);
});

test("an older catalog format is replaced along with its files", async () => {
  const store = await archive(furniture);
  mkdirSync(indexDir(), { recursive: true });
  const old = new Database(join(indexDir(), "index.sqlite"));
  old.exec("CREATE TABLE generations(id INTEGER PRIMARY KEY, file TEXT); CREATE TABLE meta(key, value); PRAGMA user_version=1");
  old.close();
  writeFileSync(join(indexDir(), "gen-000001.vec"), "an old generation");
  expect(indexStatus(store, settings).problem).toContain("older format");
  const result = await syncIndex(store, settings, { open: embedder().open });
  expect(result.generation).toBe(1);
  expect(verifyIndex(settings).problems).toEqual([]);
});

test("clearing an incomplete catalog still honors surviving reader leases", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  const file = activeFile();
  const reader = openReader(settings, store.identity());
  try {
    tamper("DROP TABLE queries");
    expect(() => openReader(settings, store.identity())).toThrow("queries");
    expect(clearIndex()).toBe(true);
    expect(existsSync(file)).toBe(true);
    expect(leases()).toBe(1);
  } finally {
    reader.close();
    store.close();
  }
  expect(pruneIndex(settings, 90).generations).toBe(1);
  expect(existsSync(file)).toBe(false);
});

test("leases: dead readers are forgotten, failed opens leave none, and clear keeps files live readers map", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  await syncIndex(store, settings, { open: embedder().open, rebuild: { precision: "fp16" } });
  tamper("INSERT INTO readers VALUES('dead', 999999999, 1, 0)");
  expect(pruneIndex(settings, 90).generations).toBe(1);
  expect(leases()).toBe(0);
  // A reader without write access to the catalog searches without a lease; the writer keeps one retired generation for it.
  const catalogFile = join(indexDir(), "index.sqlite");
  chmodSync(catalogFile, 0o444);
  const unleased = openReader(settings, store.identity());
  chmodSync(catalogFile, 0o600);
  expect(leases()).toBe(0);
  await syncIndex(store, settings, { open: embedder().open, rebuild: { precision: "int8" } });
  expect(existsSync(join(indexDir(), "gen-000002.vec"))).toBe(true);
  unleased.close();
  // A leased reader keeps its file through a clear, and the index is otherwise gone.
  const reader = openReader(settings, store.identity());
  const vector = reader.file.vector(0);
  expect(leases()).toBe(1);
  expect(clearIndex()).toBe(true);
  expect(() => openReader(settings, store.identity())).toThrow("no semantic index yet");
  expect(reader.file.score(vector, Int32Array.of(0))[0]).toBeGreaterThan(0.9);
  reader.close();
  reader.close();
  expect(leases()).toBe(0);
  pruneIndex(settings, 90);
  expect(readdirSync(indexDir()).filter(f => f.endsWith(".vec"))).toEqual([]);
  clearIndex();
  expect(existsSync(indexDir())).toBe(false);
});

test("failures of texts the archive no longer holds are not reported and are dropped by sync and prune", async () => {
  const path = join(home, "failures.sqlite");
  rmSync(path, { force: true });
  const store = await archive({ ...furniture, "s-bad": [["finding", "Odd", "FAIL-ITEM one", "2026-02-01"], ["finding", "Odder", "FAIL-ITEM two", "2026-02-02"]] }, new Store(path));
  await syncIndex(store, settings, { open: embedder().open });
  expect(indexStatus(store, settings).failures.count).toBe(2);
  const raw = new Database(path);
  raw.run("UPDATE facts SET retired=1 WHERE subject='Odd'");
  const count = () => {
    const catalog = Catalog.open(true)!;
    try { return catalog.db.query<{ n: number }, []>("SELECT count(*) n FROM failures").get()!.n; } finally { catalog.close(); }
  };
  expect(indexStatus(store, settings).failures.count).toBe(1);
  expect(count()).toBe(2);
  await syncIndex(store, settings, { open: embedder().open });
  expect(count()).toBe(1);
  raw.run("UPDATE facts SET retired=1 WHERE subject='Odder'");
  raw.close();
  expect(indexStatus(store, settings).failures.count).toBe(0);
  expect(pruneIndex(settings, 90, store).failures).toBe(1);
  expect(count()).toBe(0);
  store.close();
});

test("clear and sync wait for no one: a held writer lock refuses them", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: embedder().open });
  const lock = new Database(join(indexDir(), "writer.lock"));
  lock.exec("BEGIN EXCLUSIVE");
  expect(() => clearIndex()).toThrow("Another embedding sync");
  expect(() => pruneIndex(settings, 90)).toThrow("Another embedding sync");
  lock.close();
  expect(clearIndex()).toBe(true);
  expect(existsSync(indexDir())).toBe(false);
});
