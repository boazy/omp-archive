import { afterAll, beforeEach, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { existsSync, mkdtempSync, readdirSync, rmSync, truncateSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Settings } from "../src/config";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import { type Embedder, openEmbedder } from "../src/embed-client";
import type { Fact } from "../src/extract";
import { preserve } from "../src/preserve";
import { Catalog, clearIndex, indexDir, indexStatus, IndexUnavailable, openReader, planSync, pruneIndex, syncIndex, verifyIndex } from "../src/semantic-index";
import { fuse, SemanticSearch } from "../src/semantic";
import { Store } from "../src/store";

const home = mkdtempSync(join(tmpdir(), "ompa-semantic-"));
process.env.XDG_CACHE_HOME = home;
process.env.OMPA_EMBED_WORKER = join(import.meta.dir, "fixtures/fake-worker.ts");
afterAll(() => rmSync(home, { recursive: true, force: true }));

const settings = Settings.parse({ embedding: { enabled: true, index: { batchSize: 2 } }, search: { semantic: { minSimilarity: 0 } } });
const model = ModelId.parse("example/small");
const day = (d: string) => new Date(`${d}T12:00:00`).getTime();

/** Counts texts sent for inference across every embedder a run opens. */
function counting(fail?: (call: number) => Error | undefined) {
  const counter = { texts: 0, opens: 0, calls: 0 };
  const open = async (): Promise<Embedder> => {
    counter.opens++;
    const inner = await openEmbedder(settings);
    return {
      ...inner, profile: inner.profile, profileHash: inner.profileHash, dimensions: inner.dimensions, loadMs: inner.loadMs,
      async embed(kind, texts) {
        const error = fail?.(++counter.calls);
        if (error) throw error;
        counter.texts += texts.length;
        return inner.embed(kind, texts);
      },
      close: () => inner.close(),
    };
  };
  return { counter, open };
}

type F = [kind: Fact["kind"], subject: string, content: string, when: string, status?: Fact["status"]];

async function archive(sessions: Record<string, F[]>, store = new Store(":memory:")) {
  for (const [id, facts] of Object.entries(sessions)) {
    const messages: Message[] = facts.map(([, , , when], i) => ({
      id: EntryId.parse(`m${i}`), parent: i ? EntryId.parse(`m${i - 1}`) : null, role: "assistant", text: `note ${i}`, timestamp: day(when),
    }));
    store.save({ id: SessionId.parse(id), project: "/work/example", title: `${id} notes`, created: messages[0].timestamp,
      modified: messages.at(-1)!.timestamp, file: "x.jsonl", messages }, await Promise.all(messages.map(m => preserve(m, Settings.parse({})))),
    { summary: `${id} summary`, tags: [], models: [model],
      facts: facts.map(([kind, subject, content, , status], i) => ({ kind, status: status ?? "confirmed", subject, content, sources: [EntryId.parse(`m${i}`)] })) });
  }
  return store;
}

const furniture: Record<string, F[]> = {
  "s-office": [
    ["user_action", "Office seating", "Purchased the blue fabric armchair for the study.", "2026-03-10"],
    ["recommendation", "Desk lamp", "A warm desk lamp would reduce glare.", "2026-03-11", "proposed"],
  ],
  "s-kitchen": [
    ["user_choice", "Kettle", "Picked the steel kettle with a temperature dial.", "2026-01-05"],
    ["finding", "Backups", "Nightly backups run at two in the morning.", "2026-01-06"],
  ],
};

async function search(store: Store, question: string, filters = {}, limit = 5, options = settings) {
  const semantic = SemanticSearch.open(store, options, { cache: false, open: counting().open });
  try {
    const run = semantic.facts(await semantic.query(question), filters, limit);
    return { run, ids: store.factsByKey(run.hits.map(h => h.key)).map(f => f.subject) };
  } finally { await semantic.close(); }
}

beforeEach(() => { clearIndex(); });

test("semantic retrieval finds a fact that shares no word with the question", async () => {
  const store = await archive(furniture);
  const { counter, open } = counting();
  const result = await syncIndex(store, settings, { open });
  expect(result.generation).toBe(1);
  expect(result.documents).toEqual({ facts: 4, sessions: 2 });
  expect(counter.texts).toBe(6);
  // "seat" and "bought" are not in the fact; "seating" and "purchased" are only concept neighbours.
  expect(store.facts([[["seat"]], [["bought"]]], { limit: 5 })).toEqual([]);
  const { ids, run } = await search(store, "which seat was bought");
  expect(ids[0]).toBe("Office seating");
  expect(run.inScope).toBe(4);
  expect(run.indexed).toBe(4);
  // Nearest neighbours always exist; a calibrated floor turns weak ones away.
  const strict = Settings.parse({ ...settings, search: { ...settings.search, semantic: { ...settings.search.semantic, minSimilarity: 0.99 } } });
  const none = await search(store, "which seat was bought", {}, 5, strict);
  expect(none.ids).toEqual([]);
  expect(none.run.weak).toBe(4);
});

test("filters apply before ranking, so out-of-scope neighbours never displace in-scope matches", async () => {
  // Fifty close neighbours outside the date range, and one weaker match inside it.
  const crowd: F[] = Array.from({ length: 50 }, (_, i) => ["user_action", `Chair ${i}`, `Ordered stool number ${i}.`, "2025-06-01"]);
  const store = await archive({ ...furniture, "s-crowd": crowd });
  await syncIndex(store, settings, { open: counting().open });
  const { ids, run } = await search(store, "which chair did I order", { since: day("2026-01-01") - 43_200_000 }, 3);
  expect(run.inScope).toBe(4);
  expect(ids[0]).toBe("Office seating");
  expect(ids.every(s => !s.startsWith("Chair "))).toBe(true);
  const kinds = await search(store, "which chair did I order", { kinds: ["user_choice"] }, 3);
  expect(kinds.ids).toEqual(["Kettle"]);
});

test("unchanged, metadata-only and reworded documents need inference only for new text", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: counting().open });
  const again = counting();
  const unchanged = await syncIndex(store, settings, { open: again.open });
  expect(unchanged.upToDate).toBe(true);
  expect(again.counter.opens).toBe(0);
  // A new session repeating a known fact text reuses its vector; only its session text is new.
  await archive({ "s-copy": [["user_action", "Office seating", "Purchased the blue fabric armchair for the study.", "2026-04-01"]] }, store);
  const copy = counting();
  const result = await syncIndex(store, settings, { open: copy.open });
  expect(copy.counter.texts).toBe(1);
  expect(result.generation).toBe(2);
  expect(planSync(store, settings).upToDate).toBe(true);
});

test("a reworded fact is never returned with its old vector, and a removed fact leaves no ghost", async () => {
  const file = join(home, "archive.sqlite");
  rmSync(file, { force: true });
  const store = await archive(furniture, new Store(file));
  await syncIndex(store, settings, { open: counting().open });
  const raw = new Database(file);
  raw.run("UPDATE facts SET content='Returned the parcel to the shop.' WHERE subject='Office seating'");
  raw.run("UPDATE facts SET retired=1 WHERE subject='Kettle'");
  raw.close();
  const before = await search(store, "which seat was bought");
  expect(before.ids).not.toContain("Office seating");
  expect(before.ids).not.toContain("Kettle");
  expect(before.run.stale).toBe(1);
  expect(indexStatus(store, settings).pending).toBe(1);
  await syncIndex(store, settings, { open: counting().open });
  const after = await search(store, "which seat was bought");
  expect(after.run.stale).toBe(0);
  expect(after.run.inScope).toBe(3);
  expect(indexStatus(store, settings).pending).toBe(0);
  store.close();
});

test("an interrupted sync keeps the published generation and resumes without repeating inference", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: counting().open });
  await archive({ "s-more": [
    ["finding", "Hang", "The editor froze when saving large files.", "2026-05-01"],
    ["finding", "Power", "The electricity bill fell after the timer change.", "2026-05-02"],
    ["decision", "Storage", "Moved the notes to a local database.", "2026-05-03"],
  ] }, store);
  // The first batch succeeds; then the worker dies and cannot start again.
  let calls = 0;
  const broken = async (): Promise<Embedder> => {
    if (++calls > 1) throw new Error("Cannot load the embedding model: synthetic");
    const inner = await counting().open();
    let n = 0;
    return { ...inner, embed: async (kind, texts) => { if (++n > 1) throw new Error("The embedding worker stopped unexpectedly (exit code 3)"); return inner.embed(kind, texts); } };
  };
  await expect(syncIndex(store, settings, { open: broken })).rejects.toThrow("Cannot load");
  const catalog = Catalog.open(true)!;
  expect(catalog.active()!.id).toBe(1);
  catalog.close();
  expect(indexStatus(store, settings).interrupted).toBe(2);
  const resume = counting();
  const result = await syncIndex(store, settings, { open: resume.open });
  expect(resume.counter.texts).toBe(2);
  expect(result.generation).toBe(2);
  expect(indexStatus(store, settings).coverage!.facts).toEqual({ indexed: 7, total: 7 });
});

test("a document that cannot be embedded is left out and reported, and the worker crash does not stop the sync", async () => {
  const store = await archive({ ...furniture, "s-bad": [
    ["finding", "Odd", "FAIL-ITEM in this text", "2026-02-01"],
    ["finding", "Crash", "CRASH-WORKER in this text", "2026-02-02"],
  ] });
  const result = await syncIndex(store, settings, { open: counting().open });
  expect(result.failed).toBe(2);
  expect(result.generation).toBe(1);
  const status = indexStatus(store, settings);
  expect(status.failures.count).toBe(2);
  expect(status.coverage!.facts).toEqual({ indexed: 4, total: 6 });
  expect((await search(store, "which seat was bought")).ids[0]).toBe("Office seating");
});

test("an index built for another archive, a missing file or a damaged file is never searched", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: counting().open });
  const other = await archive({ "s-elsewhere": furniture["s-office"] });
  expect(() => openReader(settings, other.identity())).toThrow("different archive");
  const catalog = Catalog.open(true)!;
  const file = join(indexDir(), catalog.active()!.file);
  catalog.close();
  truncateSync(file, 200);
  expect(() => openReader(settings, store.identity())).toThrow(IndexUnavailable);
  expect(verifyIndex().problems.length).toBeGreaterThan(0);
  rmSync(file);
  expect(() => openReader(settings, store.identity())).toThrow("missing");
  // A sync replaces the broken generation.
  await syncIndex(store, settings, { open: counting().open, rebuild: { precision: "int8" } });
  expect(verifyIndex().problems).toEqual([]);
});

test("precision changes reuse vectors only when converting down", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: counting().open, rebuild: { precision: "fp32" } });
  const down = counting();
  const int8 = await syncIndex(store, settings, { open: down.open, rebuild: { precision: "int8" } });
  expect(down.counter.texts).toBe(0);
  expect(int8.precision).toBe("int8");
  const up = counting();
  await syncIndex(store, settings, { open: up.open, rebuild: { precision: "fp16" } });
  expect(up.counter.texts).toBe(6);
  // A plain sync keeps the precision of the current generation.
  expect(planSync(store, settings).precision).toBe("fp16");
  expect((await search(store, "which seat was bought")).ids[0]).toBe("Office seating");
});

test("one writer at a time; pruning keeps generations that readers still map", async () => {
  const store = await archive(furniture);
  await syncIndex(store, settings, { open: counting().open });
  const reader = openReader(settings, store.identity());
  const lock = new Database(join(indexDir(), "writer.lock"));
  lock.exec("BEGIN EXCLUSIVE");
  await expect(syncIndex(store, settings, { open: counting().open })).rejects.toThrow("Another embedding sync");
  lock.close();
  for (const precision of ["fp16", "fp32", "int8"] as const) await syncIndex(store, settings, { open: counting().open, rebuild: { precision } });
  pruneIndex(settings, 90);
  const files = readdirSync(indexDir()).filter(f => f.endsWith(".vec"));
  expect(files).toContain("gen-000001.vec");
  expect(files).toContain("gen-000004.vec");
  expect(files.length).toBe(2);
  reader.close();
  pruneIndex(settings, 90);
  expect(readdirSync(indexDir()).filter(f => f.endsWith(".vec"))).toEqual(["gen-000004.vec"]);
});

test("a dry run neither infers nor writes", async () => {
  const store = await archive(furniture);
  const { counter, open } = counting();
  const plan = await syncIndex(store, settings, { open, dryRun: true });
  expect(plan.embed).toBe(6);
  expect(counter.opens).toBe(0);
  expect(existsSync(indexDir())).toBe(false);
});

test("long documents are split into chunks that collapse to one result, and equal scores tie by ID", async () => {
  const long = Array.from({ length: 120 }, (_, i) => `filler${i}`).join(" ") + " the armchair was finally purchased";
  const store = await archive({ "s-long": [
    ["user_action", "Long note", long, "2026-03-01"],
    ["user_action", "Stool", "Ordered a stool.", "2026-03-02"],
    ["user_action", "Stool", "Ordered a stool.", "2026-03-03"],
  ] });
  await syncIndex(store, settings, { open: counting().open });
  const reader = openReader(settings, store.identity());
  // The long fact has several chunks; the twins share one vector; the session has one more.
  const chunks = reader.file.docs.factKeys.length - 2;
  expect(chunks).toBeGreaterThan(1);
  expect(reader.file.header.rows).toBe(chunks + 1 + 1);
  reader.close();
  const semantic = SemanticSearch.open(store, settings, { cache: false, open: counting().open });
  const run = semantic.facts(await semantic.query("which seat was bought"), {}, 10);
  await semantic.close();
  expect(run.hits.length).toBe(3);
  const twins = run.hits.filter(h => h.key !== run.hits.find(x => store.factsByKey([x.key])[0].subject === "Long note")!.key);
  expect(twins[0].similarity).toBe(twins[1].similarity);
  expect(twins[0].key).toBeLessThan(twins[1].key);
  expect(Math.abs(run.hits.indexOf(twins[0]) - run.hits.indexOf(twins[1]))).toBe(1);
});

test("weighted reciprocal rank fusion keeps strong single-channel evidence near the top", () => {
  const keyword = ["a", "b", "c", "d", "e"];
  const semantic = ["x", "c", "b", "y"];
  const fused = fuse([{ keys: keyword, weight: 1 }, { keys: semantic, weight: 1 }], 60);
  expect(fused[0].key).toBe("b");
  expect(fused[0].score).toBeCloseTo(1 / 62 + 1 / 63, 10);
  expect(fused.find(f => f.key === "x")!.ranks).toEqual([null, 1]);
  // With a head of 3, the semantic-only best match is kept within it.
  const head = fuse([{ keys: keyword, weight: 1 }, { keys: semantic, weight: 1 }], 60, 3, 1).slice(0, 3).map(f => f.key);
  expect(head).toContain("x");
  expect(head).toContain("a");
});
