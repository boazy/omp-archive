import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Settings } from "../src/config";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import { type Embedder, openEmbedder } from "../src/embed-client";
import { installModel } from "../src/embed-model";
import { preserve } from "../src/preserve";
import { syncIndex } from "../src/semantic-index";
import { SemanticSearch } from "../src/semantic";
import { Store } from "../src/store";

/**
 * Runs the real pinned model. Offline CI skips this file. Enable it explicitly with
 * OMPA_REAL_MODEL_TEST=1; it then downloads the pinned public artifacts into a temporary cache
 * (or from OMPA_MODEL_BASE_URL, a mirror of the same files) and removes them afterwards.
 */
const enabled = process.env.OMPA_REAL_MODEL_TEST === "1";
const home = mkdtempSync(join(tmpdir(), "ompa-real-model-"));
const saved = { cache: process.env.XDG_CACHE_HOME, worker: process.env.OMPA_EMBED_WORKER };
const settings = Settings.parse({ embedding: { enabled: true } });
let embedder: Embedder;

const dot = (a: Float32Array, b: Float32Array) => a.reduce((s, x, i) => s + x * b[i], 0);

describe.skipIf(!enabled)("real multilingual-e5-small", () => {
  beforeAll(async () => {
    process.env.XDG_CACHE_HOME = home;
    delete process.env.OMPA_EMBED_WORKER;
    await installModel("multilingual-e5-small", "int8");
    embedder = await openEmbedder(settings);
  }, 600_000);

  afterAll(async () => {
    await embedder?.close();
    process.env.XDG_CACHE_HOME = saved.cache;
    if (saved.worker) process.env.OMPA_EMBED_WORKER = saved.worker;
    rmSync(home, { recursive: true, force: true });
  });

  test("vectors are finite, unit length, 384-dimensional and independent of batch composition", async () => {
    const text = "Entschieden für den Wasserkocher aus Edelstahl mit Temperaturwahl.";
    const [alone] = await embedder.embed("passage", [text]);
    const batch = await embedder.embed("passage", ["Booked the overnight train.", text, "Le Wi-Fi coupe dans la chambre."]);
    expect(alone.length).toBe(384);
    expect(Math.abs(dot(alone, alone) - 1)).toBeLessThan(1e-5);
    expect([...batch[1]]).toEqual([...alone]);
    const again = await openEmbedder(settings);
    try { expect([...(await again.embed("passage", [text]))[0]]).toEqual([...alone]); } finally { await again.close(); }
  });

  test("long passages become overlapping chunks and long questions one vector; nothing is cut off", async () => {
    const long = Array.from({ length: 700 }, (_, i) => `sentence ${i} about the garden shed`).join(". ");
    const [passage] = await embedder.embed("passage", [long]);
    expect(passage.length / 384).toBeGreaterThan(1);
    const [query] = await embedder.embed("query", [long]);
    expect(query.length).toBe(384);
  });

  test("a question matches its answer across languages and without shared words", async () => {
    const [q] = await embedder.embed("query", ["Which kettle material did I choose?"]);
    const docs = await embedder.embed("passage", [
      "Entschieden für den Wasserkocher aus Edelstahl mit Temperaturwahl.",
      "Booked the overnight train instead of flying.",
      "Restic takes a snapshot of the library to the NAS every night.",
    ]);
    const scores = docs.map(d => dot(q, d));
    expect(scores[0]).toBeGreaterThan(Math.max(scores[1], scores[2]));
  });

  test("a killed worker fails the pending request instead of hanging, and close ends the worker", async () => {
    const doomed = await openEmbedder(settings);
    const pending = doomed.embed("passage", [Array.from({ length: 3000 }, (_, i) => `w${i}`).join(" ")]);
    process.kill(doomed.pid, "SIGKILL");
    await expect(pending).rejects.toThrow("stopped unexpectedly");
    await doomed.close();
    const clean = await openEmbedder(settings);
    await clean.close();
    expect(() => process.kill(clean.pid, 0)).toThrow();
  });

  test("an archive syncs and answers a zero-keyword question with the local model", async () => {
    const store = new Store(":memory:");
    const at = new Date("2026-02-03T10:00:00").getTime();
    const messages: Message[] = [{ id: EntryId.parse("m1"), parent: null, role: "assistant", text: "noted", timestamp: at }];
    store.save({ id: SessionId.parse("s-real"), project: "/p", title: "Study", created: at, modified: at, file: "x", messages },
      await Promise.all(messages.map(m => preserve(m, Settings.parse({})))),
      { summary: "Study", tags: [], models: [ModelId.parse("example/small")], facts: [
        { kind: "user_action", status: "confirmed", subject: "Study armchair", content: "Ordered the blue fabric armchair with lumbar support.", sources: [EntryId.parse("m1")] },
        { kind: "finding", status: "confirmed", subject: "Backups", content: "Restic takes a snapshot every night.", sources: [EntryId.parse("m1")] },
      ] });
    const result = await syncIndex(store, settings, { open: () => openEmbedder(settings) });
    expect(result).toMatchObject({ generation: 1, embedded: 3, failed: 0 });
    const semantic = SemanticSearch.open(store, settings, { cache: true });
    try {
      const run = semantic.facts(await semantic.query("Which seat did I settle on?"), {}, 5);
      expect(store.factsByKey([run.hits[0].key])[0].subject).toBe("Study armchair");
    } finally { await semantic.close(); }
  });
});
