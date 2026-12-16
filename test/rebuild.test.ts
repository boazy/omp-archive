import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import { Settings } from "../src/config";
import { EntryId, InvalidReply, ModelId, SessionId, type Complete, type Conversation, type Message } from "../src/domain";
import type { Knowledge } from "../src/extract";
import type { ModelClient, Pricing } from "../src/models";
import { preserve, type SavedMessage } from "../src/preserve";
import { rebuildFacts } from "../src/rebuild";
import { Store } from "../src/store";

const settings = Settings.parse({});
const model = ModelId.parse("example/small");
const msg = (id: string, parent: string | null, role: Message["role"], text: string, timestamp: number): Message =>
  ({ id: EntryId.parse(id), parent: parent === null ? null : EntryId.parse(parent), role, text, timestamp });

let store: Store;
let out: string[];
let err: string[];
let spies: { mockRestore(): void }[] = [];
beforeEach(() => {
  store = new Store(":memory:");
  out = [];
  err = [];
  spies = [
    spyOn(console, "log").mockImplementation((line: string) => { out.push(line); }),
    spyOn(console, "error").mockImplementation((line: string) => { err.push(line); }),
  ];
});
afterEach(() => { store.close(); for (const spy of spies) spy.mockRestore(); });

// Entry IDs sort against archive order, as real OMP IDs do, so tree order must come from the archive.
async function seed(id: string, title: string, knowledge?: Knowledge, shortened = false) {
  const messages = [msg(`${id}-9`, null, "user", `Which ${title} should I pick?`, 1), msg(`${id}-1`, `${id}-9`, "assistant", `Pick the quiet ${title}.`, 2)];
  const saved: SavedMessage[] = await Promise.all(messages.map(m => preserve(m, settings)));
  if (shortened) saved[1] = { ...saved[1], preservation: "summarized", originalBytes: 99_999, shortenedBy: model };
  const conversation: Conversation = { id: SessionId.parse(id), project: "/p", title, created: 1, modified: 2, file: "gone.jsonl", messages };
  store.save(conversation, saved, knowledge);
}

const recommendation = (id: string, content: string): Knowledge => ({ summary: "s", tags: [], models: [model],
  facts: [{ kind: "recommendation", subject: "Pick", content, status: "proposed", sources: [EntryId.parse(`${id}-1`)] }] });

/** A client whose replies recommend "the quiet <title>", failing for titles listed in `fail`. */
function client(pricing: Pricing[], fail: string[] = [], calls: string[] = []): () => Promise<ModelClient> {
  const complete: Complete = async (_, input, decode) => {
    const request = JSON.parse(input);
    calls.push(request.title);
    if (fail.includes(request.title)) throw new InvalidReply("bad reply");
    const source = request.messages.find((m: { role: string }) => m.role === "assistant")?.id;
    const facts = source ? [{ ref: "f1", kind: "recommendation", subject: "Pick", content: `Pick the quiet ${request.title}.`, status: "proposed", sources: [source] }] : [];
    return { model, value: decode(JSON.stringify({ summary: `About ${request.title}`, tags: ["home"], facts })) };
  };
  return async () => ({ complete, pricing, inferenceFor: () => ({}), usage: { input: 0, output: 0, cost: 0 }, close() {} });
}

const priced: Pricing[] = [{ model, known: true, input: 1, output: 4 }, { model: ModelId.parse("example/backup"), known: true, input: 3, output: 9 }];

test("a dry run estimates sessions, requests, tokens and the most expensive input cost without changing anything", async () => {
  await seed("s-fan", "fan");
  await seed("s-heater", "heater", recommendation("s-heater", "Pick the quiet heater."), true);
  await rebuildFacts(store, { all: true }, settings, { dryRun: true, text: false, quiet: false }, client(priced));
  const report = JSON.parse(out[0]);
  expect(report).toMatchObject({ sessions: 2, requests: 2, shortenedMessages: 1, models: ["example/small", "example/backup"] });
  expect(report.estimatedInputCostUsd).toBeCloseTo(report.inputTokens * 3 / 1e6, 10);
  out.length = 0;
  await rebuildFacts(store, { all: true }, settings, { dryRun: true, text: true, quiet: false },
    client([{ model, known: false, input: 0, output: 0 }]));
  expect(out[0]).toContain("Cost unknown");
  expect(out[0]).toContain("1 message was shortened at import");
  expect(store.coverage().extraction).toMatchObject({ none: 1, complete: 1 });
});

test("rebuild needs no original files, keeps IDs of unchanged claims and skips current sessions", async () => {
  await seed("s-fan", "fan");
  await seed("s-heater", "heater", recommendation("s-heater", "Pick the quiet heater."));
  await seed("s-lamp", "lamp", recommendation("s-lamp", "An older claim about lamps."));
  store.save({ id: SessionId.parse("s-lamp"), project: "/p", title: "lamp", created: 1, modified: 3, file: "gone.jsonl", messages: [] },
    await Promise.all([msg("s-lamp-9", null, "user", "Which lamp should I pick?", 1), msg("s-lamp-1", "s-lamp-9", "assistant", "Pick the quiet lamp.", 2)]
      .map(m => preserve(m, settings))));
  const calls: string[] = [];
  await rebuildFacts(store, { outdated: true }, settings, { dryRun: false, text: false, quiet: false }, client(priced, [], calls));
  expect(calls.sort()).toEqual(["fan", "lamp"]);
  expect(out.map(line => JSON.parse(line))).toEqual([
    { session: "s-fan", slug: "fan-notes", facts: 1, kept: 0, added: 1, retired: 0 },
    { session: "s-lamp", slug: "lamp-notes", facts: 1, kept: 0, added: 1, retired: 1 },
  ]);
  expect(store.fact("lamp-notes/pick").retired).toBeNumber();
  expect(store.coverage().extraction).toMatchObject({ complete: 3 });
  // Rebuilding a current session again keeps every fact's ID.
  out.length = 0;
  await rebuildFacts(store, { session: SessionId.parse("s-heater") }, settings, { dryRun: false, text: true, quiet: false }, client(priced));
  expect(out).toEqual(["Rebuilt heater-notes: 1 fact (1 kept, 0 new, 0 retired)"]);
  expect(String(store.fact("heater-notes/pick").id)).toBe("1");
});

test("a failed session keeps its facts, is marked failed, and --failed retries only it", async () => {
  await seed("s-fan", "fan", recommendation("s-fan", "Keep the old fan claim."));
  await seed("s-heater", "heater");
  await expect(rebuildFacts(store, { all: true }, settings, { dryRun: false, text: true, quiet: true }, client(priced, ["fan"])))
    .rejects.toThrow("1 session could not be rebuilt");
  expect(store.fact("fan-notes/pick")).toMatchObject({ content: "Keep the old fan claim.", retired: null });
  expect(store.coverage().extraction).toMatchObject({ failed: 1, complete: 1 });
  expect(err.join("\n")).toContain("[1/2] fan-notes: fact extraction failed");
  expect(err.join("\n")).not.toContain("quiet fan");
  const calls: string[] = [];
  await rebuildFacts(store, { failed: true }, settings, { dryRun: false, text: true, quiet: true }, client(priced, [], calls));
  expect(calls).toEqual(["fan"]);
  expect(store.coverage().extraction).toMatchObject({ complete: 2 });
});
