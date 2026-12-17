import { expect, test } from "bun:test";
import { Settings } from "../src/config";
import { EntryId, ModelId, SessionId, type Conversation, type Message } from "../src/domain";
import { extract, type Fact } from "../src/extract";
import { preserve } from "../src/preserve";
import { concepts } from "../src/query";
import { Store } from "../src/store";

const settings = Settings.parse({});
const model = ModelId.parse("example/small");
const question: Message = { id: EntryId.parse("q"), role: "user", timestamp: 1, parent: null, text: "Which database?" };
const advice: Message = { id: EntryId.parse("a"), role: "advisor", timestamp: 2, parent: question.id, text: "Try postgres", severity: "concern", model };
const chosen: Message = { id: EntryId.parse("b"), role: "assistant", timestamp: 3, parent: advice.id, text: "Use SQLite", model, effort: "high" };
const sibling: Message = { id: EntryId.parse("c"), role: "assistant", timestamp: 4, parent: question.id, text: "Explore DuckDB" };
const conversation: Conversation = {
  id: SessionId.parse("abc-123"), project: "/example", title: "Storage choices", created: 1, modified: 4,
  file: "example.jsonl", messages: [question, advice, chosen, sibling],
};

for (const size of [16385, 32768]) {
  test(`inline payload at ${size} bytes remains byte-for-byte intact`, async () => {
    const text = "data:image/jpeg;base64,".padEnd(size, "x");
    const saved = await preserve({ ...chosen, text }, settings);
    expect(saved.text).toBe(text);
    expect(saved.preservation).toBe("verbatim");
  });
}

test("remove oversized inline material before any model invocation", async () => {
  const text = "Keep me. data:image/png;base64,".padEnd(32769, "x");
  const record = await preserve({ ...chosen, text }, settings);
  expect(record.text).toBe("Keep me. [inline data removed]");
  expect(record.preservation).toBe("cleaned");
  expect(record.originalBytes).toBe(32769);
});

test("oversized UTF-8 text is shortened after cleanup and never silently clipped", async () => {
  const text = "data:image/png;base64,AA== " + "界".repeat(11000);
  const saved = await preserve({ ...chosen, text }, settings, async (_, input, decode) => {
    expect(input).not.toContain("base64");
    expect(input.endsWith("界")).toBe(true);
    return { value: decode("The boundary"), model };
  });
  expect(saved).toMatchObject({ preservation: "summarized", shortenedBy: model, text: "The boundary" });
  await expect(preserve({ ...chosen, text }, settings)).rejects.toThrow("disabled");
  await expect(preserve({ ...chosen, text }, settings, async (_, __, decode) => ({ value: decode(text), model }))).rejects.toThrow("size check");
});

test("a custom cap applies to UTF-8 bytes and chunks preserve code points", async () => {
  const config = Settings.parse({ maxMessageBytes: 128, extraction: { chunkBytes: 1024 } });
  const original = "界".repeat(560);
  const pieces: string[] = [];
  const saved = await preserve({ ...question, text: original }, config, async (_, part, decode) => {
    pieces.push(part);
    return { value: decode("short"), model };
  });
  expect(pieces.join("")).toBe(original);
  expect(saved.text).toBe("short\nshort");
});

const decision: Fact = { kind: "decision", content: "SQLite", subject: "Storage", sources: [chosen.id], status: "confirmed" };
const evidence = { summary: "Kept SQLite for embedded use.", tags: ["local"], facts: [decision], models: [model] };
// Model replies number their facts so that relations can refer to them.
const reply = (k: { facts: Fact[] }) => JSON.stringify({ ...k, facts: k.facts.map((f, i) => ({ ...f, ref: `f${i + 1}` })) });

test("decision claims are accepted only for exclusively assistant citations", async () => {
  const facts = [[question.id], [advice.id], [advice.id, chosen.id], [chosen.id]].map(sources => ({ ...decision, sources }));
  const suggestion: Fact = { ...decision, kind: "recommendation", sources: [advice.id] };
  const k = await extract([question, advice, chosen], 65536, async (_, __, decode) => ({
    model, value: decode(reply({ ...evidence, facts: [...facts, suggestion] })),
  }));
  expect(k.facts).toEqual([decision, suggestion]);
});

test("a sibling cannot provide evidence or influence the other branch", async () => {
  const prompts: string[] = [];
  const result = extract(conversation.messages, 65536, async (_, input, decode) => {
    prompts.push(input);
    return { value: decode(reply(evidence)), model };
  });
  await expect(result).rejects.toThrow("outside");
  expect(prompts[0]).not.toContain("DuckDB");
  expect(prompts[1]).toContain("Which database?");
  expect(prompts[1]).not.toContain("SQLite");
});

test("search, trace and update a branched session in place", async () => {
  const store = new Store(":memory:");
  try {
    const messages = await Promise.all(conversation.messages.map(m => preserve(m, settings)));
    store.save(conversation, messages, evidence);
    expect(store.searchMessages(concepts(["DuckDB"]), { tag: "local", limit: 2 })).toMatchObject([{ entry: sibling.id }]);
    expect(store.searchMessages(concepts(["DuckDB"]), { limit: 2, role: "user" })).toEqual([]);
    expect(store.searchSessions(concepts(["embedded"]), { limit: 5 })).toMatchObject([{ id: conversation.id, entry: null }]);
    expect(store.searchSessions(concepts(["storage"]), { limit: 2, project: "/other" })).toEqual([]);
    expect(store.facts([], { limit: 2, subject: "Stora" })).toMatchObject([{ sources: [chosen.id], timestamp: 3 }]);
    expect(store.facts(concepts(["sqlite"]), { limit: 2 })).toHaveLength(1);
    expect(store.facts(concepts(["sqlite", "postgres"]), { limit: 2 })).toEqual([]);
    const view = store.show(store.resolve("abc"), false, chosen.id);
    expect(view.messages.map(m => m.entry)).toEqual([question.id, advice.id, chosen.id]);
    expect(view.messages.at(-1)).toMatchObject({ model, effort: "high" });
    const invalid = { ...evidence, facts: [{ ...decision, sources: [advice.id] }] };
    expect(() => store.save(conversation, messages, invalid)).toThrow();
    expect(store.verify()).toMatchObject({ sessions: 1, facts: 1, messages: 4, extracted: 1 });
    // A new import without extraction keeps earlier facts that still have evidence and marks them outdated.
    store.save({ ...conversation, modified: 5 }, messages.slice(0, 3));
    expect(store.searchMessages(concepts(["DuckDB"]), { limit: 5 })).toEqual([]);
    expect(store.verify()).toMatchObject({ sessions: 1, facts: 1, messages: 3, extracted: 0 });
    expect(store.show(conversation.id, false).extraction_status).toBe("outdated");
    // Without its only source the fact is retired, not deleted.
    store.save({ ...conversation, modified: 6 }, messages.slice(0, 2));
    expect(store.verify()).toMatchObject({ facts: 0, messages: 2 });
    expect(store.fact("1").retired).toBeNumber();
  } finally { store.close(); }
});

test("vacuum gives back the pages that a shorter re-import frees and keeps every record", async () => {
  const store = new Store(":memory:");
  try {
    const long = Array.from({ length: 40 }, (_, i): Message => ({ ...question, id: EntryId.parse(`m${i}`), timestamp: i, text: `${i} `.padEnd(16000, "x") }));
    const messages = await Promise.all(long.map(m => preserve(m, settings)));
    store.save({ ...conversation, messages: long }, messages);
    store.save({ ...conversation, modified: 5, messages: long.slice(0, 2) }, messages.slice(0, 2));
    const before = store.stats();
    expect(before.freeBytes).toBeGreaterThan(0);
    const { before: bytes, after } = store.vacuum();
    expect(bytes).toBe(before.bytes);
    expect(after).toBeLessThan(bytes);
    expect(store.verify()).toMatchObject({ sessions: 1, messages: 2, bytes: after, freeBytes: 0 });
    expect(store.vacuum()).toEqual({ before: after, after });
  } finally { store.close(); }
});
