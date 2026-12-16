import { expect, test } from "bun:test";
import { Settings } from "../src/config";
import { EntryId, InvalidReply, ModelId, SessionId, type Complete, type Message } from "../src/domain";
import { alternativeSlugs, extract } from "../src/extract";
import type { SessionSlug } from "../src/ids";
import { preserve } from "../src/preserve";
import { Store } from "../src/store";

const model = ModelId.parse("example/small");
const msg = (id: string, parent: string | null, role: Message["role"], text: string): Message =>
  ({ id: EntryId.parse(id), parent: parent === null ? null : EntryId.parse(parent), role, text, timestamp: id.charCodeAt(0) * 10 + id.length });

const offer = msg("a1", null, "assistant", "Two helmets fit: the mesh road helmet, or the hard-shell commuter helmet.");
const pick = msg("u1", "a1", "user", "I'll take the first one.");
const ordered = msg("u2", "u1", "user", "Ordered it this morning.");
const nudge = msg("v1", "u2", "advisor", "Consider the commuter helmet instead.");

const fact = (ref: string, kind: string, sources: string[], extra: object = {}) =>
  ({ ref, kind, subject: "Helmet", content: `${kind} about the mesh road helmet`, status: "confirmed", sources, ...extra });

test("user choices and actions need user evidence; decisions need assistant evidence; advice alone supports neither", async () => {
  const complete: Complete = async (_, __, decode) => ({ model, value: decode(JSON.stringify({
    summary: "Picked a helmet.", slugs: ["Bike Helmet!", "helmet", "bike-helmet-choice", "bike-helmet"], tags: ["Cycling"],
    facts: [
      fact("f1", "recommendation", ["a1"], { slug: "Helmet Options" }),
      fact("f2", "user_choice", ["a1", "u1"], { slug: "helmet pick" }),
      fact("f3", "user_action", ["u2"]),
      fact("f4", "decision", ["u1"]),
      fact("f5", "user_choice", ["a1"]),
      fact("f6", "user_choice", ["u2", "v1"]),
      fact("f7", "recommendation", ["v1"]),
    ],
    relations: [
      { from: "f2", type: "accepts", to: "f1" }, { from: "f2", type: "accepts", to: "f1" }, { from: "f3", type: "implements", to: "f2" },
      { from: "f4", type: "based_on", to: "f2" }, { from: "f2", type: "supports", to: "f2" }, { from: "f2", type: "rejects", to: "f7" },
    ],
  })) });
  const k = await extract([offer, pick, ordered, nudge], 65536, complete, "GEAR: Bike helmet");
  expect(k.facts.map(f => [f.kind, f.sources, f.slug])).toEqual([
    ["recommendation", ["a1"], "helmet-options"], ["user_choice", ["a1", "u1"], "helmet-pick"], ["user_action", ["u2"], undefined],
    ["recommendation", ["v1"], undefined],
  ] as never);
  expect(k.relations).toEqual([{ from: 1, type: "accepts", to: 0 }, { from: 2, type: "implements", to: 1 }, { from: 1, type: "rejects", to: 3 }]);
  expect(k.slugs).toEqual(["bike-helmet", "bike-helmet-choice"] as never);
  expect(k.tags).toEqual(["cycling"]);
});

test("later chunks may relate to earlier facts on their own branch, never to a sibling branch", async () => {
  const pad = (text: string) => text.padEnd(400, ".");
  const ask = msg("q", null, "user", pad("Which helmet?"));
  const rec = msg("r", "q", "assistant", pad("The mesh road helmet."));
  const yes = msg("y", "r", "user", pad("Yes, that one."));
  const other = msg("o", "q", "user", pad("Actually, what about gloves?"));
  const inputs: { messages: { id: string }[]; known: { ref: string; content: string }[] }[] = [];
  const complete: Complete = async (_, input, decode) => {
    const request = JSON.parse(input);
    inputs.push(request);
    const id = request.messages[0].id;
    const facts = id === "r" ? [fact("f1", "recommendation", ["r"])]
      : id === "y" ? [fact("f1", "user_choice", ["y"])]
      : id === "o" ? [fact("f1", "question", ["o"])] : [];
    const relations = id === "y" ? [{ from: "f1", type: "accepts", to: "k1" }] : [];
    return { model, value: decode(JSON.stringify({ summary: id, tags: [], facts, relations })) };
  };
  const k = await extract([ask, rec, yes, other], 600, complete);
  expect(inputs.map(i => i.messages.map(m => m.id))).toEqual([["q"], ["r"], ["y"], ["o"]]);
  expect(inputs[2].known.map(f => f.ref)).toEqual(["k1"]);
  expect(inputs[3].known).toEqual([]);
  expect(k.relations).toEqual([{ from: 1, type: "accepts", to: 0 }]);
  // A sibling that names a fact it cannot see is an invalid reply, so the next model in the chain runs.
  const leaky: Complete = async (_, input, decode) => ({ model, value: decode(JSON.stringify({ summary: "s", tags: [],
    facts: [], relations: JSON.parse(input).messages[0].id === "o" ? [{ from: "k1", type: "supports", to: "k1" }] : [] })) });
  await expect(extract([ask, rec, yes, other], 600, leaky)).rejects.toBeInstanceOf(InvalidReply);
});

test("relations are stored with fact numbers and read in both directions", async () => {
  const store = new Store(":memory:");
  try {
    const settings = Settings.parse({});
    const messages = await Promise.all([offer, pick, ordered].map(m => preserve(m, settings)));
    const k = await extract([offer, pick, ordered], 65536, async (_, __, decode) => ({ model, value: decode(JSON.stringify({
      summary: "Picked a helmet.", slugs: ["bike-helmet"], tags: [],
      facts: [fact("f1", "recommendation", ["a1"]), fact("f2", "user_choice", ["a1", "u1"]), fact("f3", "user_action", ["u2"])],
      relations: [{ from: "f2", type: "accepts", to: "f1" }, { from: "f3", type: "implements", to: "f2" }],
    })) }));
    const conversation = { id: SessionId.parse("s-helmet"), project: "/p", title: "Helmet", created: 1, modified: 2, file: "x", messages: [offer, pick, ordered] };
    store.save(conversation, messages, k);
    expect(store.show(conversation.id, true).slug).toBe("bike-helmet" as SessionSlug);
    const related = store.related("bike-helmet/helmet-2");
    expect(related.relations.map(r => [r.direction, r.type, String(r.fact.id)])).toEqual([
      ["outgoing", "accepts", "1"], ["incoming", "implements", "3"],
    ]);
    expect(store.related("1").relations).toMatchObject([{ direction: "incoming", type: "accepts" }]);
    expect(() => store.save(conversation, messages, { ...k, relations: [{ from: 0, type: "supports", to: 9 }] })).toThrow("unknown facts");
    expect(store.related("3").relations).toHaveLength(1);
  } finally { store.close(); }
});

test("alternative slugs skip taken and malformed suggestions", async () => {
  const taken = ["bike-helmet"] as SessionSlug[];
  const slugs = await alternativeSlugs("Picked a helmet.", taken, async (_, input, decode) => {
    expect(JSON.parse(input)).toEqual({ summary: "Picked a helmet.", taken });
    return { model, value: decode('["bike-helmet", "Road Helmet Pick", "x", "commuter-gear"]') };
  });
  expect(slugs).toEqual(["road-helmet-pick", "commuter-gear"] as never);
  await expect(alternativeSlugs("s", taken, async (_, __, decode) => ({ model, value: decode("{}") }))).rejects.toBeInstanceOf(InvalidReply);
});
