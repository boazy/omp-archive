import { afterAll, beforeAll, expect, test } from "bun:test";
import { Settings } from "../src/config";
import { renderQuery } from "../src/display";
import { EntryId, ModelId, SessionId, type Conversation, type Message } from "../src/domain";
import type { Fact, Knowledge } from "../src/extract";
import { preserve } from "../src/preserve";
import { Store } from "../src/store";

const settings = Settings.parse({});
const model = ModelId.parse("example/small");
let clock = new Date(2026, 2, 3, 9).getTime();
const msg = (id: string, parent: string | null, role: Message["role"], text: string): Message =>
  ({ id: EntryId.parse(id), parent: parent === null ? null : EntryId.parse(parent), role, text, timestamp: (clock += 60_000) });
const fact = (kind: Fact["kind"], content: string, sources: string[]): Fact =>
  ({ kind, subject: "Kettle", content, status: "confirmed", sources: sources.map(s => EntryId.parse(s)) });

let store: Store;
const messages = [
  msg("m0", null, "user", "My old kettle broke."),
  msg("m1", "m0", "user", "Which electric kettle should I buy?"),
  msg("m2", "m1", "assistant", "The steel gooseneck kettle pours precisely; the glass one shows the water level."),
  msg("m3", "m2", "user", "I'll get the steel one."),
  msg("m4", "m3", "assistant", "Good: it also keeps temperature."),
  msg("m5", "m4", "user", "Ordered it."),
  msg("m6", "m5", "assistant", "Enjoy the tea."),
  msg("b4", "m3", "assistant", "Alternatively, wait for a sale."),
];

beforeAll(async () => {
  store = new Store(":memory:");
  const knowledge: Knowledge = {
    summary: "Chose a kettle.", tags: ["kitchen"], models: [model], slugs: [],
    facts: [
      fact("recommendation", "Consider the steel gooseneck kettle.", ["m2"]),
      fact("user_choice", "The user chose the steel gooseneck kettle.", ["m2", "m3"]),
      fact("user_action", "The user ordered the steel kettle.", ["m5"]),
      fact("finding", "The old kettle broke.", ["m0"]),
      fact("recommendation", "Wait for a sale.", ["b4"]),
      fact("finding", "The steel kettle keeps temperature.", ["m6"]),
    ],
    relations: [{ from: 1, type: "accepts", to: 0 }, { from: 2, type: "implements", to: 1 }, { from: 5, type: "supports", to: 1 }],
  };
  const conversation: Conversation = { id: SessionId.parse("s-kettle"), project: "/home/tea", title: "Electric kettle", created: 1,
    modified: clock, file: "x.jsonl", messages };
  store.save(conversation, await Promise.all(messages.map(m => preserve(m, settings))), knowledge);
});
afterAll(() => store.close());

test("a fact anchor shows ancestors, each continuation, nearby facts and direct relations in both directions", () => {
  const view = store.context("fact:2", { include: "all", before: 1, after: 2 });
  expect(view.anchors).toEqual(["m2", "m3"] as never);
  expect(view.threads.map(t => [t.anchor, t.before, t.branches])).toEqual([
    ["m2", ["m1"], [["m3", "m4"], ["m3", "b4"]]],
    ["m3", ["m2"], [["m4", "m5"], ["b4"]]],
  ] as never);
  expect(view.messages!.map(m => [m.entry, m.anchor])).toEqual(
    [["m1", false], ["m2", true], ["m3", true], ["m4", false], ["m5", false], ["b4", false]] as never);
  const facts = Object.fromEntries(view.facts!.map(f => [String(f.id), [f.anchor, f.cites_anchor, f.nearby]]));
  // 6 is outside the window but supports the anchor, so it is listed as related; 4 is neither nearby nor related.
  expect(facts).toEqual({ 1: [false, true, true], 2: [true, true, true], 3: [false, false, true], 5: [false, false, true], 6: [false, false, false] });
  expect(view.relations!.map(r => `${r.from} ${r.type} ${r.to}`)).toEqual(["2 accepts 1", "3 implements 2", "6 supports 2"]);
  const text = renderQuery("context", view, 80);
  expect(text).toContain("Continuation 2 of 2");
  expect(text).toContain("▶▶ user  m3");
  expect(text).toContain("3 implements 2");
});

test("distance counts messages even when only facts are shown, and a message anchor works by slug", () => {
  const facts = store.context("fact:electric-kettle/kettle-2", { include: "facts", before: 0, after: 0 });
  expect(facts.messages).toBeUndefined();
  expect(facts.threads.map(t => t.branches)).toEqual([[], []]);
  expect(facts.facts!.map(f => String(f.id)).sort()).toEqual(["1", "2", "3", "6"]);
  const message = store.context("message:m5@electric-kettle", { include: "messages", before: 2, after: 9 });
  expect(message.facts).toBeUndefined();
  expect(message.threads[0]).toMatchObject({ before: ["m3", "m4"], branches: [["m6"]] });
  expect(() => store.context("4", { include: "all", before: 1, after: 1 })).toThrow("fact: or message:");
  expect(() => store.context("message:m5", { include: "all", before: 1, after: 1 })).toThrow("ENTRY@SESSION");
  expect(() => store.context("message:zz@electric-kettle", { include: "all", before: 1, after: 1 })).toThrow("not in session");
});

test("a busy fork is cut to a fixed number of continuations and says how many were left out", async () => {
  const fan = [msg("r", null, "user", "Name ideas for a kettle?"), ...Array.from({ length: 11 }, (_, i) => msg(`c${i}`, "r", "assistant", `Idea ${i}`))];
  store.save({ id: SessionId.parse("s-fan"), project: "/home/tea", title: "Kettle names", created: 1, modified: clock, file: "y", messages: fan },
    await Promise.all(fan.map(m => preserve(m, settings))));
  const view = store.context("message:r@s-fan", { include: "all", before: 3, after: 3 });
  expect(view.threads[0].branches).toHaveLength(8);
  expect(view.omitted.branches).toBe(3);
  expect(renderQuery("context", view)).toContain("3 more continuations not shown.");
});

test("the neighborhood cap cannot hide a message anchor's evidence or its links", async () => {
  const dense = new Store(":memory:");
  const branch = [msg("early", null, "assistant", "Here are more choices."), msg("pick", "early", "user", "I choose lime."),
    msg("late", "pick", "assistant", "Noted the lime choice.")];
  try {
    dense.save({ id: SessionId.parse("dense"), project: "/example", title: "Color choice", created: 1,
      modified: 2, file: "x", messages: branch }, await Promise.all(branch.map(m => preserve(m, settings))), {
      summary: "A selection", tags: [], models: [model],
      facts: [...Array.from({ length: 46 }, (_, i) => fact("finding", `Color ${i}`, ["early"])),
        fact("user_choice", "The user chose lime.", ["pick"]), fact("decision", "Choose lime.", ["late"])],
      relations: [{ from: 47, type: "based_on", to: 46 }],
    });
    const view = dense.context("message:pick@dense", { include: "facts", before: 1, after: 0 });
    expect(view.facts?.filter(f => f.cites_anchor).map(f => f.kind)).toEqual(["user_choice"]);
    expect(view.facts?.find(f => f.kind === "decision")?.nearby).toBe(false);
    expect(view.relations?.[0].type).toBe("based_on");
    expect(view.facts).toHaveLength(40);
    expect(view.omitted.facts).toBe(8);
  } finally { dense.close(); }
});

test("coverage reports message dates, counts and extraction completeness by month and project", () => {
  const coverage = store.coverage("month");
  expect(coverage).toMatchObject({ sessions: 2, messages: 20, facts: 6, extraction: { complete: 1, none: 1, outdated: 0, failed: 0 } });
  expect(coverage.earliest).toBe(messages[0].timestamp);
  expect(coverage.groups).toEqual([{ key: "2026-03", sessions: 2, messages: 20, facts: 6, extracted: 1, earliest: coverage.earliest!, latest: coverage.latest! }]);
  expect(store.coverage("project").groups!.map(g => g.key)).toEqual(["/home/tea"]);
  const text = renderQuery("coverage", { ...coverage, archiveAfterDays: 21 });
  expect(text).toContain("Current facts      1 of 2 sessions");
  expect(text).toContain("never imported");
});
