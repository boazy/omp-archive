import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { Settings } from "../src/config";
import { dateRange, parseDay } from "../src/dates";
import { EntryId, ModelId, SessionId, type Conversation, type Message } from "../src/domain";
import type { Fact } from "../src/extract";
import { preserve } from "../src/preserve";
import { concepts } from "../src/query";
import { Store } from "../src/store";

const settings = Settings.parse({});
const model = ModelId.parse("example/small");
const at = (day: string, time = "12:00") => new Date(`${day}T${time}:00`).getTime();
const msg = (id: string, parent: string | null, role: Message["role"], text: string, timestamp: number): Message =>
  ({ id: EntryId.parse(id), parent: parent === null ? null : EntryId.parse(parent), role, text, timestamp });
const fact = (kind: Fact["kind"], status: Fact["status"], subject: string, content: string, source: string): Fact =>
  ({ kind, status, subject, content, sources: [EntryId.parse(source)] });

let store: Store;

async function add(id: string, title: string, messages: Message[], facts: Fact[], tags: string[] = []) {
  const conversation: Conversation = { id: SessionId.parse(id), project: "/home/maker", title, created: messages[0].timestamp,
    modified: messages.at(-1)!.timestamp, file: "x.jsonl", messages };
  store.save(conversation, await Promise.all(messages.map(m => preserve(m, settings))),
    { summary: `${title} notes`, tags, facts, models: [model] });
}

beforeAll(async () => {
  store = new Store(":memory:");
  await add("s-chair", "Gaming chair", [
    msg("c1", null, "user", "Which gaming chair should I get? Fabric or leather?", at("2026-01-05")),
    msg("c2", "c1", "assistant", "The fabric chair breathes better; the leather one is easier to clean.", at("2026-01-05", "12:05")),
    msg("c3", "c2", "user", "I'll go with the fabric one.", at("2026-01-31", "20:00")),
    msg("c4", "c3", "assistant", "Noted, the order list now has that one.", new Date(2026, 0, 31, 23, 59, 59, 999).getTime()),
  ], [
    fact("recommendation", "proposed", "Gaming chair", "Consider the fabric gaming chair for airflow.", "c2"),
    fact("finding", "rejected", "Leather chair", "The leather chair was too warm for summer.", "c2"),
    fact("decision", "confirmed", "Chair choice", "Go with the fabric gaming chair.", "c4"),
  ], ["furniture"]);
  await add("s-build", "Build tooling", [
    msg("b1", null, "user", "Should the C++ build use node.js scripts?!", at("2026-02-01", "00:00")),
    msg("b2", "b1", "assistant", "Keep CMake; avoid node.js in the C++ build.", at("2026-02-01", "00:10")),
  ], [fact("solution", "confirmed", "Build scripts", "Keep CMake for the C++ build; do not add node.js scripts.", "b2")], ["tooling"]);
  await add("s-thai", "Floor lamp", [
    msg("t1", null, "user", "ซื้อโคมไฟตั้งพื้นแล้ว", at("2026-05-20")),
  ], [fact("user_action" as Fact["kind"], "confirmed", "โคมไฟ", "ซื้อโคมไฟตั้งพื้นแล้ว", "t1")], ["เครื่องประดับบ้าน"]);
});
afterAll(() => store.close());

const ids = (facts: { subject: string }[]) => facts.map(f => f.subject);

describe("concepts", () => {
  test("every argument must match, commas list alternatives and --any matches any of them", () => {
    expect(ids(store.facts(concepts(["chair", "fabric"]), { limit: 10 }))).toEqual(["Chair choice", "Gaming chair"]);
    expect(ids(store.facts(concepts(["leather,cmake"]), { limit: 10 })).sort()).toEqual(["Build scripts", "Leather chair"]);
    expect(store.facts(concepts(["leather", "cmake"]), { limit: 10 })).toEqual([]);
    expect(ids(store.facts(concepts(["leather", "cmake"], true), { limit: 10 })).sort()).toEqual(["Build scripts", "Leather chair"]);
    expect(ids(store.facts(concepts(["fabric gaming"]), { limit: 10 }))).toEqual(["Chair choice", "Gaming chair"]);
    expect(() => concepts([" , "])).toThrow("at least one search word");
  });

  test("confirmed decisions outrank proposals and rejected alternatives stay listed", () => {
    expect(ids(store.facts(concepts(["chair"]), { limit: 10 }))).toEqual(["Chair choice", "Gaming chair", "Leather chair"]);
  });

  test("punctuation, operators and unspaced scripts are matched literally", () => {
    expect(ids(store.facts(concepts(["C++"]), { limit: 5 }))).toEqual(["Build scripts"]);
    expect(ids(store.facts(concepts(["node.js", "NOT"]), { limit: 5 }))).toEqual(["Build scripts"]);
    expect(store.searchMessages(concepts(["?!"]), { limit: 5 }).map(h => h.entry)).toEqual(["b1"] as never);
    expect(store.searchMessages(concepts(['"unbalanced']), { limit: 5 })).toEqual([]);
    expect(ids(store.facts(concepts(["โคมไฟ"]), { limit: 5 }))).toEqual(["โคมไฟ"]);
    expect(store.searchMessages(concepts(["ตั้งพื้น,nothing"]), { limit: 5 }).map(h => h.entry)).toEqual(["t1"] as never);
    expect(store.searchSessions(concepts(["furniture"]), { limit: 5 }).map(h => h.id)).toEqual(["s-chair"] as never);
    expect(store.searchSessions(concepts(["ประดับ"]), { limit: 5 }).map(h => h.id)).toEqual(["s-thai"] as never);
  });

  test("kind, status, role and session filters narrow results", () => {
    expect(ids(store.facts([], { limit: 10, kinds: ["decision", "solution"] })).sort()).toEqual(["Build scripts", "Chair choice"]);
    expect(ids(store.facts(concepts(["chair"]), { limit: 10, statuses: ["rejected"] }))).toEqual(["Leather chair"]);
    expect(store.searchMessages(concepts(["fabric"]), { limit: 10, role: "user" }).map(h => h.entry).sort()).toEqual(["c1", "c3"] as never);
    expect(store.searchMessages(concepts(["fabric"]), { limit: 10, session: SessionId.parse("s-build") })).toEqual([]);
  });
});

describe("dates", () => {
  const now = new Date(2026, 6, 31, 15, 0);

  test("calendar days are inclusive local days and relative ages use calendar months", () => {
    expect(parseDay("2026-01-31", "start")).toBe(new Date(2026, 0, 31).getTime());
    expect(parseDay("2026-01-31", "end")).toBe(new Date(2026, 0, 31, 23, 59, 59, 999).getTime());
    expect(parseDay("4mo", "start", now)).toBe(new Date(2026, 2, 31).getTime());
    expect(parseDay("5mo", "start", now)).toBe(new Date(2026, 1, 28).getTime());
    expect(parseDay("2w", "end", now)).toBe(new Date(2026, 6, 17, 23, 59, 59, 999).getTime());
    expect(parseDay("yesterday", "start", now)).toBe(new Date(2026, 6, 30).getTime());
    for (const bad of ["2026-02-30", "2026-13-01", "4m", "soon", "-3d"]) expect(() => parseDay(bad, "start", now)).toThrow("Invalid date");
    expect(() => dateRange(parseDay("2mo", "start", now), parseDay("4mo", "end", now))).toThrow("later than --until");
  });

  test("facts use their latest supporting message, including the first and last millisecond of a day", () => {
    const day = (text: string) => ({ since: parseDay(text, "start"), until: parseDay(text, "end") });
    expect(ids(store.facts([], { limit: 10, ...day("2026-01-31") }))).toEqual(["Chair choice"]);
    expect(ids(store.facts([], { limit: 10, ...day("2026-02-01") }))).toEqual(["Build scripts"]);
    expect(ids(store.facts([], { limit: 10, ...day("2026-01-05") })).sort()).toEqual(["Gaming chair", "Leather chair"]);
    expect(store.searchMessages(concepts(["chair"]), { limit: 10, ...day("2026-01-31") }).map(h => h.entry)).toEqual([] as never);
    expect(store.searchMessages(concepts(["fabric"]), { limit: 10, ...day("2026-01-31") }).map(h => h.entry)).toEqual(["c3"] as never);
  });

  test("a long-lived session matches only periods with archived activity", () => {
    const range = (since: string, until: string) => ({ since: parseDay(since, "start"), until: parseDay(until, "end") });
    expect(store.sessions({ limit: 10, ...range("2026-01-10", "2026-01-20") }).map(s => s.id)).toEqual([]);
    expect(store.sessions({ limit: 10, ...range("2026-01-20", "2026-01-31") }).map(s => s.id)).toEqual(["s-chair"] as never);
    expect(store.searchSessions(concepts(["chair"]), { limit: 10, ...range("2026-02-01", "2026-12-31") })).toEqual([]);
  });
});
