import { expect, test } from "bun:test";
import { renderQuery } from "../src/display";
import { EntryId, SessionId } from "../src/domain";
import { SessionSlug } from "../src/ids";
import type { ArchivedMessage, SessionView } from "../src/store";

const id = SessionId.parse("019c625b-b900-7000-8000-000000000001");

function message(entry: string, parent: string | null, text: string, extra: Partial<ArchivedMessage> = {}): ArchivedMessage {
  return {
    entry: EntryId.parse(entry), parent: parent === null ? null : EntryId.parse(parent), timestamp: 1_700_000_000_000,
    role: "user", advisor: null, severity: null, label: null, model: null, effort: null, preservation: "verbatim",
    original_bytes: text.length, shortened_by: null, text, ...extra,
  };
}

function session(messages: ArchivedMessage[], extra: Partial<SessionView> = {}): SessionView {
  return {
    id, slug: SessionSlug.parse("storage-choices"), title: "Storage choices", project: "/example", created: 1_700_000_000_000, modified: 1_700_000_000_000,
    archived: 1_700_000_000_000, lineage: null, leaf: null, summary: null, extraction_status: "none", extraction_version: null,
    extraction_models: [], tags: [], messages, ...extra,
  };
}

// Lines after the blank line that follows the "N messages, M branch ends" count.
function treeRows(output: string) {
  const lines = output.split("\n");
  const start = lines.findIndex(line => /^\d+ messages?, /.test(line)) + 2;
  return lines.slice(start, lines.indexOf("", start));
}

test("tree draws connectors only at forks and keeps reply chains in one column", () => {
  const view = session([
    message("q", null, "Which database?"),
    message("a", "q", "Try postgres", { role: "advisor", advisor: "reviewer" }),
    message("b", "a", "Use SQLite", { role: "assistant", label: "chosen" }),
    message("c", "q", "Explore DuckDB", { role: "assistant" }),
    message("d", "c", "Keep going"),
    message("e", "d", "Done", { role: "assistant" }),
  ], { leaf: EntryId.parse("e") });
  expect(treeRows(renderQuery("tree", view))).toEqual([
    "q  user  Which database?",
    "├─ a  advisor reviewer  Try postgres",
    "│  b  assistant [chosen]  Use SQLite",
    "└─ c  assistant  Explore DuckDB",
    "   d  user  Keep going",
    "   e  assistant (current)  Done",
  ]);
});

test("untrusted escape sequences, control characters and bidi overrides never reach the terminal", () => {
  const hostile = "red\x1b[31m text\x1b[0m\x1b]0;new title\x07 back\rspace\u202egnp.exe\u202c bell\x07\x9b2J end";
  const view = session([message("q", null, hostile, { advisor: "\x1b[2Jname" })], { title: `Title\x1b]8;;http://x\x07link` });
  for (const command of ["tree", "show"] as const) {
    const output = renderQuery(command, view);
    expect(output).not.toMatch(/[\x00-\x09\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/);
    expect(output).toContain("red text back");
  }
  const hits = renderQuery("search", [{ id, slug: SessionSlug.parse("storage-choices"), project: "/p\x1b[1m", title: "T\x1b[5m", entry: EntryId.parse("q"), role: "user", snippet: "a [match]\x1b[8m", score: -1 }]);
  expect(hits).not.toContain("\x1b");
  expect(hits).toContain("a [match]");
});

test("narrow terminals keep entry IDs whole and lines within the width", () => {
  const advisor = "__advisor.reviewer:0f0f0f0f";
  const view = session([
    message("q", null, "界".repeat(60)),
    message(advisor, "q", "x".repeat(90), { role: "advisor" }),
    message("b", "q", "👍🏽".repeat(40), { role: "assistant" }),
  ]);
  const rows = treeRows(renderQuery("tree", view, 24));
  expect(rows[1]).toBe(`├─ ${advisor}`);
  for (const row of [rows[0], rows[2]]) {
    expect(Bun.stringWidth(row)).toBeLessThanOrEqual(24);
    expect(row.endsWith("…")).toBe(true);
  }
});

test("deeply nested forks cap the indentation instead of pushing excerpts off screen", () => {
  const messages = [message("m0", null, "root")];
  for (let i = 1; i < 60; i++) {
    messages.push(message(`m${i}`, `m${i - 1}`, `step ${i}`), message(`s${i}`, `m${i - 1}`, `side ${i}`));
  }
  const rows = treeRows(renderQuery("tree", session(messages), 60));
  expect(rows).toHaveLength(messages.length);
  for (const row of rows) expect(Bun.stringWidth(row)).toBeLessThanOrEqual(60);
  expect(rows.find(row => row.includes("s59"))).toMatch(/^…[│ ]*└─ s59  user  side 59$/);
  expect(rows.at(-1)).toBe("└─ s1  user  side 1");
});

test("show wraps CJK prose without breaking URLs and marks out-of-order replies", () => {
  const url = "https://example.com/" + "a".repeat(70);
  const view = session([
    message("q", null, `${"日本語".repeat(20)}\nSee ${url} now`),
    message("a", "q", "first answer", { role: "assistant", model: null }),
    message("b", "q", "second answer", { role: "assistant", preservation: "summarized", original_bytes: 48_213 }),
  ]);
  const lines = renderQuery("show", view, 40).split("\n");
  expect(lines).toContain(url);
  for (const line of lines.filter(line => /[日本語]/.test(line))) expect(Bun.stringWidth(line)).toBeLessThanOrEqual(40);
  const output = lines.join("\n");
  expect(output).toContain("several branches");
  expect(output).toMatch(/\n {3}reply to q, shortened by a model,\n {3}47\.1\u00a0KiB originally\n/);
});

test("show preserves copyable commands in fenced and indented blocks at narrow widths", () => {
  const command = "printf '%s' 'a  b' 'a long argument with  spaces'  ";
  const blocks = ["````sh", "```", command, "````", "~~~sh", command, "~~~",
    `    ${command}`, `\t${command}`].join("\n");
  const prose = "This ordinary paragraph should still wrap after the code.";
  const view = session([message("q", null, `${blocks}\n${prose}`)]);
  const output = renderQuery("show", view, 30);
  expect(output).toContain(`\n${blocks}\n`);
  expect(output).toEndWith("This ordinary paragraph should\nstill wrap after the code.");
});

test("empty results explain what to change instead of printing nothing", () => {
  expect(renderQuery("search", [])).toContain("--tag");
  expect(renderQuery("facts", [])).toContain("--no-extract");
  expect(renderQuery("sessions", [])).toContain("--tag");
  const empty = renderQuery("stats", { sessions: 0, extracted: 0, messages: 0, facts: 0, tags: 0, bytes: 12288, freeBytes: 4096 });
  expect(empty).toContain("ompa source import");
  expect(empty).toContain("12\u00a0KiB (4\u00a0KiB unused)");
});
