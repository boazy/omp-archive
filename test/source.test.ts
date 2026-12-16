import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import type { Conversation, Message, SessionInfo } from "../src/domain.ts";
import { listSessions, readSession } from "../src/source.ts";

const root = await fs.mkdtemp(path.join(os.tmpdir(), "omp-archive-source-"));
afterAll(() => fs.rm(root, { recursive: true, force: true }));

async function writeJsonl(file: string, records: object[]): Promise<void> {
	await fs.mkdir(path.dirname(file), { recursive: true });
	await fs.writeFile(file, `${records.map(record => JSON.stringify(record)).join("\n")}\n`);
}

let clock = Date.parse("2026-03-01T10:00:00.000Z");
const ts = () => new Date((clock += 1000)).toISOString();
const usage = { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
const header = (id: string, extra: object = {}) => ({ type: "session", version: 3, id, timestamp: ts(), cwd: "/work/demo", ...extra });
const user = (id: string, parentId: string | null, content: unknown, extra: object = {}) => ({
	type: "message", id, parentId, timestamp: ts(), message: { role: "user", content, timestamp: clock, ...extra },
});
const assistant = (id: string, parentId: string | null, content: unknown[], extra: object = {}) => ({
	type: "message", id, parentId, timestamp: ts(),
	message: { role: "assistant", content, api: "anthropic-messages", provider: "anthropic", model: "claude-test", usage, stopReason: "stop", timestamp: clock, ...extra },
});
const text = (value: string) => ({ type: "text", text: value });
const call = (name: string, args: object) => ({ type: "toolCall", id: `call-${name}-${clock}`, name, arguments: args });

describe("listSessions", () => {
	test("lists top-level sessions across projects with title, project and created fallbacks", async () => {
		const sessions = path.join(root, "list");
		const titled = path.join(sessions, "-work-a", "2026-01-02T03-04-05-006Z_s-a.jsonl");
		const untitled = path.join(sessions, "-work-b", "2026-01-03T00-00-00-000Z_s-b.jsonl");
		await writeJsonl(titled, [header("s-a", { title: "Alpha", cwd: "/work/a" })]);
		await writeJsonl(untitled, [
			{ type: "session", version: 3, id: "s-b" },
			user("u1", null, "first line\nsecond line"),
		]);
		await writeJsonl(path.join(sessions, "-work-a", "2026-01-02T03-04-05-006Z_s-a", "__advisor.jsonl"), [header("adv")]);
		await writeJsonl(path.join(sessions, "-work-a", "broken.jsonl"), [{ type: "message", id: "x" }]);
		await fs.writeFile(path.join(sessions, "-work-a", "notes.txt"), "not a session");

		const listed = await listSessions(sessions);
		const byId = new Map(listed.map(session => [session.id as string, session]));
		expect([...byId.keys()].sort()).toEqual(["s-a", "s-b"]);
		expect(byId.get("s-a")).toMatchObject({ file: titled, project: "/work/a", title: "Alpha" });
		expect(byId.get("s-b")).toMatchObject({
			file: untitled,
			project: "-work-b",
			title: "first line",
			created: Date.parse("2026-01-03T00:00:00.000Z"),
		});
	});
});

describe("readSession", () => {
	const sessions = path.join(root, "read");
	const file = path.join(sessions, "-work-demo", "2026-03-01T10-00-00-000Z_s1.jsonl");
	const artifacts = file.slice(0, -".jsonl".length);
	let conversation: Conversation;
	let byId: Map<string, Message>;

	beforeAll(async () => {
		await writeJsonl(file, [
			header("s1", { parentSession: "/old/parent.jsonl" }),
			{ type: "thinking_level_change", id: "tl1", parentId: null, timestamp: ts(), thinkingLevel: "high" },
			{ type: "model_change", id: "mc", parentId: "tl1", timestamp: ts(), model: "anthropic/claude-test" },
			user("u1", "mc", "Plan it"),
			assistant("a1", "u1", [{ type: "thinking", thinking: "hidden reasoning" }, call("read", { path: "x" })]),
			{ type: "message", id: "r1", parentId: "a1", timestamp: ts(), message: { role: "toolResult", toolCallId: "c", toolName: "read", content: [text("file body")], isError: false, timestamp: clock } },
			assistant("a2", "r1", [text("Part "), text("one"), call("bash", { command: "ls" }), text("Part two")]),
			// Second /tree branch off u1 with its own effort.
			{ type: "thinking_level_change", id: "tl2", parentId: "u1", timestamp: ts(), thinkingLevel: "low" },
			assistant("a3", "tl2", [text("Alt answer")]),
			user("syn", "a2", "auto-continue", { synthetic: true }),
			user("agent", "a2", "job finished", { attribution: "agent" }),
			// Child recorded before its parent; the parent also lacks every timestamp.
			user("u3", "a4", "Thanks"),
			{ type: "message", id: "a4", parentId: "cm1", message: { role: "assistant", content: [text("Later")], api: "x", provider: "openai", model: "gpt-test", usage, stopReason: "stop" } },
			{
				type: "custom_message", id: "cm1", parentId: "a2", timestamp: ts(), customType: "advisor", display: true, attribution: "agent",
				content: "<advisory>…</advisory>",
				details: { notes: [{ note: "Check the null case", severity: "concern", advisor: "Architecture" }, { note: "Minor nit" }] },
			},
			{
				type: "custom_message", id: "sk", parentId: "a3", timestamp: ts(), customType: "skill-prompt", display: true, attribution: "user",
				content: "# Huge SKILL.md body", details: { name: "deploy", path: "/s", args: "prod", prompt: "/skill:deploy prod", lineCount: 1 },
			},
			{ type: "custom_message", id: "ctx", parentId: "sk", timestamp: ts(), customType: "plan-mode-context", display: false, content: "internal" },
			user("x1", "x2", "cycle one"),
			user("x2", "x1", "cycle two"),
			{ type: "label", id: "l1", parentId: "u3", timestamp: ts(), targetId: "a2", label: "checkpoint" },
			{ type: "label", id: "l2", parentId: "l1", timestamp: ts(), targetId: "r1", label: "tool-mark" },
			{ type: "label", id: "l3", parentId: "l2", timestamp: ts(), targetId: "a3", label: "gone" },
			{ type: "label", id: "l4", parentId: "l3", timestamp: ts(), targetId: "a3", label: undefined },
		]);
		await writeJsonl(path.join(artifacts, "__advisor.architecture.jsonl"), [
			header("adv-arch"),
			{ type: "thinking_level_change", id: "eff", parentId: null, timestamp: ts(), thinkingLevel: "medium" },
			user("p1", "eff", "<session-update>delta</session-update>", { synthetic: true, attribution: "agent" }),
			assistant("v1", "p1", [
				{ type: "thinking", thinking: "advisor reasoning" },
				text("No issues."),
				call("advise", { note: "Check the null case!", severity: "concern" }),
				call("advise", { note: "Consider caching results", severity: "nit" }),
				call("read", { path: "y" }),
			], { model: "reviewer" }),
			{ type: "message", id: "vr", parentId: "v1", timestamp: ts(), message: { role: "toolResult", toolCallId: "c", toolName: "read", content: [text("y")], isError: false, timestamp: clock } },
			assistant("v2", "vr", [text("The retry path still leaks a handle.")]),
		]);
		await writeJsonl(path.join(artifacts, "__advisor.jsonl"), [
			header("adv-default"),
			assistant("d1", null, [text("LGTM"), call("advise", { note: "minor nit." }), call("advise", { note: "Check the null case" })]),
		]);
		await writeJsonl(path.join(artifacts, "sub", "__advisor.jsonl"), [header("adv-sub"), assistant("z", null, [text("subagent advisor")])]);

		const info: SessionInfo = (await listSessions(sessions))[0];
		conversation = await readSession(info);
		byId = new Map(conversation.messages.map(message => [message.id as string, message]));
	});

	test("orders every parent before its children", () => {
		const index = new Map(conversation.messages.map((message, i) => [message.id, i]));
		for (const [i, message] of conversation.messages.entries()) {
			if (message.parent !== null) expect(index.get(message.parent)).toBeLessThan(i);
		}
		expect(index.get(byId.get("a4")!.id)).toBeLessThan(index.get(byId.get("u3")!.id)!);
	});

	test("keeps genuine turns and links through filtered entries", () => {
		expect(byId.get("u1")).toMatchObject({ role: "user", text: "Plan it", parent: null });
		expect(byId.get("a2")).toMatchObject({ role: "assistant", text: "Part one\n\nPart two", parent: "u1", model: "anthropic/claude-test", effort: "high" });
		expect(byId.get("a3")).toMatchObject({ parent: "u1", effort: "low" });
		expect(byId.get("sk")).toMatchObject({ role: "user", text: "/skill:deploy prod", parent: "a3" });
		for (const id of ["a1", "r1", "syn", "agent", "ctx", "tl1", "mc"]) expect(byId.has(id)).toBe(false);
		expect(conversation.messages.some(message => message.text.includes("reasoning") || message.text.includes("file body"))).toBe(false);
	});

	test("splits delivered advisor cards into chained notes", () => {
		expect(byId.get("cm1")).toMatchObject({
			role: "advisor", text: "Check the null case", severity: "concern", advisor: "Architecture", parent: "a2",
			model: "anthropic/reviewer", effort: "medium",
		});
		expect(byId.get("cm1#2")).toMatchObject({ role: "advisor", text: "Minor nit", parent: "cm1", model: "anthropic/claude-test" });
		expect(byId.get("cm1#2")?.effort).toBeUndefined();
		expect(byId.get("__advisor.architecture:v1")).toMatchObject({ model: "anthropic/reviewer", effort: "medium" });
		expect(byId.get("cm1#2")?.advisor).toBeUndefined();
		expect(byId.get("a4")).toMatchObject({ parent: "cm1#2", model: "openai/gpt-test", timestamp: byId.get("cm1")!.timestamp });
		expect(byId.get("u3")?.parent).toBe(byId.get("a4")!.id);
	});

	test("resolves labels, leaf, lineage and cycles", () => {
		expect(byId.get("a2")?.label).toBe("checkpoint");
		expect(byId.get("u1")?.label).toBe("tool-mark");
		expect(byId.get("a3")?.label).toBeUndefined();
		expect(conversation.leaf).toBe(byId.get("u3")!.id);
		expect(conversation.parentSession).toBe("/old/parent.jsonl");
		const cycle = ["x1", "x2"].map(id => byId.get(id)!);
		expect(cycle.filter(message => message.parent === null)).toHaveLength(1);
	});

	test("keeps substantive advisor transcript content without delivered duplicates", () => {
		const advisorMessages = conversation.messages.filter(message => message.id.startsWith("__advisor"));
		expect(advisorMessages.map(message => [message.id, message.text, message.severity, message.advisor, message.parent])).toEqual([
			["__advisor.architecture:v1", "Consider caching results", "nit", "Architecture", null],
			["__advisor.architecture:v2", "The retry path still leaks a handle.", undefined, "Architecture", "__advisor.architecture:v1"],
			// The default advisor never delivered this note; the Architecture delivery must not dedupe it.
			["__advisor:d1", "Check the null case", undefined, undefined, null],
		]);
		expect(conversation.messages.some(message => message.text === "subagent advisor")).toBe(false);
	});
});
