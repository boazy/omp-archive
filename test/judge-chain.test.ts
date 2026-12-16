import { afterAll, describe, expect, test } from "bun:test";
import type { Api, AssistantMessage, Model } from "@oh-my-pi/pi-ai";
import type { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import type { FallbackPolicy } from "../src/config";
import { BudgetStop, Ledger, RunBudget } from "../src/budget";
import { ModelId, Selector } from "../src/domain";
import { type JudgeBackend, judgeWith } from "../src/judge";
import type { AttemptGate } from "../src/models";

// A loopback stand-in for native judgment endpoints that serves no model, so nothing leaves the machine.
let hits = 0;
const server = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: () => (hits++, new Response("not served", { status: 404 })) });
afterAll(() => server.stop(true));

function model(provider: string, id: string, api: string, price: number): Model<Api> {
	return {
		id, name: id, provider, api, kind: api === "typesafe" ? "judge" : undefined, baseUrl: `http://127.0.0.1:${server.port}`,
		reasoning: false, input: ["text"], cost: { input: price, output: price, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000, maxTokens: 8_192,
	} as unknown as Model<Api>;
}

const nativeA = model("acme", "jev-a", "typesafe", 0.1);
const nativeB = model("acme", "jev-b", "typesafe", 0.2);
const costly = model("example", "costly-chat", "openai-completions", 30);
const cheap = model("example", "cheap-chat", "openai-completions", 0.5);

// The cheap native judge leads; the costly chat model follows it in the configured chain, so OMP never runs it.
const nativeFirst = { modelRoles: { judge: "acme/jev-a" }, "retry.fallbackChains": { judge: ["example/costly-chat", "acme/jev-b"] } };

function backend(overrides: Record<string, unknown>, reply: () => AssistantMessage = () => ({
	role: "assistant", content: [{ type: "text", text: "direct" }], stopReason: "stop",
}) as AssistantMessage) {
	const models = [nativeA, nativeB, costly, cheap];
	const registry = {
		getAvailable: () => models,
		find: (provider: string, id: string) => models.find(m => m.provider === provider && m.id === id),
		getApiKey: async () => "test-key",
		resolver: () => "test-key",
		resolveModelHeaders: async () => undefined,
	} as unknown as ModelRegistry;
	const fake = {
		closed: 0,
		sent: [] as string[],
		settings: Settings.isolated(overrides),
		registry,
		pool: () => models,
		find: registry.find,
		async send(m: Model<Api>) {
			fake.sent.push(`${m.provider}/${m.id}`);
			return reply();
		},
		close() {
			fake.closed++;
		},
	} satisfies JudgeBackend & Record<string, unknown>;
	return fake;
}

const open = (omp: JudgeBackend, fallbackPolicy: FallbackPolicy = "within-budget", lead = "@judge") =>
	judgeWith({ model: Selector.parse(lead), fallbackPolicy }, omp);

const fact = { id: "1", kind: "decision", status: "confirmed", date: "2026-01-01", subject: "Flute", content: "Bought a flute", reason: null };

function recordingGate(refuse?: string, authorize = false) {
	const events: string[] = [];
	const check = (verb: string, model?: ModelId) => {
		events.push(`${verb} ${model}`);
		if (model === refuse) throw new BudgetStop("over budget", { limit: "cost", model, candidates: 1, required: 1, remaining: 0 });
	};
	const gate: AttemptGate & { events: string[] } = {
		events,
		admit: model => check("admit", model),
		record: (cost, model) => void events.push(`record ${cost} ${model}`),
	};
	if (authorize) gate.authorize = async model => check("authorize", model);
	return gate;
}

describe("judge pricing", () => {
	test("lists only candidates OMP may run: no chat model after the first native judge", async () => {
		const judge = await open(backend(nativeFirst));
		expect(judge.model).toBe(ModelId.parse("acme/jev-a"));
		expect(judge.pricing.map((p): string => p.model)).toEqual(["acme/jev-a", "acme/jev-b"]);
		expect(judge.pricing[0]).toMatchObject({ known: true, input: 0.1, output: 0.1 });
	});

	test("primary-only prices the primary alone", async () => {
		const judge = await open(backend(nativeFirst), "primary-only");
		expect(judge.pricing.map((p): string => p.model)).toEqual(["acme/jev-a"]);
	});

	test("a configured lead goes first; a chat lead keeps the native chain after it, a native lead drops later chat models", async () => {
		expect((await open(backend(nativeFirst), "within-budget", "example/cheap-chat")).pricing.map((p): string => p.model))
			.toEqual(["example/cheap-chat", "acme/jev-a", "acme/jev-b"]);
		const chatFirst = { modelRoles: { judge: "example/cheap-chat" }, "retry.fallbackChains": { judge: ["example/costly-chat"] } };
		expect((await open(backend(chatFirst), "conservative", "acme/jev-b")).pricing.map((p): string => p.model)).toEqual(["acme/jev-b"]);
	});

	test("restricted auxiliary judgments leave no model, and the backend is closed", async () => {
		const omp = backend({ ...nativeFirst, "models.noJudge": true });
		await expect(open(omp)).rejects.toThrow(/restricts auxiliary judgments/);
		expect(omp.closed).toBe(1);
	});
});

describe("judge attempts", () => {
	test("each native attempt is admitted and recorded under its own model, and a refusal ends the chain", async () => {
		const omp = backend(nativeFirst);
		const gate = recordingGate("acme/jev-b");
		const before = hits;
		await expect((await open(omp)).classify("Which flute?", fact, gate)).rejects.toBeInstanceOf(BudgetStop);
		expect(gate.events).toEqual(["admit acme/jev-a", "record 0 acme/jev-a", "admit acme/jev-b"]);
		expect(hits - before).toBe(1);
		expect(omp.sent).toEqual([]);
	});

	test("the run budget prices each native fallback it admits from the judge's own pricing", async () => {
		const judge = await open(backend(nativeFirst));
		const budget = new RunBudget({ maxCostUsd: 1, maxUnpricedCandidates: 1 });
		const ledger = new Ledger();
		const gate = budget.gate(judge.pricing, { input: 1_000_000, output: 0, candidates: 1 }, ledger);
		await expect(judge.classify("Which flute?", fact, gate)).rejects.toThrow(/every judge candidate failed/);
		gate.release();
		expect(ledger.requests).toBe(2);
		// Neither reported a cost, so each keeps its own estimate rather than the chain's worst case.
		expect(budget.spent).toBeCloseTo(0.3);
		expect(budget.reserved).toBe(0);
	});

	test("authorize replaces admit for a named native candidate, and its refusal sends nothing", async () => {
		const gate = recordingGate("acme/jev-a", true);
		const before = hits;
		await expect((await open(backend(nativeFirst))).classify("Which flute?", fact, gate)).rejects.toBeInstanceOf(BudgetStop);
		expect(gate.events).toEqual(["authorize acme/jev-a"]);
		expect(hits).toBe(before);
	});

	test("primary-only never runs another candidate, even when OMP skips the failed primary", async () => {
		const omp = backend(nativeFirst);
		const gate = recordingGate();
		const before = hits;
		await expect((await open(omp, "primary-only")).classify("Which flute?", fact, gate)).rejects.toThrow(/404/);
		expect(gate.events).toEqual(["admit acme/jev-a", "record 0 acme/jev-a"]);
		// A fallback-allowing search leaves the primary in OMP's rejection cooldown, so OMP offers jev-b first.
		await expect((await open(omp)).classify("Which flute?", fact, recordingGate("acme/jev-b"))).rejects.toBeInstanceOf(BudgetStop);
		gate.events.length = 0;
		await expect((await open(omp, "primary-only")).classify("Which flute?", fact, gate)).rejects.toThrow(/primary-only/);
		expect(gate.events).toEqual([]);
		expect(hits - before).toBe(2);
	});

	test("a chat candidate is authorized, metered and named as the model that answered", async () => {
		const omp = backend(nativeFirst);
		const gate = recordingGate(undefined, true);
		const result = await (await open(omp, "within-budget", "example/cheap-chat")).classify("Which flute?", fact, gate);
		expect(result).toMatchObject({ class: "direct", model: ModelId.parse("example/cheap-chat") });
		expect(gate.events).toEqual(["authorize example/cheap-chat", "record 0 example/cheap-chat"]);
		expect(omp.sent).toEqual(["example/cheap-chat"]);
	});
});
