import { describe, expect, test } from "bun:test";
import type { Api, AssistantMessage, Model } from "@oh-my-pi/pi-ai";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { ask } from "../src/ask";
import { SearchCache } from "../src/cache";
import { Settings as ArchiveSettings } from "../src/config";
import { Store } from "../src/store";
import { EntryId, type Message, ModelId, type ModelPlan, Selector, SessionId } from "../src/domain";
import { extract, type Fact } from "../src/extract";
import { BudgetStop, Ledger, RunBudget } from "../src/budget";
import { meteredChatJudge } from "../src/judge";
import {
	type CompletionRequest,
	createComplete,
	type ModelBackend,
	ModelCompletionError,
	ModelPlanError,
	openModelWith,
	resolveCandidates,
	type RetryGate,
} from "../src/models";

function model(provider: string, id: string): Model<Api> {
	return {
		id,
		name: id,
		provider,
		api: "openai-completions",
		baseUrl: "http://127.0.0.1:9",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 8_192,
	} as unknown as Model<Api>;
}

const opus = model("anthropic", "claude-opus-4-8");
const haiku = model("anthropic", "claude-haiku-4-5");
const flash = model("google", "gemini-3.5-flash");
const local = model("ollama", "qwen3");

function reply(text: string, stopReason: AssistantMessage["stopReason"] = "stop", errorMessage?: string) {
	return { role: "assistant", content: [{ type: "text", text }], stopReason, errorMessage } as AssistantMessage;
}

type Send = (model: Model<Api>, request: CompletionRequest, retries?: RetryGate) => Promise<AssistantMessage | undefined>;

function fakeBackend(
	overrides: Record<string, unknown>,
	available: Model<Api>[],
	options: { catalog?: Model<Api>[]; send?: Send } = {},
) {
	const catalog = [...available, ...(options.catalog ?? [])];
	const backend = {
		closed: 0,
		sent: [] as { model: string; request: CompletionRequest }[],
		settings: Settings.isolated(overrides),
		pool: () => available,
		find: (provider: string, id: string) => catalog.find(m => m.provider === provider && m.id === id),
		async send(m: Model<Api>, request: CompletionRequest, retries?: RetryGate) {
			backend.sent.push({ model: `${m.provider}/${m.id}`, request });
			return options.send ? options.send(m, request, retries) : reply(`from ${m.id}`);
		},
		close() {
			backend.closed++;
		},
	} satisfies ModelBackend & Record<string, unknown>;
	return backend;
}

const plan = (primary: string, ...fallbacks: string[]): ModelPlan => ({
	model: Selector.parse(primary),
	fallbacks: fallbacks.map(s => Selector.parse(s)),
});

const ids = (p: ModelPlan, backend: ModelBackend) => resolveCandidates(p, backend).map((c): string => c.id);

describe("resolveCandidates", () => {
	test("an unconfigured @smol uses its built-in defaults, never the inherited default model", () => {
		const backend = fakeBackend({ modelRoles: { default: "anthropic/claude-opus-4-8" } }, [opus, haiku]);
		expect(ids(plan("@smol"), backend)).toEqual(["anthropic/claude-haiku-4-5"]);
	});

	test("an unconfigured @smol with only the default model available fails instead of using it", () => {
		const backend = fakeBackend({ modelRoles: { default: "anthropic/claude-opus-4-8" } }, [opus]);
		expect(() => resolveCandidates(plan("@smol"), backend)).toThrow(ModelPlanError);
		expect(() => resolveCandidates(plan("@smol"), backend)).toThrow(/list @default to allow it/);
	});

	test("an explicit @default fallback admits the default model after the role chain", () => {
		const backend = fakeBackend({ modelRoles: { default: "anthropic/claude-opus-4-8" } }, [opus, haiku]);
		expect(ids(plan("@smol", "@default"), backend)).toEqual(["anthropic/claude-haiku-4-5", "anthropic/claude-opus-4-8"]);
	});

	test("an unconfigured @tiny falling back through unconfigured @smol never reaches the default model", () => {
		const backend = fakeBackend({ modelRoles: { default: "anthropic/claude-opus-4-8" } }, [opus]);
		expect(() => resolveCandidates(plan("@tiny"), backend)).toThrow(ModelPlanError);
	});

	test("an unconfigured @tiny follows a configured @smol", () => {
		const backend = fakeBackend({ modelRoles: { smol: "google/gemini-3.5-flash" } }, [haiku, flash]);
		expect(ids(plan("@tiny"), backend)[0]).toBe("google/gemini-3.5-flash");
	});

	test("non-text kind roles are rejected", () => {
		const backend = fakeBackend({}, [haiku]);
		expect(() => resolveCandidates(plan("@image"), backend)).toThrow(/@image is a non-text model role/);
	});

	test("a configured role runs its configured value, then its retry chain, then plan fallbacks, without duplicates", () => {
		const backend = fakeBackend(
			{
				modelRoles: { smol: "google/gemini-3.5-flash", default: "anthropic/claude-opus-4-8" },
				"retry.fallbackChains": { smol: ["anthropic/claude-haiku-4-5", "google/gemini-3.5-flash"] },
			},
			[opus, haiku, flash, local],
		);
		expect(ids(plan("@smol", "anthropic/claude-haiku-4-5", "ollama/qwen3"), backend)).toEqual([
			"google/gemini-3.5-flash",
			"anthropic/claude-haiku-4-5",
			"ollama/qwen3",
		]);
	});

	test("a configured role that names @default resolves to the default model", () => {
		const backend = fakeBackend(
			{ modelRoles: { smol: "@default", default: "anthropic/claude-opus-4-8" }, "retry.fallbackChains": { smol: [] } },
			[opus, haiku],
		);
		expect(ids(plan("@smol"), backend)).toEqual(["anthropic/claude-opus-4-8"]);
	});

	test("a provider/model selector is never read as a role alias or fuzzy pattern", () => {
		const backend = fakeBackend({ modelRoles: { smol: "anthropic/claude-haiku-4-5" } }, [haiku]);
		expect(() => resolveCandidates(plan("pi/smol"), backend)).toThrow(/pi\/smol is not in the OMP model catalog/);
		expect(() => resolveCandidates(plan("anthropic/claude-haiku"), backend)).toThrow(ModelPlanError);
		expect(ids(plan("anthropic/claude-haiku-4-5"), backend)).toEqual(["anthropic/claude-haiku-4-5"]);
	});

	test("an unknown role is rejected rather than matched against model ids", () => {
		const backend = fakeBackend({}, [local]);
		expect(() => resolveCandidates(plan("@qwen3"), backend)).toThrow(/@qwen3 is not a built-in OMP role/);
	});

	test("a catalog model without credentials is reported as such, and later fallbacks still resolve", () => {
		const backend = fakeBackend({}, [haiku], { catalog: [opus] });
		expect(() => resolveCandidates(plan("anthropic/claude-opus-4-8"), backend)).toThrow(/has no configured credentials/);
		expect(ids(plan("anthropic/claude-opus-4-8", "anthropic/claude-haiku-4-5"), backend)).toEqual([
			"anthropic/claude-haiku-4-5",
		]);
	});
});

describe("createComplete", () => {
	// A fake AWS access-key shape, assembled so it never appears literally in the source.
	const token = ["AKIA", "Q7XK2M9PZ4TB8WLR"].join("");

	test("falls through missing credentials, provider errors, truncation and empty replies in order", async () => {
		const outcomes: Record<string, AssistantMessage | undefined> = {
			"claude-opus-4-8": undefined,
			"claude-haiku-4-5": reply("", "error", "429 rate limited"),
			"gemini-3.5-flash": reply("partial", "length"),
			qwen3: reply("  summary  "),
		};
		const backend = fakeBackend({}, [opus, haiku, flash, local], { send: async m => outcomes[m.id] });
		const candidates = resolveCandidates(
			plan("anthropic/claude-opus-4-8", "anthropic/claude-haiku-4-5", "google/gemini-3.5-flash", "ollama/qwen3"),
			backend,
		);
		const result = await createComplete(candidates, backend)("sys", "in", String);
		expect(result).toEqual({ value: "summary", model: ModelId.parse("ollama/qwen3") });
		expect(backend.sent.map(s => s.model)).toEqual([
			"anthropic/claude-opus-4-8",
			"anthropic/claude-haiku-4-5",
			"google/gemini-3.5-flash",
			"ollama/qwen3",
		]);
	});

	test("sends only the caller's system and input, with recognizable credentials redacted", async () => {
		const backend = fakeBackend({}, [haiku]);
		const complete = createComplete(resolveCandidates(plan("anthropic/claude-haiku-4-5"), backend), backend);
		await complete(`system ${token}`, `user pasted ${token} here`, String);
		const [{ request }] = backend.sent;
		expect(Object.keys(request).sort()).toEqual(["input", "system", "thinkingLevel"]);
		expect(request.system).not.toContain(token);
		expect(request.input).not.toContain(token);
		expect(request.input).toStartWith("user pasted ");
		expect(request.input).toEndWith(" here");
	});

	test("reports every failed attempt without leaking credentials from provider errors", async () => {
		const backend = fakeBackend({}, [haiku, flash], {
			send: async m => {
				if (m.id === "gemini-3.5-flash") throw new Error(`bad key ${token}`);
				return reply("", "error", `401 invalid ${token}`);
			},
		});
		const complete = createComplete(
			resolveCandidates(plan("anthropic/claude-haiku-4-5", "google/gemini-3.5-flash"), backend),
			backend,
		);
		const error = await complete("s", "i", String).then(
			() => undefined,
			e => e,
		);
		expect(error).toBeInstanceOf(ModelCompletionError);
		expect((error as ModelCompletionError).attempts.map((a): string => a.model)).toEqual([
			"anthropic/claude-haiku-4-5",
			"google/gemini-3.5-flash",
		]);
		expect((error as Error).message).not.toContain(token);
		expect((error as Error).message).toContain("401 invalid");
	});

	const source: Message = { id: EntryId.parse("a1"), role: "assistant", text: "Use SQLite.", timestamp: 1, parent: null };
	const decision = { kind: "decision", subject: "Database", content: "SQLite", sources: [source.id], status: "confirmed" } satisfies Fact;
	const valid = { summary: "Chose SQLite", tags: ["storage"], facts: [{ ...decision, ref: "f1" }] };
	const chain = plan("anthropic/claude-haiku-4-5", "google/gemini-3.5-flash");

	test.each([
		"not JSON",
		JSON.stringify({ ...valid, tags: "not an array" }),
		JSON.stringify({ ...valid, facts: [{ ...valid.facts[0], sources: ["unknown"] }] }),
		JSON.stringify({ ...valid, relations: [{ from: "f1", type: "accepts", to: "f9" }] }),
		JSON.stringify({ ...valid, facts: [valid.facts[0], valid.facts[0]] }),
	])("only a valid extraction wins the fallback chain: %s", async invalid => {
		const backend = fakeBackend({}, [haiku, flash], {
			send: async m => reply(m.id === haiku.id ? invalid : JSON.stringify(valid)),
		});
		const complete = createComplete(resolveCandidates(chain, backend), backend);
		const result = await extract([source], 4096, complete);
		expect(result.facts).toEqual([decision]);
		expect(result.models).toEqual([ModelId.parse("google/gemini-3.5-flash")]);
		expect(backend.sent).toHaveLength(2);
	});

	test("exhausted extraction errors identify the field without printing private reply content", async () => {
		const backend = fakeBackend({}, [haiku, flash], {
			send: async m => reply(m.id === haiku.id ? "private text" : JSON.stringify({
				...valid, facts: [{ ...valid.facts[0], kind: "private text" }],
			})),
		});
		const complete = createComplete(resolveCandidates(chain, backend), backend);
		const failure = await extract([source], 4096, complete).catch(error => error);
		expect(failure).toBeInstanceOf(ModelCompletionError);
		expect(failure.message).toContain("Invalid extraction JSON");
		expect(failure.message).toContain("facts.0.kind");
		expect(failure.message).not.toContain("private text");
	});

	test("each attempt passes the gate, and a refusal stops before the fallback is sent", async () => {
		const backend = fakeBackend({}, [haiku, flash], {
			send: async m => ({ ...reply(m.id === haiku.id ? "" : "ok", m.id === haiku.id ? "error" : "stop", "overloaded"),
				usage: { input: 10, output: 1, cost: { total: 0.01 } } }) as AssistantMessage,
		});
		const complete = createComplete(resolveCandidates(chain, backend), backend);
		const events: string[] = [];
		const refuseSecond = { admit() { if (events.includes("admit")) throw new Error("over budget"); events.push("admit"); }, record(cost: number) { events.push(`record ${cost}`); } };
		await expect(complete("s", "i", String, refuseSecond)).rejects.toThrow("over budget");
		expect(events).toEqual(["admit", "record 0.01"]);
		expect(backend.sent.map(s => s.model)).toEqual(["anthropic/claude-haiku-4-5"]);
		const allow = { admit() { events.push("admit"); }, record(cost: number) { events.push(`record ${cost}`); } };
		events.length = 0;
		expect((await complete("s", "i", String, allow)).value).toBe("ok");
		expect(events).toEqual(["admit", "record 0.01", "admit", "record 0.01"]);
	});

	test("a backend retry is admitted and billed under its model, and a refused retry stops the chain", async () => {
		const usage = (cost: number) => ({ input: 10, output: 1, cost: { total: cost } }) as AssistantMessage["usage"];
		const backend = fakeBackend({}, [haiku, flash], {
			// One transient failure replaced by a retry, as the SDK backend's retry loop does.
			send: async (_m, _request, retries) => {
				retries?.record(usage(0.02));
				retries?.admit();
				return { ...reply("ok"), usage: usage(0.01) } as AssistantMessage;
			},
		});
		const complete = createComplete(resolveCandidates(chain, backend), backend);
		const events: string[] = [];
		let admits = 0;
		let allowed = Number.POSITIVE_INFINITY;
		const gate = {
			admit(model?: ModelId) {
				if (++admits > allowed) throw new Error("over budget");
				events.push(`admit ${model}`);
			},
			record(cost: number, model?: ModelId) {
				events.push(`record ${cost} ${model}`);
			},
		};
		expect((await complete("s", "i", String, gate)).value).toBe("ok");
		expect(events).toEqual([
			"admit anthropic/claude-haiku-4-5",
			"record 0.02 anthropic/claude-haiku-4-5",
			"admit anthropic/claude-haiku-4-5",
			"record 0.01 anthropic/claude-haiku-4-5",
		]);
		// Only the first request is allowed: the refused retry must not fall through to the next model.
		admits = 0;
		allowed = 1;
		backend.sent.length = 0;
		await expect(complete("s", "i", String, gate)).rejects.toThrow("over budget");
		expect(backend.sent.map(s => s.model)).toEqual(["anthropic/claude-haiku-4-5"]);
	});

	test("an aborted reply stops the chain", async () => {
		const backend = fakeBackend({}, [haiku, flash], { send: async () => reply("", "aborted") });
		const complete = createComplete(
			resolveCandidates(plan("anthropic/claude-haiku-4-5", "google/gemini-3.5-flash"), backend),
			backend,
		);
		await expect(complete("s", "i", String)).rejects.toThrow(/aborted/);
		expect(backend.sent).toHaveLength(1);
	});
});

test.each([true, false])("the SDK chat judge cannot retry an invalid label above its budget (priced=%s)", async known => {
	const backend = fakeBackend({}, [haiku], { send: async () => reply("unrecognized-label") });
	const candidates = resolveCandidates(plan("anthropic/claude-haiku-4-5"), backend);
	const budget = new RunBudget({ maxCostUsd: 0.001, maxUnpricedCandidates: 1 });
	const ledger = new Ledger();
	const gate = budget.gate([{ model: candidates[0].id, known, input: known ? 1 : 0, output: 0 }],
		{ input: 900, output: 1, candidates: 1 }, ledger);
	const judge = meteredChatJudge(haiku, createComplete(candidates, backend), gate);
	const request = { state: "A sample fact", questions: { relevance: { type: "choice" as const,
		instructions: "Does this answer the question?", criteria: { direct: "It does", irrelevant: "It does not" } } } };
	await expect(judge.judge(request)).rejects.toBeInstanceOf(BudgetStop);
	expect(backend.sent).toHaveLength(1);
	expect(ledger.requests).toBe(1);
	expect(budget.unpriced).toBe(known ? 0 : 1);
	expect(budget.spent).toBeCloseTo(known ? 0.0009 : 0);
});

test("a corrected chat judgment bills both tries and gives the SDK answer", async () => {
	let sent = 0;
	const backend = fakeBackend({}, [haiku], { send: async () => reply(++sent === 1 ? "unrecognized-label" : "direct") });
	const candidates = resolveCandidates(plan("anthropic/claude-haiku-4-5"), backend);
	const ledger = new Ledger();
	const budget = new RunBudget({ maxCostUsd: 0, maxUnpricedCandidates: 2 });
	const gate = budget.gate([{ model: candidates[0].id, known: false, input: 0, output: 0 }],
		{ input: 900, output: 1, candidates: 1 }, ledger);
	const result = await meteredChatJudge(haiku, createComplete(candidates, backend), gate).judge({
		state: "An example", questions: { relevance: { type: "choice", instructions: "Does this answer the question?",
			criteria: { direct: "It does", irrelevant: "It does not" } } },
	});
	expect(result.answers.relevance.choice).toBe("direct");
	expect(ledger.requests).toBe(2);
	expect(budget.unpriced).toBe(2);
});

test.each([false, true])("smol cache follows the answering model's resolved effort (fallback=%s)", async fallback => {
	const store = new Store(":memory:");
	const cache = new SearchCache(":memory:");
	const settings = ArchiveSettings.parse({});
	const source: Message = { id: EntryId.parse("a"), role: "assistant", text: "Choose linen.", timestamp: 1, parent: null };
	const target = { ...haiku, reasoning: true };
	try {
		store.save({ id: SessionId.parse("fabric"), project: "/example", title: "Fabric", file: "fixture",
			created: 1, modified: 1, messages: [source] },
			[{ ...source, originalBytes: source.text.length, preservation: "verbatim" }], {
				summary: "Fabric", tags: [], models: [],
				facts: [{ kind: "decision", status: "confirmed", subject: "Fabric", content: source.text, sources: [source.id] }],
			});
		const run = async (effort: string) => {
			const selector = `anthropic/claude-haiku-4-5${effort}`;
			const backend = fakeBackend({
				modelRoles: { smol: fallback ? "google/gemini-3.5-flash" : selector },
				"retry.fallbackChains": { smol: fallback ? [selector] : [] },
			}, [target, flash], {
				send: async (m, request) => {
					if (m.id === flash.id) return undefined;
					const classification = request.thinkingLevel === "high" ? "direct" : "supporting";
					return reply(JSON.stringify({ results: [{ id: "1", class: classification }] }));
				},
			});
			return ask(store, { question: "Which fabric?", engine: "smol", filters: {}, keywords: [], limit: 1,
				deep: false, context: false }, settings, {
				cache, llm: () => openModelWith(plan("@smol"), backend),
				judge: async () => { throw new Error("Unexpected judge"); }, confirm: async () => false,
			});
		};
		expect((await run(":low")).results[0].class).toBe("supporting");
		const high = await run(":high");
		expect(high.explain.cacheHits).toBe(0);
		expect(high.results[0].class).toBe("direct");
		expect((await run(":high")).explain.cacheHits).toBe(1);
		expect((await run(":low")).explain.cacheHits).toBe(1);
		expect((await run("")).explain.cacheHits).toBe(0);
		expect((await run(":off")).explain.cacheHits).toBe(0);
	} finally {
		cache.close();
		store.close();
	}
});

test("primary-only prices and tries only the primary's first model", async () => {
	const backend = fakeBackend(
		{ modelRoles: { smol: "anthropic/claude-haiku-4-5" }, "retry.fallbackChains": { smol: ["anthropic/claude-opus-4-8"] } },
		[opus, haiku, flash],
		{ send: async m => (m.id === haiku.id ? reply("", "error", "overloaded") : reply("ok")) },
	);
	const chain = { ...plan("@smol", "google/gemini-3.5-flash") };
	expect((await openModelWith(chain, backend)).pricing.map((p): string => p.model))
		.toEqual(["anthropic/claude-haiku-4-5", "anthropic/claude-opus-4-8", "google/gemini-3.5-flash"]);
	const client = await openModelWith({ ...chain, fallbackPolicy: "primary-only" }, backend);
	expect(client.pricing.map((p): string => p.model)).toEqual(["anthropic/claude-haiku-4-5"]);
	await expect(client.complete("s", "i", String)).rejects.toBeInstanceOf(ModelCompletionError);
	expect(backend.sent.map(s => s.model)).toEqual(["anthropic/claude-haiku-4-5"]);
});

test("authorize admits each candidate once in place of admit, and its refusal ends the chain", async () => {
	const backend = fakeBackend({}, [haiku, flash], {
		send: async (m, _request, retries) => {
			if (m.id === flash.id) return reply("ok");
			retries?.admit();
			return reply("", "error", "overloaded");
		},
	});
	const complete = createComplete(resolveCandidates(plan("anthropic/claude-haiku-4-5", "google/gemini-3.5-flash"), backend), backend);
	const events: string[] = [];
	const gate = (refuse?: string) => ({
		admit: (model?: ModelId) => void events.push(`admit ${model}`),
		authorize: async (model: ModelId) => {
			events.push(`authorize ${model}`);
			if (model === refuse) throw new BudgetStop("over budget", { limit: "cost", model, candidates: 1, required: 1, remaining: 0 });
		},
		record: () => {},
	});
	expect((await complete("s", "i", String, gate())).value).toBe("ok");
	// The transient retry stays synchronous; each candidate's first request goes through authorize.
	expect(events).toEqual(["authorize anthropic/claude-haiku-4-5", "admit anthropic/claude-haiku-4-5", "authorize google/gemini-3.5-flash"]);
	events.length = 0;
	backend.sent.length = 0;
	await expect(complete("s", "i", String, gate("google/gemini-3.5-flash"))).rejects.toBeInstanceOf(BudgetStop);
	expect(backend.sent.map(s => s.model)).toEqual(["anthropic/claude-haiku-4-5"]);
});

test("openModelWith closes the backend when the plan cannot resolve", async () => {
	const backend = fakeBackend({}, []);
	await expect(openModelWith(plan("@smol"), backend)).rejects.toThrow(ModelPlanError);
	expect(backend.closed).toBe(1);
});
