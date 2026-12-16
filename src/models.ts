import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { type Api, type AssistantMessage, completeSimple, type Model, retryTransientCompletion, type SimpleStreamOptions } from "@oh-my-pi/pi-ai";
import { withCredentialRedaction } from "@oh-my-pi/pi-ai/providers/transform-messages";
import { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import {
	disabledProviderIds,
	formatModelStringWithRouting,
	resolveModelOverride,
	resolveModelRoleValue,
	rolePriorityDefaults,
} from "@oh-my-pi/pi-coding-agent/config/model-resolver";
import { isKindRole, MODEL_ROLE_IDS, roleCandidatePool } from "@oh-my-pi/pi-coding-agent/config/model-roles";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { detectPastedSecrets } from "@oh-my-pi/pi-coding-agent/secrets/detect";
import { discoverSessionAuthStorage } from "@oh-my-pi/pi-coding-agent/session/auth-broker-config";
import { cfgRetryFallbackChains } from "@oh-my-pi/pi-coding-agent/session/settings";
import {
	concreteThinkingLevel,
	shouldDisableReasoning,
	toReasoningEffort,
} from "@oh-my-pi/pi-coding-agent/thinking/levels";
import type { FallbackPolicy } from "./config";
import { type Complete, InvalidReply, ModelId, type ModelPlan, type Selector } from "./domain";

/**
 * Admission for each provider request, fallbacks and retries included. `admit` throws to stop before a
 * request is sent; `record` receives the cost a finished request reported (0 when the provider reports
 * none). Both name the model when the caller knows it; without one the gate assumes the costliest.
 * `authorize`, when present, replaces `admit` for the first request to a named candidate and may ask
 * before it spends beyond the approved limit; retries within an attempt still use `admit`.
 */
export interface AttemptGate {
	admit(model?: ModelId): void;
	authorize?(model: ModelId): Promise<void>;
	record(cost: number, model?: ModelId): void;
}

/** Admits the first request to a named candidate, through `authorize` when the gate has one. */
export async function admitCandidate(gate: AttemptGate | undefined, model: ModelId): Promise<void> {
	if (gate?.authorize) await gate.authorize(model);
	else gate?.admit(model);
}

/** A plan with the spending policy for its fallbacks; `primary-only` tries only the primary's first model. */
export type PolicyPlan = ModelPlan & { fallbackPolicy?: FallbackPolicy };

/**
 * Admission for the extra requests a backend sends within one attempt, such as transient retries. The
 * caller admits the first request and records the reply it receives; the backend admits each later
 * request and records the usage of each reply that a later one replaced.
 */
export interface RetryGate {
	admit(): void;
	record(usage: AssistantMessage["usage"] | undefined): void;
}

export type GatedComplete = <T>(system: string, input: string, decode: (text: string) => T, gate?: AttemptGate) =>
	Promise<{ value: T; model: ModelId }>;

type InferenceOptions = Pick<SimpleStreamOptions, "reasoning" | "disableReasoning">;

export interface ModelClient {
	complete: GatedComplete;
	/** The provider options for this resolved model, independent of the role or alias naming it. */
	inferenceFor(model: ModelId): InferenceOptions;
	/** Prices of every candidate in attempt order, so a budget check can assume the most expensive fallback. */
	pricing: Pricing[];
	/** Tokens and billed cost of every reply so far, including replies that failed validation. */
	usage: Usage;
	close: () => void | Promise<void>;
}

export interface Usage {
	input: number;
	output: number;
	/** USD the providers reported; 0 when they report none. */
	cost: number;
}

/** USD per million tokens. `known` is false when the catalog has no price, which is not the same as free. */
export interface Pricing {
	model: ModelId;
	known: boolean;
	input: number;
	output: number;
}

export function pricingOf(candidate: Pick<Candidate, "model" | "id">): Pricing {
	const { cost, pricingStatus } = candidate.model;
	const priced = cost.input > 0 || cost.output > 0;
	const known = priced || pricingStatus === "free" || pricingStatus === "included";
	return { model: candidate.id, known, input: priced ? cost.input : 0, output: priced ? cost.output : 0 };
}

/** An OMP model role name (`smol` for `@smol`). */
export type RoleId = string & { readonly __brand: "RoleId" };

export type ParsedSelector = { kind: "role"; role: RoleId } | { kind: "model"; selector: Selector };

/** `@role` names a role; anything else is an explicit `provider/model[:level]`, never read as a role alias. */
export function parseSelector(selector: Selector): ParsedSelector {
	return selector.startsWith("@")
		? { kind: "role", role: selector.slice(1) as RoleId }
		: { kind: "model", selector };
}

type ThinkingLevel = Parameters<typeof concreteThinkingLevel>[0];

function inferenceOptions(thinkingLevel: ThinkingLevel): InferenceOptions {
	const level = concreteThinkingLevel(thinkingLevel);
	return {
		reasoning: toReasoningEffort(level),
		disableReasoning: shouldDisableReasoning(level) || undefined,
	};
}

export interface Candidate {
	model: Model<Api>;
	id: ModelId;
	thinkingLevel?: ThinkingLevel;
	/** The plan entry that produced this candidate. */
	source: Selector;
}

export interface CompletionRequest {
	system: string;
	input: string;
	thinkingLevel?: ThinkingLevel;
}

/** The OMP surface the client runs on; the SDK one in production, a fake in tests. */
export interface ModelBackend {
	readonly settings: Settings;
	/** Available models a role may use, or every available model when `role` is undefined. */
	pool(role?: RoleId): readonly Model<Api>[];
	/** Catalog lookup regardless of credentials, for diagnostics only. */
	find(provider: string, id: string): Model<Api> | undefined;
	/** Runs one completion; `undefined` when the model has no usable credential. */
	send(model: Model<Api>, request: CompletionRequest, retries?: RetryGate): Promise<AssistantMessage | undefined>;
	close(): void | Promise<void>;
}

export class ModelPlanError extends Error {
	override name = "ModelPlanError";
}

export class ModelCompletionError extends Error {
	override name = "ModelCompletionError";
	constructor(readonly attempts: readonly { model: ModelId; reason: string }[]) {
		super(
			attempts.length === 0
				? "No model candidates to try"
				: `Every model failed:\n${attempts.map(a => `  ${a.model}: ${a.reason}`).join("\n")}`,
		);
	}
}

/** Replaces credentials the OMP secret detector recognizes. */
export function redactCredentials(text: string): string {
	const spans = detectPastedSecrets(text).toSorted((a, b) => a.start - b.start);
	if (spans.length === 0) return text;
	let out = "";
	let cursor = 0;
	for (const span of spans) {
		if (span.start < cursor) continue;
		out += `${text.slice(cursor, span.start)}[REDACTED:${span.label}]`;
		cursor = span.end;
	}
	return out + text.slice(cursor);
}

const MAX_REASON_CHARS = 300;

function reasonText(raw: unknown): string {
	const text = raw instanceof Error ? raw.message : typeof raw === "string" ? raw : String(raw);
	const line = redactCredentials(text.replace(/\s+/g, " ").trim()) || "unknown error";
	return line.length > MAX_REASON_CHARS ? `${line.slice(0, MAX_REASON_CHARS)}…` : line;
}

function isTextModel(model: Model<Api>): boolean {
	const kind = model.kind ?? "chat";
	return kind === "chat" || kind === "tiny";
}

function isKnownRole(role: RoleId, settings: Settings): boolean {
	return MODEL_ROLE_IDS.some(id => id === role) || settings.getModelRole(role) !== undefined;
}

/**
 * The role's attempt order, as OMP's `resolveRoleChain`: its configured value (else its alias), then
 * `retry.fallbackChains.<role>` (else the role's built-in priority list). Implicit steps — an
 * unconfigured primary and the built-in list — resolve with the `default` role hidden, so neither OMP's
 * default-model inheritance (unconfigured `smol`/`slow`) nor a built-in `@default` entry can promote the
 * premium default model. Configured values and `@default` itself resolve unchanged.
 */
function roleCandidates(role: RoleId, source: Selector, backend: ModelBackend): Candidate[] {
	const { settings } = backend;
	const configured = settings.getModelRole(role)?.trim();
	const chain = cfgRetryFallbackChains.get(settings)[role];
	const explicitRole = role === "default" || Boolean(configured);
	const steps = [
		{ selector: configured || `@${role}`, explicit: explicitRole },
		...(Array.isArray(chain)
			? chain.map(selector => ({ selector, explicit: true }))
			: rolePriorityDefaults(role).map(selector => ({ selector, explicit: false }))),
	];
	const withoutDefault = {
		getModelRole: (name: string) => (name === "default" ? undefined : settings.getModelRole(name)),
	};
	const pool = backend.pool(role).filter(isTextModel);
	const candidates: Candidate[] = [];
	for (const { selector, explicit } of steps) {
		const resolved = resolveModelRoleValue(selector, pool, {
			settings,
			roleLookup: explicit ? settings : withoutDefault,
		});
		if (resolved.model) candidates.push(candidate(resolved.model, source, resolved.thinkingLevel));
	}
	return candidates;
}

function explicitCandidate(selector: Selector, backend: ModelBackend): Candidate | undefined {
	const pool = backend.pool().filter(isTextModel);
	const resolved = resolveModelOverride([selector], { getAvailable: () => pool }, backend.settings, {
		exactOnly: true,
	});
	return resolved.model ? candidate(resolved.model, selector, resolved.thinkingLevel) : undefined;
}

function candidate(model: Model<Api>, source: Selector, thinkingLevel: ThinkingLevel): Candidate {
	const result: Candidate = { model, id: ModelId.parse(formatModelStringWithRouting(model)), source };
	if (thinkingLevel !== undefined) result.thinkingLevel = thinkingLevel;
	return result;
}

function unresolvedReason(entry: ParsedSelector, backend: ModelBackend): string {
	if (entry.kind === "role") {
		const { role } = entry;
		if (!isKnownRole(role, backend.settings)) {
			return `@${role} is not a built-in OMP role and modelRoles.${role} is not configured`;
		}
		if (isKindRole(role)) return `@${role} is a non-text model role`;
		return `@${role} matched no available text model; configure modelRoles.${role} or retry.fallbackChains.${role}, or log in to a provider serving its defaults (the default model is never used implicitly; list @default to allow it)`;
	}
	const slash = entry.selector.indexOf("/");
	const provider = entry.selector.slice(0, slash);
	const id = entry.selector.slice(slash + 1);
	const known = backend.find(provider, id) ?? backend.find(provider, id.replace(/:[^:/]*$/, ""));
	if (!known) return `${entry.selector} is not in the OMP model catalog`;
	if (!isTextModel(known)) return `${entry.selector} is not a text model`;
	return `${entry.selector} has no configured credentials, or provider ${provider} is disabled`;
}

/** Ordered, de-duplicated candidates for the plan: the primary's chain, then each fallback's. */
export function resolveCandidates(plan: ModelPlan, backend: ModelBackend): Candidate[] {
	const seen = new Set<string>();
	const candidates: Candidate[] = [];
	const misses: string[] = [];
	for (const source of [plan.model, ...plan.fallbacks]) {
		const entry = parseSelector(source);
		const found =
			entry.kind === "role"
				? isKnownRole(entry.role, backend.settings) && !isKindRole(entry.role)
					? roleCandidates(entry.role, source, backend)
					: []
				: [explicitCandidate(source, backend)].filter(c => c !== undefined);
		if (found.length === 0) misses.push(unresolvedReason(entry, backend));
		for (const c of found) {
			if (seen.has(c.id)) continue;
			seen.add(c.id);
			candidates.push(c);
		}
	}
	if (candidates.length === 0) {
		throw new ModelPlanError(`No usable model for ${plan.model}:\n${misses.map(m => `  ${m}`).join("\n")}`);
	}
	return candidates;
}

function responseText(message: AssistantMessage): string {
	let text = "";
	for (const block of message.content) if (block.type === "text") text += block.text;
	return text.trim();
}

/** Try the next configured candidate if the reply fails this operation's validation. */
export function createComplete(candidates: readonly Candidate[], backend: ModelBackend, usage?: Usage): GatedComplete {
	return async (system, input, decode, gate) => {
		const request = { system: redactCredentials(system), input: redactCredentials(input) };
		const attempts: { model: ModelId; reason: string }[] = [];
		for (const c of candidates) {
			let response: AssistantMessage | undefined;
			// Outside the attempt's failure handling: a refusal ends the completion instead of trying the next model.
			await admitCandidate(gate, c.id);
			const bill = (reply: AssistantMessage["usage"] | undefined) => {
				gate?.record(reply?.cost?.total ?? 0, c.id);
				if (usage && reply) {
					usage.input += reply.input;
					usage.output += reply.output;
					usage.cost += reply.cost?.total ?? 0;
				}
			};
			const refusals: unknown[] = [];
			const retries: RetryGate = {
				admit() {
					try {
						gate?.admit(c.id);
					} catch (error) {
						refusals.push(error);
						throw error;
					}
				},
				record: bill,
			};
			try {
				response = await backend.send(c.model, { ...request, thinkingLevel: c.thinkingLevel }, retries);
			} catch (error) {
				// A refused retry ends the completion, as a refused first request does.
				if (refusals.length) throw refusals[0];
				attempts.push({ model: c.id, reason: reasonText(error) });
				continue;
			}
			if (!response) {
				attempts.push({ model: c.id, reason: "no usable credential" });
				continue;
			}
			bill(response.usage);
			if (response.stopReason === "aborted") throw new Error(`Completion aborted on ${c.id}`);
			if (response.stopReason === "error") {
				attempts.push({ model: c.id, reason: reasonText(response.errorMessage ?? "provider error") });
				continue;
			}
			if (response.stopReason === "length") {
				attempts.push({ model: c.id, reason: "response truncated at the output token limit" });
				continue;
			}
			const text = responseText(response);
			if (!text) {
				attempts.push({ model: c.id, reason: "empty response" });
				continue;
			}
			try {
				return { value: decode(text), model: c.id };
			} catch (error) {
				if (!(error instanceof InvalidReply)) throw error;
				attempts.push({ model: c.id, reason: reasonText(error) });
			}
		}
		throw new ModelCompletionError(attempts);
	};
}

/**
 * Resolves the plan on `backend`; closes the backend when the plan cannot resolve. Under `primary-only`
 * the client tries only the primary's first resolved model: no role fallbacks and no plan fallbacks.
 */
export async function openModelWith(plan: PolicyPlan, backend: ModelBackend): Promise<ModelClient> {
	let candidates: Candidate[];
	try {
		candidates = plan.fallbackPolicy === "primary-only"
			? resolveCandidates({ model: plan.model, fallbacks: [] }, backend).slice(0, 1)
			: resolveCandidates(plan, backend);
	} catch (error) {
		await backend.close();
		throw error;
	}
	const usage: Usage = { input: 0, output: 0, cost: 0 };
	return {
		complete: createComplete(candidates, backend, usage),
		inferenceFor: model => inferenceOptions(candidates.find(c => c.id === model)!.thinkingLevel),
		pricing: candidates.map(pricingOf),
		usage,
		close: () => backend.close(),
	};
}

/**
 * OMP global settings only: an empty scratch directory stands in for the cwd so no project config is
 * read, and the grant-authority view drops every project layer.
 */
async function loadGlobalSettings(): Promise<Settings> {
	const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "omp-archive-"));
	try {
		return (await Settings.loadReadOnly({ cwd: scratch })).grantAuthority();
	} finally {
		fs.rmSync(scratch, { recursive: true, force: true });
	}
}

/**
 * OMP's global settings, credentials and model registry. Close it to release the credential store.
 * `offline` reads the catalog from cache only, with no online model discovery.
 */
export async function openOmp(offline = false): Promise<ModelBackend & { registry: ModelRegistry }> {
	const settings = await loadGlobalSettings();
	const authStorage = await discoverSessionAuthStorage(undefined, { settings });
	try {
		const registry = new ModelRegistry(authStorage, undefined, { settings });
		await registry.refresh(offline ? "offline" : "online-if-uncached");
		const disabled = disabledProviderIds(settings);
		const enabled = (models: Model<Api>[]) => models.filter(model => !disabled.has(model.provider));
		return {
			settings, registry,
			pool: role => enabled(role === undefined ? registry.getAvailable("all") : roleCandidatePool(role, settings, registry)),
			find: (provider, id) => registry.find(provider, id),
			async send(model, { system, input, thinkingLevel }, retries) {
				if (!(await registry.getApiKey(model))) return undefined;
				const inference = inferenceOptions(thinkingLevel);
				// The latest reply; a retry replaces it, so it is billed here rather than by the caller.
				let replaced: AssistantMessage | undefined;
				return withCredentialRedaction(true, () =>
					retryTransientCompletion(
						attempt => {
							if (attempt > 1) {
								if (replaced) retries?.record(replaced.usage);
								replaced = undefined;
								retries?.admit();
							}
							return completeSimple(
								model,
								{
									systemPrompt: system ? [system] : [],
									messages: [{ role: "user", content: input, timestamp: Date.now() }],
								},
								{
									apiKey: registry.resolver(model),
									...inference,
								},
							);
						},
						{
							provider: model.provider,
							onAttempt: message => {
								replaced = message;
							},
						},
					),
				);
			},
			close: () => authStorage.close(),
		};
	} catch (error) {
		authStorage.close();
		throw error;
	}
}

/**
 * Opens a text-completion client for `plan` over OMP's global settings, model registry, and credentials.
 * `offline` skips online model discovery, for plans that must not reach a provider.
 */
export async function openModel(plan: PolicyPlan, offline = false): Promise<ModelClient> {
	return openModelWith(plan, await openOmp(offline));
}
