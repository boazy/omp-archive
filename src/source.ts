import * as fs from "node:fs/promises";
import * as path from "node:path";
import { slugifyAdvisorName } from "@oh-my-pi/pi-coding-agent/advisor/config";
import { AdvisorEmissionGuard, normalizeAdvisorNote } from "@oh-my-pi/pi-coding-agent/advisor/emission-guard";
import { ADVISOR_TRANSCRIPT_STEM, isAdvisorTranscriptName } from "@oh-my-pi/pi-coding-agent/advisor/transcript-names";
import {
	type FileEntry,
	resolveSessionLeafId,
	type SessionEntry,
	type SessionHeader,
} from "@oh-my-pi/pi-coding-agent/session/session-entries";
import {
	listStatedSessionFiles,
	parseSessionFileName,
	readSessionInfo,
	type SessionInfo as ScannedSession,
	sessionDisplayName,
} from "@oh-my-pi/pi-coding-agent/session/session-listing";
import { loadEntriesFromFile } from "@oh-my-pi/pi-coding-agent/session/session-loader";
import { migrateToCurrentVersion } from "@oh-my-pi/pi-coding-agent/session/session-migrations";
import {
	type AdvisorNote,
	type CustomMessage,
	isUserTurnInitiator,
	SKILL_PROMPT_MESSAGE_TYPE,
} from "@oh-my-pi/pi-coding-agent/session/transcript/messages";
import { titleTextFromSkillPrompt } from "@oh-my-pi/pi-coding-agent/session/transcript/skill-title-input";
import { z } from "zod";
import { type Conversation, EntryId, type Message, ModelId, SessionId, type SessionInfo } from "./domain.ts";

const Effort = z.enum(["off", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"]);
type Effort = z.infer<typeof Effort>;
const Severity = z.enum(["nit", "concern", "blocker"]);
type Severity = z.infer<typeof Severity>;
/** Persisted advisor note (delivered card note or `advise` call arguments); unknown severities are dropped. */
const PersistedNote = z.object({
	note: z.string(),
	severity: Severity.optional().catch(undefined),
	advisor: z.string().optional().catch(undefined),
});
const AdvisorCardDetails = z.object({ notes: z.array(z.unknown()) });
const TextBlock = z.object({ type: z.literal("text"), text: z.string() });
const ADVISOR_CUSTOM_TYPE = "advisor";
const ADVISE_TOOL_NAME = "advise";
const JSONL_SUFFIX = ".jsonl";
const LIST_WORKERS = 16;

/**
 * Every top-level session file across all OMP projects of the active agent dir, newest first.
 * `sessionsRoot` overrides the agent dir's sessions root (one directory per project).
 */
export async function listSessions(sessionsRoot?: string): Promise<SessionInfo[]> {
	const files = await listStatedSessionFiles({ sessionsRoot });
	// Bounded workers keep thousands of transcripts from exhausting file descriptors.
	const infos: Array<ScannedSession | undefined> = new Array(files.length);
	let next = 0;
	await Promise.all(
		Array.from({ length: Math.min(LIST_WORKERS, files.length) }, async () => {
			while (next < files.length) {
				const index = next++;
				infos[index] = await readSessionInfo(files[index].file);
			}
		}),
	);
	const sessions: SessionInfo[] = [];
	for (const info of infos) {
		if (!info) continue;
		const id = SessionId.safeParse(info.id);
		if (!id.success) continue;
		const modified = info.modified.getTime();
		const headerCreated = info.created.getTime();
		sessions.push({
			id: id.data,
			file: info.path,
			project: info.cwd || path.basename(path.dirname(info.path)),
			title: sessionDisplayName(info),
			created: Number.isFinite(headerCreated)
				? headerCreated
				: (parseSessionFileName(info.path)?.createdAt ?? modified),
			modified,
		});
	}
	return sessions;
}

/** Retained conversation of one session: every tree branch plus its advisor transcripts. */
export async function readSession(info: SessionInfo): Promise<Conversation> {
	const { header, entries } = await loadTranscript(info.file);
	const primary = convertPrimary(entries, info.created);
	const advisors = await readAdvisorTranscripts(info, primary.messages);
	const leafId = resolveSessionLeafId(entries);
	const leaf = leafId === null ? undefined : primary.nearest.get(leafId);
	const conversation: Conversation = { ...info, messages: [...primary.messages, ...advisors] };
	if (typeof header.parentSession === "string" && header.parentSession) {
		conversation.parentSession = header.parentSession;
	}
	if (leaf) conversation.leaf = leaf;
	return conversation;
}

interface Transcript {
	header: SessionHeader;
	entries: SessionEntry[];
}

async function loadTranscript(file: string): Promise<Transcript> {
	const loaded: FileEntry[] = await loadEntriesFromFile(file, undefined, { throwIfMissing: true });
	const header = loaded[0];
	if (header?.type !== "session") throw new Error(`Not an OMP session transcript: ${file}`);
	// Migration only rewrites the in-memory copy; nothing is persisted.
	migrateToCurrentVersion(loaded);
	const entries = loaded.filter(
		(entry): entry is SessionEntry => entry.type !== "session" && typeof entry.id === "string" && entry.id.length > 0,
	);
	return { header, entries };
}

/** One retained message drafted from an entry, before tree linking. */
interface Part {
	role: Message["role"];
	text: string;
	model?: ModelId;
	effort?: Effort;
	severity?: Severity;
	advisor?: string;
}

interface Converted {
	messages: Message[];
	/** Entry id → nearest retained message id at or above it. */
	nearest: Map<string, EntryId | null>;
}

/**
 * Walk a transcript tree parent-first, turning each entry into zero or more retained messages
 * linked to the nearest retained ancestor. `qualify` maps entry ids into the output id space.
 */
function convertTree(
	entries: readonly SessionEntry[],
	fallbackTimestamp: number,
	qualify: (id: string) => string,
	extract: (entry: SessionEntry, effort: Effort | undefined) => Part[],
	labels: ReadonlyMap<string, string> = new Map(),
): Converted {
	const messages: Message[] = [];
	const nearest = new Map<string, EntryId | null>();
	const effortAt = new Map<SessionEntry, Effort | undefined>();
	const timeAt = new Map<SessionEntry, number>();
	const pendingLabels = new Map<EntryId, string>();
	for (const [entry, parent] of parentFirst(entries)) {
		const parentNearest = parent ? (nearest.get(parent.id) ?? null) : null;
		let effort = parent ? effortAt.get(parent) : undefined;
		if (entry.type === "thinking_level_change") {
			effort = entry.thinkingLevel === null ? "off" : Effort.safeParse(entry.thinkingLevel).data;
		}
		effortAt.set(entry, effort);
		const timestamp = entryTimestamp(entry) ?? (parent ? timeAt.get(parent) : undefined) ?? fallbackTimestamp;
		timeAt.set(entry, timestamp);

		let last = parentNearest;
		const parts = extract(entry, effort);
		const label = labels.get(entry.id);
		parts.forEach((part, index) => {
			const id = EntryId.parse(qualify(index === 0 ? entry.id : `${entry.id}#${index + 1}`));
			const message: Message = { id, parent: last, timestamp, role: part.role, text: part.text };
			if (part.model) message.model = part.model;
			const level = part.role === "assistant" ? effort : part.effort;
			if (level) message.effort = level;
			if (part.severity) message.severity = part.severity;
			if (part.advisor) message.advisor = part.advisor;
			if (index === 0 && label) message.label = label;
			messages.push(message);
			last = id;
		});
		// A label on a filtered entry marks the conversation at its nearest retained ancestor.
		if (parts.length === 0 && label && parentNearest && !pendingLabels.has(parentNearest)) {
			pendingLabels.set(parentNearest, label);
		}
		nearest.set(entry.id, last);
	}
	for (const message of messages) {
		const label = pendingLabels.get(message.id);
		if (label && !message.label) message.label = label;
	}
	return { messages, nearest };
}

/** Entries ordered so every parent precedes its children, keeping file order otherwise; cycles and dangling parents become roots. */
function parentFirst(entries: readonly SessionEntry[]): Array<[SessionEntry, SessionEntry | undefined]> {
	const byId = new Map<string, SessionEntry>();
	for (const entry of entries) if (!byId.has(entry.id)) byId.set(entry.id, entry);
	const parentOf = (entry: SessionEntry): SessionEntry | undefined =>
		typeof entry.parentId === "string" ? byId.get(entry.parentId) : undefined;
	const done = new Set<SessionEntry>();
	const ordered: Array<[SessionEntry, SessionEntry | undefined]> = [];
	for (const start of entries) {
		const chain: SessionEntry[] = [];
		const onChain = new Set<SessionEntry>();
		for (let current = start as SessionEntry | undefined; current && !done.has(current) && !onChain.has(current); current = parentOf(current)) {
			chain.push(current);
			onChain.add(current);
		}
		for (let i = chain.length - 1; i >= 0; i--) {
			const entry = chain[i];
			const parent = parentOf(entry);
			ordered.push([entry, parent && done.has(parent) ? parent : undefined]);
			done.add(entry);
		}
	}
	return ordered;
}

function convertPrimary(entries: readonly SessionEntry[], fallbackTimestamp: number): Converted {
	const labels = new Map<string, string>();
	for (const entry of entries) {
		if (entry.type !== "label" || typeof entry.targetId !== "string") continue;
		if (typeof entry.label === "string" && entry.label.trim()) labels.set(entry.targetId, entry.label);
		else labels.delete(entry.targetId);
	}
	return convertTree(entries, fallbackTimestamp, id => id, primaryParts, labels);
}

function primaryParts(entry: SessionEntry): Part[] {
	if (entry.type === "custom_message") return customParts({ ...entry, role: "custom" });
	if (entry.type !== "message") return [];
	const message = entry.message;
	switch (message.role) {
		case "user": {
			if (message.synthetic || message.attribution === "agent" || message.parentIrc) return [];
			const text = contentText(message.content);
			return text ? [{ role: "user", text }] : [];
		}
		case "assistant": {
			const text = contentText(message.content);
			if (!text) return [];
			const model = modelOf(message.provider, message.model);
			return [model ? { role: "assistant", text, model } : { role: "assistant", text }];
		}
		case "custom":
			return customParts(message);
		default:
			return [];
	}
}

type CustomRecord = Pick<CustomMessage, "role" | "customType" | "content" | "details" | "attribution">;

function customParts(message: CustomRecord): Part[] {
	if (message.customType === ADVISOR_CUSTOM_TYPE) {
		const notes = advisorNotes(message.details);
		if (!notes) {
			const text = contentText(message.content);
			return text ? [{ role: "advisor", text }] : [];
		}
		return notes.map(note => advisorPart(note.note, note.severity, note.advisor));
	}
	if (!isUserTurnInitiator({ ...message, display: true, timestamp: 0 })) return [];
	const text =
		message.customType === SKILL_PROMPT_MESSAGE_TYPE ? titleTextFromSkillPrompt(message) : contentText(message.content);
	return text ? [{ role: "user", text }] : [];
}

function advisorNotes(details: unknown): AdvisorNote[] | undefined {
	const card = AdvisorCardDetails.safeParse(details);
	if (!card.success) return undefined;
	const notes: AdvisorNote[] = [];
	for (const raw of card.data.notes) {
		const parsed = PersistedNote.safeParse(raw);
		if (!parsed.success || !parsed.data.note.trim()) continue;
		const note: AdvisorNote = { note: parsed.data.note };
		if (parsed.data.severity) note.severity = parsed.data.severity;
		if (parsed.data.advisor) note.advisor = parsed.data.advisor;
		notes.push(note);
	}
	return notes.length > 0 ? notes : undefined;
}

function advisorPart(text: string, severity: Severity | undefined, advisor: string | undefined): Part {
	const part: Part = { role: "advisor", text };
	if (severity) part.severity = severity;
	if (advisor) part.advisor = advisor;
	return part;
}

/**
 * Substantive replies and undelivered `advise` notes from each `__advisor[.<slug>].jsonl` beside the session.
 * Merge matching notes into their delivery point in the primary conversation.
 */
async function readAdvisorTranscripts(info: SessionInfo, primary: readonly Message[]): Promise<Message[]> {
	if (!info.file.endsWith(JSONL_SUFFIX)) return [];
	const dir = info.file.slice(0, -JSONL_SUFFIX.length);
	let names: string[];
	try {
		names = (await fs.readdir(dir, { withFileTypes: true }))
			.filter(dirent => dirent.isFile() && isAdvisorTranscriptName(dirent.name))
			.map(dirent => dirent.name)
			.sort();
	} catch (err) {
		const code = err instanceof Error && "code" in err ? err.code : undefined;
		if (code === "ENOENT" || code === "ENOTDIR") return [];
		throw err;
	}
	// Stack deliveries newest first so repeated notes match earlier model calls first.
	const remaining = new Map<string, Message[]>();
	const displayNames = new Map<string, string>();
	for (let i = primary.length - 1; i >= 0; i--) {
		const note = primary[i];
		if (note.role !== "advisor") continue;
		const slug = note.advisor ? slugifyAdvisorName(note.advisor) : "";
		if (note.advisor) displayNames.set(slug, note.advisor);
		const key = `${slug}\0${normalizeAdvisorNote(note.text)}`;
		const deliveries = remaining.get(key);
		if (deliveries) deliveries.push(note);
		else remaining.set(key, [note]);
	}
	const messages: Message[] = [];
	for (const name of names) {
		const stem = name.slice(0, -JSONL_SUFFIX.length);
		const slug = stem === ADVISOR_TRANSCRIPT_STEM ? "" : stem.slice(ADVISOR_TRANSCRIPT_STEM.length + 1);
		const advisor = slug ? (displayNames.get(slug) ?? slug) : undefined;
		const { entries } = await loadTranscript(path.join(dir, name));
		const takeDelivery = (note: string) => remaining.get(`${slug}\0${normalizeAdvisorNote(note)}`)?.pop();
		const converted = convertTree(
			entries,
			info.created,
			id => `${stem}:${id}`,
			(entry, effort) => advisorParts(entry, effort, advisor, takeDelivery),
		);
		messages.push(...converted.messages);
	}
	return messages;
}

function advisorParts(
	entry: SessionEntry,
	effort: Effort | undefined,
	advisor: string | undefined,
	takeDelivery: (note: string) => Message | undefined,
): Part[] {
	if (entry.type !== "message" || entry.message.role !== "assistant") return [];
	const message = entry.message;
	const model = modelOf(message.provider, message.model);
	const parts: Part[] = [];
	const pushText = (text: string) => {
		if (!isSubstantive(text)) return;
		parts.push({ role: "advisor", text, advisor, model, effort });
	};
	let text = "";
	let separated = false;
	for (const block of message.content) {
		if (block.type === "text") {
			if (typeof block.text !== "string") continue;
			text += separated && text ? `\n\n${block.text}` : block.text;
			separated = false;
			continue;
		}
		separated = true;
		if (block.type !== "toolCall" || block.name !== ADVISE_TOOL_NAME) continue;
		const args = PersistedNote.safeParse(block.arguments);
		if (!args.success || !isSubstantive(args.data.note)) continue;
		const delivery = takeDelivery(args.data.note);
		if (delivery) {
			if (model) delivery.model = model;
			if (effort) delivery.effort = effort;
			delivery.severity ??= args.data.severity;
			continue;
		}
		pushText(text);
		text = "";
		parts.push({ role: "advisor", text: args.data.note, severity: args.data.severity, advisor, model, effort });
	}
	pushText(text);
	return parts;
}

/**
 * Text a fresh advisor emission guard admits: not empty and not content-free filler.
 * Blocker rank skips the per-update budget, so only those two checks apply.
 */
function isSubstantive(text: string): boolean {
	return new AdvisorEmissionGuard().admit(text, { rank: 3, pending: false }).accepted;
}

/** Text blocks verbatim: adjacent blocks joined directly, blocks separated by non-text content joined by a blank line. */
function contentText(content: unknown): string | undefined {
	if (typeof content === "string") return content.trim() ? content : undefined;
	if (!Array.isArray(content)) return undefined;
	let text = "";
	let separated = false;
	for (const block of content) {
		const parsed = TextBlock.safeParse(block);
		if (parsed.success) {
			text += separated && text ? `\n\n${parsed.data.text}` : parsed.data.text;
			separated = false;
		} else {
			separated = true;
		}
	}
	return text.trim() ? text : undefined;
}

function modelOf(provider: unknown, model: unknown): ModelId | undefined {
	if (typeof provider !== "string" || typeof model !== "string" || model === "<synthetic>") return undefined;
	const parsed = ModelId.safeParse(`${provider}/${model}`);
	return parsed.success ? parsed.data : undefined;
}

function entryTimestamp(entry: SessionEntry): number | undefined {
	const parsed = typeof entry.timestamp === "string" ? Date.parse(entry.timestamp) : Number.NaN;
	if (Number.isFinite(parsed)) return parsed;
	const inner = entry.type === "message" ? entry.message.timestamp : undefined;
	return typeof inner === "number" && Number.isFinite(inner) ? inner : undefined;
}
