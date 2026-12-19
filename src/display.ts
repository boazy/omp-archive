import type { AskResult } from "./ask";
import type { BenchmarkReport } from "./benchmark";
import type { Settings } from "./config";
import type { EntryId, SessionId } from "./domain";
import type { InstallState } from "./embed-model";
import type { MaintenanceStats, RunDetail, RunStatus, RunSummary } from "./maintenance-log";
import type { RetrievalExplain } from "./semantic";
import type { IndexStatus } from "./semantic-index";
import type { ArchivedMessage, ContextView, Coverage, FactDetail, FactRecord, RelatedFacts, SearchHit, SessionListing, SessionView,
  Stats, Vacuum } from "./store";

// Human-readable terminal output for query commands. Plain text only: spaces, line breaks and a few
// box-drawing characters, so it stays readable without color.

// The config command prints its resolved file locations with the loaded settings.
export interface ConfigView {
  config: string;
  database: string;
  maintenance: string;
  settings: Settings;
}

/** `ompa embedding status`: the model, the index and what to do next. */
export interface EmbeddingStatusView {
  enabled: boolean;
  model: InstallState;
  profile: string;
  index: IndexStatus;
  next: string[];
}

export interface QueryResults {
  config: ConfigView;
  factSearch: { results: FactRecord[]; retrieval: RetrievalExplain };
  sessionSearch: { results: SearchHit[]; retrieval: RetrievalExplain };
  embeddingStatus: EmbeddingStatusView;
  stats: Stats;
  verify: Stats;
  vacuum: Vacuum;
  sessions: SessionListing[];
  search: SearchHit[];
  facts: FactRecord[];
  fact: FactDetail;
  related: RelatedFacts;
  context: ContextView;
  ask: Omit<AskResult, "explain"> & { explain?: AskResult["explain"] };
  coverage: Coverage & { archiveAfterDays: number };
  tree: SessionView;
  show: SessionView;
  message: ArchivedMessage & { session: SessionId };
  maintenanceRuns: RunSummary[];
  maintenanceRun: RunDetail;
  maintenanceStats: MaintenanceStats;
}
export type QueryCommand = keyof QueryResults;

const minWidth = 24;
const renderers: { [C in QueryCommand]: (result: QueryResults[C], width: number) => string[] } = {
  config: renderConfig,
  factSearch: (r, width) => [...renderFacts(r.results, width), "", "Retrieval", ...fields(retrievalRows(r.retrieval, "facts"), "  ")],
  sessionSearch: (r, width) => [...renderHits(r.results, width), "", "Retrieval", ...fields(retrievalRows(r.retrieval, "sessions"), "  ")],
  embeddingStatus: renderEmbeddingStatus,
  stats: renderStats,
  verify: (stats, width) => ["Integrity check passed.", "", ...renderStats(stats, width)],
  vacuum: ({ before, after }) => [after < before
    ? `Gave back ${size(before - after)}. The archive is now ${size(after)}.`
    : `The archive had no unused space to give back. It is ${size(after)}.`],
  sessions: renderListing,
  search: renderHits,
  facts: renderFacts,
  fact: renderFact,
  related: renderRelated,
  context: renderContext,
  ask: renderAsk,
  coverage: renderCoverage,
  tree: renderTree,
  show: renderShow,
  message: renderMessage,
  maintenanceRuns: renderRuns,
  maintenanceRun: renderRun,
  maintenanceStats: renderMaintenanceStats,
};

export function renderQuery<C extends QueryCommand>(command: C, result: QueryResults[C], width = 80): string {
  const columns = Number.isFinite(width) && width > 0 ? Math.max(minWidth, Math.floor(width)) : 80;
  return renderers[command](result, columns).join("\n");
}

// Text helpers. Archived text, titles and names are untrusted: they must not move the cursor, set the
// window title, or reorder the line with bidirectional overrides.

const segmenter = new Intl.Segmenter();
const controls = /[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g;
function clean(text: string, keepTabs = false) {
  const safe = Bun.stripANSI(text).replace(/\r\n?|[\u2028\u2029]/g, "\n").replace(controls, "");
  return keepTabs ? safe : safe.replaceAll("\t", "    ");
}

// One line, for identifiers and paths: keeps their spacing.
const inline = (text: string) => clean(text).replaceAll("\n", " ");
// One line, for prose excerpts: collapses all whitespace.
const excerpt = (text: string) => clean(text).replace(/\s+/g, " ").trim();

function truncate(text: string, width: number) {
  if (Bun.stringWidth(text) <= width) return text;
  let kept = "";
  let used = 0;
  for (const { segment } of segmenter.segment(text)) {
    const size = Bun.stringWidth(segment);
    if (used + size > width - 1) break;
    kept += segment;
    used += size;
  }
  return `${kept}…`;
}

// Break an overlong word only when it contains double-width characters (CJK text has no spaces).
// Other long words, such as URLs and paths, stay whole so that they can still be copied.
function breakWord(word: string, room: number) {
  const graphemes = Array.from(segmenter.segment(word), s => s.segment);
  const size = Bun.stringWidth(word);
  if (size <= room || size === graphemes.length) return [word];
  const pieces = [""];
  for (const g of graphemes) {
    if (Bun.stringWidth(pieces.at(-1)! + g) > room) pieces.push("");
    pieces[pieces.length - 1] += g;
  }
  return pieces;
}

// Let the terminal soft-wrap code. Inserting line breaks or replacing spaces can change a command.
function wrap(text: string, width: number, indent = "") {
  const room = Math.max(width - Bun.stringWidth(indent), 12);
  const lines: string[] = [];
  let fence: string | undefined;
  for (const source of text.split("\n")) {
    const marker = /^ {0,3}(`{3,}|~{3,})/.exec(source)?.[1];
    if (fence || marker || /^(?: {4}| {0,3}\t)/.test(source)) {
      if (!fence) fence = marker;
      else if (marker?.startsWith(fence) && source.trim() === marker) fence = undefined;
      lines.push(indent + source);
      continue;
    }
    const line = source.replaceAll("\t", "    ").trimEnd();
    if (Bun.stringWidth(line) <= room) {
      lines.push(line && indent + line);
      continue;
    }
    const lead = " ".repeat(Math.min(line.length - line.trimStart().length, Math.floor(room / 2)));
    const space = room - lead.length;
    let current = "";
    for (const word of line.trim().split(/ +/).flatMap(w => breakWord(w, space))) {
      if (current && Bun.stringWidth(current) + 1 + Bun.stringWidth(word) > space) {
        lines.push(indent + lead + current);
        current = word;
      } else current = current ? `${current} ${word}` : word;
    }
    lines.push(indent + lead + current);
  }
  return lines;
}

const paragraph = (text: string, width: number, indent = "") => wrap(clean(text).trim(), width, indent);

// A suggested next command. The command is never split across lines, so it can be copied.
function hint(label: string, command: string, width: number) {
  const line = `${label} ${command}`;
  return Bun.stringWidth(line) <= width ? [line] : [label, `  ${command}`];
}

// Aligned "label  value" rows. Values are not wrapped: they are IDs, paths and dates.
function fields(rows: [string, string | null][], indent = "") {
  const present = rows.filter((row): row is [string, string] => row[1] !== null);
  const column = Math.max(...present.map(([label]) => label.length)) + 2;
  return present.map(([label, value]) => `${indent}${label.padEnd(column)}${value}`);
}

const pad = (n: number) => String(n).padStart(2, "0");
function date(ms: number) {
  const d = new Date(ms);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

const count = (n: number) => n.toLocaleString("en-US");
const plural = (n: number, one: string, many = `${one}s`) => `${count(n)} ${n === 1 ? one : many}`;
export function size(bytes: number) {
  if (bytes < 1024) return plural(bytes, "byte");
  const [value, unit] = bytes < 1024 ** 2 ? [bytes / 1024, "KiB"] : bytes < 1024 ** 3 ? [bytes / 1024 ** 2, "MiB"] : [bytes / 1024 ** 3, "GiB"];
  // A no-break space keeps the number and its unit on one line when wrapped.
  return `${Number(value.toFixed(1))}\u00a0${unit}`;
}

// config, stats, verify

function renderConfig({ settings, ...files }: ConfigView) {
  return [
    ...fields([["Config file", inline(files.config)], ["Archive", inline(files.database)], ["Maintenance log", inline(files.maintenance)]]),
    "",
    "Settings",
    ...fields(settingRows(settings), "  "),
  ];
}

function settingRows(group: object, prefix = ""): [string, string][] {
  return Object.entries(group).flatMap(([key, value]): [string, string][] => {
    const name = prefix + key;
    if (Array.isArray(value)) return [[name, value.length ? value.map(String).join(", ") : "none"]];
    if (value !== null && typeof value === "object") return settingRows(value, `${name}.`);
    if (typeof value === "number" && key.endsWith("Bytes") && value >= 1024) return [[name, `${value} (${size(value)})`]];
    return [[name, String(value)]];
  });
}

function renderStats(stats: Stats, width: number) {
  const sizeRow: [string, string] = ["Size", stats.freeBytes ? `${size(stats.bytes)} (${size(stats.freeBytes)} unused)` : size(stats.bytes)];
  if (!stats.sessions) {
    return ["The archive is empty.", ...wrap("Run ompa source scan to list eligible sessions, then ompa source import.", width), "", ...fields([sizeRow])];
  }
  return fields([
    ["Sessions", `${count(stats.sessions)} (${count(stats.extracted)} with extracted facts)`],
    ["Messages", count(stats.messages)],
    ["Facts", count(stats.facts)],
    ["Tags", count(stats.tags)],
    sizeRow,
  ]);
}

// session list, session search and message search

function renderListing(sessions: SessionListing[], width: number) {
  if (!sessions.length) return ["No archived sessions match.", ...wrap("Remove the --tag and --project filters.", width)];
  const lines = [sessions.length === 1 ? "1 recent session" : `${count(sessions.length)} recent sessions`];
  for (const s of sessions) {
    lines.push("", ...paragraph(s.title, width), `  ${inline(s.slug)}  ${inline(s.id)}`, `  ${date(s.modified)}  ${inline(s.project)}`);
    if (s.summary) {
      const summary = paragraph(s.summary, width, "  ");
      lines.push(...summary.slice(0, 3));
      if (summary.length > 3) lines[lines.length - 1] = truncate(`${lines.at(-1)} …`, width);
    }
  }
  lines.push("", ...hint("Read a session:", "ompa session show SESSION", width));
  return lines;
}

function renderHits(hits: SearchHit[], width: number) {
  if (!hits.length) return ["No matches found.", ...wrap("Try fewer or shorter words, or remove the --tag and --project filters.", width)];
  const sessions = Map.groupBy(hits, hit => hit.id);
  const lines = [`${plural(hits.length, "match", "matches")} in ${plural(sessions.size, "session")}`];
  for (const [id, group] of sessions) {
    lines.push("", ...paragraph(group[0].title, width), `  ${inline(group[0].slug)}  ${inline(id)}`, `  ${inline(group[0].project)}`);
    for (const hit of group) {
      lines.push(hit.entry === null ? "  Session details" : `  ${inline(hit.entry)}  ${hit.role}`);
      lines.push(...wrap(excerpt(hit.snippet), width, "    "));
    }
  }
  lines.push("", ...hint("Read a match in context:", "ompa session show SESSION --leaf ENTRY", width));
  return lines;
}

// facts

function renderFacts(facts: FactRecord[], width: number) {
  if (!facts.length) {
    return ["No matching facts found.", ...wrap(`Try fewer words or more alternatives, or remove filters. Sessions archived with --no-extract have no facts; ompa message search still finds their text. ompa db coverage shows which periods the archive holds.`, width)];
  }
  const lines = [plural(facts.length, "fact")];
  for (const f of facts) lines.push("", ...factBlock(f, width));
  lines.push("", ...hint("Read a fact with its evidence:", "ompa fact show FACT", width));
  return lines;
}

function factBlock(f: FactRecord, width: number) {
  const sources = f.sources.map(inline).join(", ");
  const lines = [`${f.id}  ${inline(f.session_slug)}/${inline(f.slug)}`, ...paragraph(f.subject, width, "  "),
    ...paragraph(f.content, width, "  ")];
  if (f.reason?.trim()) lines.push(...paragraph(`Reason: ${f.reason}`, width, "  "));
  lines.push(`  ${f.kind}, ${f.status}, ${date(f.timestamp)}`,
    ...wrap(`Session ${inline(f.session)}, ${f.sources.length === 1 ? "entry" : "entries"} ${sources}`, width, "  "));
  return lines;
}

function renderFact(f: FactDetail, width: number) {
  const lines = factBlock(f, width);
  if (f.retired !== null) {
    lines.unshift(...wrap(`This fact was retired on ${date(f.retired)} and is kept only for reference.`, width));
    lines.push(...wrap(f.replacements.length ? `Possible replacements: ${f.replacements.join(", ")}. Check them before relying on one.`
      : "No replacement was found.", width, "  "));
  }
  const first = f.sources[0];
  if (first) lines.push("", ...hint("Read the first source in context:", `ompa session show ${inline(f.session_slug)} --leaf ${inline(first)}`, width));
  return lines;
}

/** `4f4 accepts 4f1`, read in the direction of the stored relation. */
function relationLine(anchor: FactRecord, r: RelatedFacts["relations"][number]) {
  const verb = r.type.replace("_", " ");
  const [from, to] = r.direction === "outgoing" ? [anchor.id, r.fact.id] : [r.fact.id, anchor.id];
  return `${from} ${verb} ${to}${r.fact.retired === null ? "" : " (retired)"}`;
}

function renderRelated({ fact, relations }: RelatedFacts, width: number) {
  const lines = factBlock(fact, width);
  if (!relations.length) return [...lines, "", ...wrap(`No explicit relations. Try ompa context fact:${fact.id} for nearby evidence.`, width)];
  lines.push("", plural(relations.length, "relation"));
  for (const r of relations) lines.push("", relationLine(fact, r), ...factBlock(r.fact, width).slice(1).map(line => `  ${line}`));
  return lines;
}

// ask

function renderAsk(r: QueryResults["ask"], width: number) {
  const evaluated = r.engine === "direct" ? "ranked locally, not classified"
    : `${count(r.evaluated)} of ${plural(r.candidates, "candidate")} classified${r.complete ? "" : " (incomplete)"}`;
  const lines = r.explain?.dryRun ? ["Evaluation plan · no model evaluations sent"] :
    [...wrap(`${r.results.length ? plural(r.results.length, "result") : "No results"} for: ${excerpt(r.question)}`, width),
      ...wrap(`Engine ${r.engine}${r.deep ? ", whole scope" : ""}: ${evaluated}. Scope: ${plural(r.scope, "fact")}.`, width, "  ")];
  const c = r.counts;
  if (r.engine !== "direct" && !r.explain?.dryRun) {
    lines.push(...wrap(`Direct ${c.direct}, supporting ${c.supporting}, alternative ${c.alternative}, contradictory ${c.contradictory}, irrelevant ${c.irrelevant}, not classified ${c.unclassified}.`, width, "  "));
  }
  for (const row of r.results) {
    const block = factBlock(row.fact, width);
    block[0] = `${row.class ?? "unclassified"}  ${block[0]}${row.confidence === null ? "" : `  (${Math.round(row.confidence * 100)}%)`}`;
    lines.push("", ...block);
  }
  if (r.relations.length) lines.push("", "Relations", ...r.relations.map(e => `  ${e.from} ${e.type.replace("_", " ")} ${e.to}`));
  if (r.notes.length) lines.push("", ...r.notes.flatMap(note => wrap(note, width)));
  if (r.explain) {
    const e = r.explain;
    const p = e.plan;
    lines.push("");
    if (!e.dryRun) lines.push("Explain");
    lines.push(...fields([
      ["Engine", e.requestedEngine === e.engine ? e.engine : `${e.engine} (chosen by ${e.requestedEngine})`],
      ["Whole scope", e.deep === false ? "no" : e.deep],
      ["Search words", e.terms.length ? e.terms.map(inline).join(", ") : "none"],
      ["Facts in scope", count(e.scopeFacts)],
      ...retrievalRows(e.retrieval, "facts"),
      ["Candidates", count(e.candidates)],
      ["Semantic held back", e.semanticExcluded ? count(e.semanticExcluded) : null],
      ["Primary model", p.primary],
      ["Eligible fallbacks", p.fallbacks.length ? p.fallbacks.join(", ") : null],
      ["Fallback policy", p.policy],
      ["Planned work", p.primary ? `${plural(p.requests, "request")} for ${plural(p.candidates, "uncached candidate")}` : null],
      ["Spending limit", p.primary ? `$${p.maxCostUsd.toFixed(4)}; ${count(p.maxUnpricedCandidates)} unpriced candidates` : null],
      ["Approval needed", p.primary ? p.requiresApproval ? "yes" : "no" : null],
      ["Evaluated", count(e.evaluated)],
      ["Skipped by rank", count(e.skipped)],
      ["Failed or stopped", count(e.failed)],
      ["Cache hits", count(e.cacheHits)],
      ["Model requests", count(e.requests)],
      ["Models", e.models.length ? e.models.map(inline).join(", ") : "none"],
      ["Tokens", `${count(e.tokens.input)} in, ${count(e.tokens.output)} out`],
      ["Reported cost", e.costUsd.reported === null ? null : `$${e.costUsd.reported.toFixed(4)}`],
      [p.policy === "conservative" ? "Conservative cost" : "Primary estimate",
        e.costUsd.estimated === null ? p.primary ? "unknown" : null : `$${e.costUsd.estimated.toFixed(6)}`],
      ["Cost unknown", e.costUsd.unreportedRequests ? plural(e.costUsd.unreportedRequests, "request") : null],
      ["Time", `${(e.elapsedMs / 1000).toFixed(2)} s`],
    ], "  "));
  }
  for (const view of r.context ?? []) lines.push("", ...renderContext(view, width));
  if (r.results.length) lines.push("", ...hint("Read a result in context:", "ompa context fact:ID", width));
  return lines;
}

function retrievalRows(r: RetrievalExplain, noun: "facts" | "sessions"): [string, string | null][] {
  return [
    ["Retrieval", r.requested === r.used ? r.used : `${r.used} (asked for ${r.requested})`],
    ["Why", r.reason ? inline(r.reason) : null],
    ["Keyword matches", r.keywordMatches === null ? null : count(r.keywordMatches)],
    ["Semantic matches", r.semanticCandidates === null ? null
      : `${count(r.semanticCandidates)}, ${count(r.semanticWeak ?? 0)} below similarity ${r.similarityFloor}`
        + (r.semanticStale ? `, ${count(r.semanticStale)} changed since the last sync` : "")],
    ["Semantic index", r.coverage === null ? null
      : `${count(r.coverage.indexed)} of ${count(r.coverage.inScope)} ${noun} in scope, generation ${r.generation}, ${r.precision}`],
    ["Fusion", r.fusion ? `reciprocal rank, k ${r.fusion.k}, weights ${r.fusion.keywordWeight} keyword, ${r.fusion.semanticWeight} semantic` : null],
    ["Query vector", r.queryCache === null ? null : r.queryCache === "hit" ? "cached"
      : `model load ${r.modelLoadMs ?? 0} ms, embedding ${r.queryEmbedMs ?? 0} ms${r.queryCache === "off" ? ", cache off" : ""}`],
    ["Scoring", r.scoreMs === null ? null : `${r.scoreMs} ms`],
  ];
}

// embedding

function renderEmbeddingStatus(s: EmbeddingStatusView, width: number) {
  const i = s.index;
  const g = i.generation;
  const pct = (a: number, b: number) => b ? ` (${(100 * a / b).toFixed(1)}%)` : "";
  const lines = [
    "Semantic retrieval",
    ...fields([
      ["Enabled", s.enabled ? "yes" : "no"],
      ["Model", `${s.model.model}, ${s.model.weights} weights, ${s.model.installed ? `installed (${size(s.model.bytes)})` : "not installed"}`],
      ["Problem", s.model.problem ? inline(s.model.problem) : null],
      ["Profile", s.profile],
    ], "  "),
    "", "Index",
    ...fields([
      ["Location", inline(i.directory)],
      ["Index problem", i.problem ? inline(i.problem) : null],
      ["Generation", g ? `${g.id}, ${g.precision} vectors, ${count(g.rows)} rows, built ${date(g.created)}` : "none"],
      ["Matches", i.matches ? (i.matches.profile && i.matches.archive ? "this archive and model"
        : !i.matches.archive ? "another archive: rebuild it" : "another model or setting: rebuild it") : null],
      ["Configured precision", g && g.precision !== i.configuredPrecision ? `${i.configuredPrecision}; run ompa embedding rebuild to switch` : null],
      ["Facts", i.coverage ? `${count(i.coverage.facts.indexed)} of ${count(i.coverage.facts.total)}${pct(i.coverage.facts.indexed, i.coverage.facts.total)}` : null],
      ["Sessions", i.coverage ? `${count(i.coverage.sessions.indexed)} of ${count(i.coverage.sessions.total)}${pct(i.coverage.sessions.indexed, i.coverage.sessions.total)}` : null],
      ["Pending", i.coverage ? count(i.pending) : null],
      ["Failed", count(i.failures.count)],
      ["Resumable", i.interrupted ? `${plural(i.interrupted, "vector")} from an interrupted sync` : null],
      ["Last sync", i.lastSync ? date(i.lastSync) : null],
      ["Disk", `${size(i.bytes.active)} active, ${size(i.bytes.other)} other files, ${size(i.bytes.catalog)} catalog`],
    ], "  "),
  ];
  for (const f of i.failures.examples) lines.push(...wrap(`${f.kind} ${inline(f.entity)}: ${inline(f.error)}`, width, "  "));
  if (s.next.length) lines.push("", ...s.next.flatMap(n => wrap(n, width)));
  return lines;
}

// benchmark

export function renderBenchmark(report: BenchmarkReport) {
  const pct = (value: number | null) => value === null ? "n/a" : `${Math.round(value * 100)}%`;
  const lines = [`Benchmark ${inline(report.name)} · requested ${report.engine} engine / ${report.retrieval} retrieval${report.complete ? "" : " (partial)"}`];
  if (report.retrievalNote) lines.push(`Keyword retrieval only: ${inline(report.retrievalNote)}`);
  if (report.semantic) {
    const s = report.semantic;
    lines.push(`Semantic index: ${s.model} (${s.weights} weights, ${s.precision} vectors), loaded in ${s.modelLoadMs} ms`,
      `Profile: ${s.profile}`,
      `Candidates: ${report.search.semantic.candidateLimit} retrieved, ${report.search.semantic.evaluationLimit} extra for auto evaluation`,
      `Fusion: k=${report.search.hybrid.rrfConstant}, keyword=${report.search.hybrid.keywordWeight}, semantic=${report.search.hybrid.semanticWeight}`);
    for (const i of s.indexes) {
      lines.push(`  ${inline(i.scale ?? "Base")}: ${plural(i.documents, "document")}, ${count(i.rows)} rows, ${(i.bytes / 1024).toFixed(1)} KiB, `
        + `${count(i.embedded)} texts embedded in ${i.buildMs} ms`);
    }
  }
  for (const s of report.summary) {
    lines.push("", `${inline(s.scale ?? "Base")} · ${s.pass}`, ...fields([
      ["Cases", `${s.cases} total, ${s.errors} failed, ${s.truncated} truncated`],
      ["Retrieval used", `keyword ${s.modes.retrieval.keyword}, semantic ${s.modes.retrieval.semantic}, hybrid ${s.modes.retrieval.hybrid}`],
      ["Engine used", `direct ${s.modes.engines.direct}, smol ${s.modes.engines.smol}, judge ${s.modes.engines.judge}`],
      ["Deep cases", s.modes.deep ? count(s.modes.deep) : null],
      ["Semantic skipped", s.modes.semanticSkipped ? count(s.modes.semanticSkipped) : null],
      ["Mode unknown", s.modes.unknown ? count(s.modes.unknown) : null],
      ["Candidates", `${s.failedCandidates} failed, ${s.skippedCandidates} skipped`],
      [`Retrieval @${report.k}`, `recall ${pct(s.recallAtK)}, precision ${pct(s.precisionAtK)}, MRR ${s.mrr?.toFixed(3) ?? "n/a"}`],
      ["Recall @50", pct(s.recallAt50)],
      ["Semantic time", s.semanticMs === null ? null
        : `query embedding ${s.queryEmbedMs === null ? "cached" : `${s.queryEmbedMs.toFixed(1)} ms`}, scoring ${s.semanticMs.toFixed(2)} ms, ${count(s.queryCacheHits)} cached queries`],
      ["Sources covered", pct(s.evidence)],
      ["Direct answers", `recall ${pct(s.directRecall)}, precision ${pct(s.directPrecision)}`],
      ["Unanswerable", `${pct(s.unanswerableCorrect)} (${plural(s.unanswerableCases, "scored case")})`],
      ["No retrieval hits", s.unanswerableEmptyCases ? `${pct(s.unanswerableEmpty)} of ${plural(s.unanswerableEmptyCases, "unanswerable case")}` : null],
      ["False positives", s.errors === s.cases ? "n/a" : count(s.falsePositives)],
      ["Mean time", s.latencyMs === null ? "n/a" : `${Math.round(s.latencyMs)} ms`],
      ["Usage", `${plural(s.requests, "request")}, ${count(s.cacheHits)} cached, ${count(s.tokens.input)} tokens in, ${count(s.tokens.output)} out`],
      ["Reported cost", `$${s.cost.reportedUsd.toFixed(4)}`],
      ["Unreported", s.cost.unreportedRequests ? plural(s.cost.unreportedRequests, "request") : null],
      ["Estimated cost", s.cost.estimatedUsd ? `$${s.cost.estimatedUsd.toFixed(4)} for cases with missing charges` : null],
      ["No estimate", s.cost.unknownCases ? plural(s.cost.unknownCases, "case") : null],
    ], "  "));
  }
  const misses = report.cases.filter(c => !c.complete || c.error || (c.recallAtK ?? 1) < 1 ||
    (c.directRecall ?? 1) < 1 || (c.directPrecision ?? 1) < 1 || c.falsePositives || c.unanswerableCorrect === false);
  if (misses.length) {
    lines.push("", "Cases to inspect");
    for (const c of misses) {
      const notes = [c.error && `error: ${inline(c.error)}`, c.skipped && `${c.skipped} skipped`,
        (c.recallAtK ?? 1) < 1 && `recall ${pct(c.recallAtK)}`,
        (c.directRecall ?? 1) < 1 && `direct recall ${pct(c.directRecall)}`,
        (c.directPrecision ?? 1) < 1 && `direct precision ${pct(c.directPrecision)}`,
        c.falsePositives && plural(c.falsePositives, "false positive"),
        c.unanswerableCorrect === false && "answered an unanswerable case"].filter(Boolean).join(", ");
      lines.push(`  ${inline(c.id)}${c.scale ? ` [${inline(c.scale)}]` : ""} (${c.pass}): ${notes}`);
    }
  }
  return lines.join("\n");
}

// context and coverage

function renderContext(view: ContextView, width: number) {
  const s = view.session;
  const lines = [...wrap(`Context for ${inline(view.anchor)}`, width), ...paragraph(s.title, width, "  "),
    `  ${inline(s.slug)}  ${inline(s.id)}`];
  const messages = new Map(view.messages?.map(m => [m.entry, m]));
  const show = (entry: EntryId, previous: EntryId | null) => {
    const m = messages.get(entry);
    if (!m) return [`── ${inline(entry)}${view.anchors.includes(entry) ? "  (anchor)" : ""}`];
    const block = messageBlock(m, previous, width);
    if (m.anchor) block[0] = block[0].replace(/^── /, "▶▶ ");
    return block;
  };
  if (!view.threads.length) lines.push("", ...wrap("The anchor has no archived source messages left.", width));
  for (const thread of view.threads) {
    lines.push("", `Around ${inline(thread.anchor)}`);
    let previous: EntryId | null = null;
    for (const entry of [...thread.before, thread.anchor]) { lines.push("", ...show(entry, previous)); previous = entry; }
    thread.branches.forEach((branch, index) => {
      if (thread.branches.length > 1) lines.push("", `Continuation ${index + 1} of ${thread.branches.length + thread.omitted_branches}`);
      let parent: EntryId | null = thread.anchor;
      for (const entry of branch) { lines.push("", ...show(entry, parent)); parent = entry; }
    });
    if (thread.omitted_branches) lines.push("", `${plural(thread.omitted_branches, "more continuation")} not shown.`);
  }
  if (view.facts) {
    lines.push("", view.facts.length ? plural(view.facts.length, "fact") : "No facts cite these messages.");
    for (const f of view.facts) {
      const marks = [f.anchor && "anchor", f.cites_anchor && !f.anchor && "cites the anchor", !f.nearby && !f.anchor && "related",
        f.retired !== null && "retired"].filter(Boolean).join(", ");
      const block = factBlock(f, width);
      if (marks) block[0] += `  (${marks})`;
      lines.push("", ...block);
    }
    if (view.omitted.facts) lines.push("", `${plural(view.omitted.facts, "more fact")} not shown. Narrow the context with -b and -a.`);
  }
  if (view.relations?.length) {
    lines.push("", "Relations", ...view.relations.map(r => `  ${r.from} ${r.type.replace("_", " ")} ${r.to}`));
  }
  return lines;
}

function renderCoverage(c: QueryResults["coverage"], width: number) {
  if (!c.sessions) return ["The archive is empty.", ...wrap("Run ompa source scan to list eligible sessions, then ompa source import.", width)];
  const day = (ms: number | null) => ms === null ? "none" : date(ms).slice(0, 10);
  const e = c.extraction;
  const lines = fields([
    ["Earliest message", day(c.earliest)],
    ["Latest message", day(c.latest)],
    ["Sessions", count(c.sessions)],
    ["Messages", count(c.messages)],
    ["Facts", count(c.facts)],
    ["Current facts", `${count(e.complete)} of ${plural(c.sessions, "session")}`],
    ["Outdated facts", e.outdated ? plural(e.outdated, "session") : null],
    ["Failed extraction", e.failed ? plural(e.failed, "session") : null],
    ["No extraction", e.none ? plural(e.none, "session") : null],
    ["Archive threshold", `sessions idle for ${plural(c.archiveAfterDays, "day")}`],
  ]);
  if (c.groups) {
    const header = ["", "Sessions", "Messages", "Facts", "Extracted"];
    const rows = c.groups.map(g => [inline(g.key), count(g.sessions), count(g.messages), count(g.facts), count(g.extracted)]);
    const widths = header.map((h, i) => Math.max(Bun.stringWidth(h), ...rows.map(r => Bun.stringWidth(r[i]))));
    const line = (cells: string[]) => cells.map((cell, i) => i ? cell.padStart(widths[i]) : cell.padEnd(widths[0])).join("  ").trimEnd();
    lines.push("", line(header), ...rows.map(line));
  }
  lines.push("", ...wrap(`Sessions changed in the last ${plural(c.archiveAfterDays, "day")} and sessions never imported are not in the archive, even inside the dates above. Sessions without current facts can still be found with ompa message search.`, width));
  return lines;
}

// maintenance

const runStatus: Record<RunStatus, string> = { running: "running or interrupted", completed: "completed", failed: "failed" };

function duration(ms: number) {
  const seconds = Math.round(ms / 1000);
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  return minutes < 60 ? `${minutes}m ${pad(seconds % 60)}s` : `${Math.floor(minutes / 60)}h ${pad(minutes % 60)}m`;
}

const freed = ({ before, after }: { before: number; after: number }) => `${size(before)} → ${size(after)}, ${size(before - after)} freed`;

function renderRuns(runs: RunSummary[], width: number) {
  if (!runs.length) return ["No maintenance runs recorded.", ...wrap("Each ompa maintenance run is recorded here; dry runs are not.", width)];
  const lines = [plural(runs.length, "maintenance run")];
  for (const r of runs) {
    const outcome = r.finished === null ? runStatus[r.status] : `${r.status} in ${duration(r.finished - r.started)}`;
    const parts = [
      r.archived && `archived ${plural(r.archived, "session")} (${plural(r.messages, "message")})`,
      r.factsFailed && `${count(r.factsFailed)} without new facts`,
      r.archiveFailed && `${count(r.archiveFailed)} not archived`,
      r.compressed.sessions && `compressed ${plural(r.compressed.sessions, "session")}, ${size(r.compressed.before - r.compressed.after)} freed`,
      r.vacuum && `vacuum freed ${size(r.vacuum.before - r.vacuum.after)}`,
    ].filter(part => typeof part === "string");
    const done = parts.join("; ");
    lines.push("", `#${r.id}  ${date(r.started)}  ${outcome}`,
      ...wrap(done ? `${done[0].toUpperCase()}${done.slice(1)}.` : "Nothing changed.", width, "  "));
    if (r.error) lines.push(...paragraph(r.error, width, "  "));
  }
  lines.push("", ...hint("Show a run's sessions:", "ompa maintenance show RUN", width));
  return lines;
}

function renderRun(r: RunDetail, width: number) {
  const c = r.compressed;
  const lines = fields([
    ["Run", `#${r.id}`],
    ["Status", runStatus[r.status]],
    ["Started", date(r.started)],
    ["Finished", r.finished === null ? null : `${date(r.finished)}, after ${duration(r.finished - r.started)}`],
    ["Thresholds", `compress after ${plural(r.compressAfterDays, "day")}, archive after ${plural(r.archiveAfterDays, "day")}`],
    ["Facts", r.extract ? "extracted with the configured model" : "not extracted"],
    ["Compressed", r.compressionSkipped !== null ? `skipped: ${inline(r.compressionSkipped)}`
      : c.sessions ? `${plural(c.files, "file")} in ${plural(c.sessions, "session")}: ${freed(c)}` : "nothing"],
    ["Archived", r.archived ? `${plural(r.archived, "session")}, ${plural(r.messages, "message")}` : "nothing"],
    ["Not archived", r.archiveFailed ? plural(r.archiveFailed, "session") : null],
    ["Vacuum", r.vacuum && freed(r.vacuum)],
    ["Semantic index", r.embedded === null ? null : `${plural(r.embedded, "text")} embedded`],
  ]);
  if (r.error) lines.push("", "Error", ...paragraph(r.error, width, "  "));
  for (const s of r.sessions) {
    lines.push("", ...paragraph(s.title, width), `  ${inline(s.session)}  ${inline(s.project)}`);
    if (s.archive === "archived") lines.push(`  Archived ${plural(s.messages, "message")}`);
    else if (s.archive === "facts failed") {
      lines.push(...paragraph(`${s.messages ? `Archived ${plural(s.messages, "message")} without new facts` : "No new facts"}: ${s.error}`, width, "  "));
    } else if (s.archive === "failed") lines.push(...paragraph(`Not archived: ${s.error}`, width, "  "));
    if (s.compression) lines.push(`  Compressed ${plural(s.compression.files, "file")}: ${freed(s.compression)}`);
  }
  return lines;
}

function renderMaintenanceStats(s: MaintenanceStats, width: number) {
  const day = (ms: number | undefined) => ms === undefined ? null : date(ms).slice(0, 10);
  const period: [string, string | null] = ["Period", s.since === undefined && s.until === undefined ? null
    : `${day(s.since) ?? "the first run"} to ${day(s.until) ?? "today"}`];
  if (!s.runs.total) {
    return [...fields([period]), "No maintenance runs recorded.", ...wrap("Each ompa maintenance run is recorded here; dry runs are not.", width)];
  }
  const runs = [s.runs.completed && `${count(s.runs.completed)} completed`, s.runs.failed && `${count(s.runs.failed)} failed`,
    s.runs.running && `${count(s.runs.running)} running or interrupted`].filter(part => typeof part === "string");
  const c = s.compressed;
  return fields([
    period,
    ["Runs", `${count(s.runs.total)} (${runs.join(", ")})`],
    ["First run", date(s.first!)],
    ["Last run", date(s.last!)],
    ["Last completed", s.lastCompleted === null ? "never" : date(s.lastCompleted)],
    ["Average time", s.averageMs === null ? null : duration(s.averageMs)],
    ["Archived", `${plural(s.archived.sessions, "session")}, ${plural(s.archived.messages, "message")}`],
    ["Without new facts", s.archived.factsFailed ? plural(s.archived.factsFailed, "session") : null],
    ["Not archived", s.archived.failed ? plural(s.archived.failed, "session") : null],
    ["Compressed", c.sessions ? `${plural(c.files, "file")} in ${plural(c.sessions, "session")}: ${freed(c)}` : "nothing"],
    ["Vacuumed", s.vacuum.runs ? `${plural(s.vacuum.runs, "time")}, ${size(s.vacuum.freed)} freed` : "never"],
    ["Embedded", s.embedded ? plural(s.embedded, "text") : null],
    ["Total freed", size(c.before - c.after + s.vacuum.freed)],
  ]);
}

// tree and show

function header(view: SessionView, width: number) {
  const models = view.extraction_models.map(inline).join(", ") || "an unknown model";
  const extraction = { none: "not extracted", complete: `extracted by ${models}`, failed: "extraction failed",
    outdated: `extracted by ${models} before the session or extraction method changed` }[view.extraction_status];
  const lines = [...paragraph(view.title, width), ...fields([
    ["Session", `${inline(view.slug)}  ${inline(view.id)}`],
    ["Project", inline(view.project)],
    ["Created", date(view.created)],
    ["Modified", date(view.modified)],
    ["Archived", date(view.archived)],
    ["Lineage", view.lineage && inline(view.lineage)],
    ["Tags", view.tags.length ? view.tags.map(inline).join(", ") : null],
    ["Facts", extraction],
  ], "  ")];
  if (view.summary?.trim()) lines.push("", "Summary", ...paragraph(view.summary, width, "  "));
  return lines;
}

function author(m: ArchivedMessage) {
  return m.role === "advisor" && m.advisor ? `advisor ${inline(m.advisor)}` : m.role;
}

// Messages whose parent is missing from the view are drawn as roots.
function childrenOf(messages: ArchivedMessage[]) {
  const known = new Set(messages.map(m => m.entry));
  return Map.groupBy(messages, m => m.parent !== null && known.has(m.parent) ? m.parent : null);
}

// Draws branches only at forks. A chain of single replies stays in one column, so depth grows with the
// number of nested forks, not with conversation length.
function renderTree(view: SessionView, width: number) {
  const lines = header(view, width);
  const children = childrenOf(view.messages);
  const ends = view.messages.filter(m => !children.has(m.entry)).length;
  lines.push("", `${plural(view.messages.length, "message")}, ${plural(ends, "branch end")}`, "");
  // Each tree level is three columns wide. Cut whole levels so that connectors stay aligned.
  const maxIndent = Math.floor(width / 6) * 3;
  const row = (prefix: string, m: ArchivedMessage) => {
    const indent = prefix.length > maxIndent ? `…  ${prefix.slice(3 - maxIndent)}` : prefix;
    const marks = [m.label && `[${excerpt(m.label)}]`, m.entry === view.leaf && "(current)"].filter(Boolean).join(" ");
    // The tree query returns at most 96 characters of each message.
    const text = excerpt(m.text) + (Array.from(m.text).length >= 96 ? "…" : "");
    // Never shorten the entry ID: show --leaf needs all of it.
    const head = indent + inline(m.entry);
    const room = width - Bun.stringWidth(head);
    lines.push(room < 8 ? head : head + truncate(`  ${author(m)}${marks && ` ${marks}`}  ${text}`, room));
  };
  type Branch = { first: ArchivedMessage; prefix: string; connector: string };
  const branches = (kids: ArchivedMessage[], prefix: string): Branch[] => kids.map((first, i) =>
    ({ first, prefix, connector: i === kids.length - 1 ? "└─ " : "├─ " })).reverse();
  const roots = children.get(null) ?? [];
  const stack: Branch[] = roots.length === 1 ? [{ first: roots[0], prefix: "", connector: "" }] : branches(roots, "");
  while (stack.length) {
    const { first, prefix, connector } = stack.pop()!;
    const inner = prefix + (connector === "├─ " ? "│  " : connector && "   ");
    row(prefix + connector, first);
    let kids = children.get(first.entry) ?? [];
    for (; kids.length === 1; kids = children.get(kids[0].entry) ?? []) row(inner, kids[0]);
    stack.push(...branches(kids, inner));
  }
  if (view.messages.length) lines.push("", ...hint("Read one branch:", `ompa session show ${inline(view.id)} --leaf ENTRY`, width));
  return lines;
}

// previous is the entry shown just before m, or null for the first message.
function details(m: ArchivedMessage, previous: EntryId | null) {
  const notes: string[] = [];
  if (m.parent !== previous) notes.push(m.parent === null ? "starts a new thread" : `reply to ${inline(m.parent)}`);
  if (m.severity) notes.push(m.severity);
  if (m.label) notes.push(`label ${excerpt(m.label)}`);
  if (m.model) notes.push(`model ${inline(m.model)}${m.effort ? `, ${m.effort} effort` : ""}`);
  if (m.preservation === "cleaned") notes.push(`inline data removed, ${size(m.original_bytes)} originally`);
  if (m.preservation === "summarized") {
    notes.push(`shortened by ${m.shortened_by ? inline(m.shortened_by) : "a model"}, ${size(m.original_bytes)} originally`);
  }
  return notes;
}

function renderShow(view: SessionView, width: number) {
  const lines = header(view, width);
  if (!view.messages.length) return [...lines, "", "This session has no archived messages."];
  if ([...childrenOf(view.messages).values()].some(kids => kids.length > 1)) {
    lines.push("", ...wrap("This session has several branches, listed in archive order. To read one branch, pass its last entry to --leaf.", width),
      ...hint("List the branches:", `ompa session tree ${inline(view.id)}`, width));
  }
  let previous: EntryId | null = null;
  for (const m of view.messages) {
    lines.push("", ...messageBlock(m, previous, width));
    previous = m.entry;
  }
  return lines;
}

function messageBlock(m: ArchivedMessage, previous: EntryId | null, width: number) {
  const lines = [`── ${author(m)}  ${inline(m.entry)}  ${date(m.timestamp)}`];
  const notes = details(m, previous);
  if (notes.length) lines.push(...wrap(notes.join(", "), width, "   "));
  lines.push(...wrap(clean(m.text, true).replace(/^\n+|\n+$/g, ""), width));
  return lines;
}

function renderMessage(m: QueryResults["message"], width: number) {
  return [...messageBlock(m, m.parent, width), "",
    ...hint("Read the conversation up to here:", `ompa session show ${inline(m.session)} --leaf ${inline(m.entry)}`, width)];
}
