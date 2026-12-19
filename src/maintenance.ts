import { statSync, existsSync } from "node:fs";
import { z } from "zod";
import { compress, compressedSince, compressionSkipped, describeCompression, measureSessions } from "./compress";
import { loadSettings, paths, type Settings } from "./config";
import { SessionId, type Complete, type SessionInfo } from "./domain";
import { errorMessage } from "./errors";
import { alternativeSlugs, extract, type Knowledge } from "./extract";
import type { SessionSlug } from "./ids";
import { ModelCompletionError, openModel, type ModelClient } from "./models";
import { preserve, type SavedMessage } from "./preserve";
import { rebuildFacts } from "./rebuild";
import { openEmbedder, unavailableReason } from "./embed-client";
import { planSync, syncIndex } from "./semantic-index";
import { MaintenanceLog, type RunLog } from "./maintenance-log";
import { listSessions, readSession } from "./source";
import { Store, vacuumDue } from "./store";
import { size } from "./display";

/** The CLI validates user input and passes one JSON request as `argv[2]`. */
const Request = z.strictObject({
  command: z.enum(["list", "scan", "import", "compress", "maintain", "rebuild"]),
  /** For rebuild: exactly one selector. The session may be a slug or prefix. */
  rebuild: z.strictObject({ session: z.string().min(1).optional(), outdated: z.boolean().optional(), failed: z.boolean().optional(),
    all: z.boolean().optional() }).refine(s => [s.session !== undefined, s.outdated, s.failed, s.all].filter(Boolean).length === 1, {
    error: "Choose one of --session, --outdated, --failed or --all.",
  }).optional(),
  olderThan: z.int().min(0).max(36500).optional(),
  project: z.string().min(1).optional(),
  session: SessionId.optional(),
  dryRun: z.boolean(),
  extract: z.boolean(),
  text: z.boolean(),
  verbose: z.boolean().default(false),
  quiet: z.boolean().default(false),
}).refine(r => r.command !== "maintain" || (r.project === undefined && r.session === undefined), {
  error: "Maintenance covers every project. Use 'ompa source import' to select a project or session.",
});
type Request = z.infer<typeof Request>;

const DAY_MS = 86_400_000;
const TITLE_WIDTH = 72;

async function main() {
  const request = Request.parse(JSON.parse(process.argv[2] ?? ""));
  const settings = await loadSettings();
  if (request.command !== "maintain" || request.dryRun) return run(request, settings);
  // Opened first, so no maintenance changes anything without a record.
  const log = new MaintenanceLog(paths().maintenance);
  try {
    const record = log.start({ archiveAfterDays: request.olderThan ?? settings.archiveAfterDays,
      compressAfterDays: settings.compressAfterDays, extract: settings.extraction.enabled && request.extract });
    try {
      await run(request, settings, record);
      record.finish();
    } catch (error) {
      record.finish(errorMessage(error));
      throw error;
    }
  } finally {
    log.close();
  }
}

/** `record` is set only for maintenance that changes things; it logs what the run does as it happens. */
async function run(request: Request, settings: Settings, record?: RunLog) {
  const { command, text, quiet } = request;
  const dryRun = command === "scan" || command === "list" || request.dryRun;
  const infer = settings.extraction.enabled && request.extract;
  if (command === "rebuild") {
    if (!request.rebuild) throw new Error("Choose one of --session, --outdated, --failed or --all.");
    if (!settings.extraction.enabled && !dryRun) {
      throw new Error("extraction.enabled is false in the configuration, so no text is sent to a model. Enable it to rebuild facts.");
    }
    const { database } = paths();
    if (!existsSync(database)) throw new Error(`No archive found at ${database}.`);
    const store = new Store(database, false);
    try {
      const { session, ...flags } = request.rebuild;
      await rebuildFacts(store, session === undefined ? flags : { session: store.resolve(session) }, settings,
        { dryRun, text, quiet }, () => openModel(settings.extraction));
    } finally {
      store.close();
    }
    return;
  }
  if (command === "compress") {
    const result = await compress(request.olderThan ?? settings.compressAfterDays, dryRun, text && !quiet);
    if (text) { if (!quiet) console.log(describeCompression(result).join("\n")); }
    else console.log(JSON.stringify(result));
    return;
  }
  const days = request.olderThan ?? (command === "list" ? 0 : settings.archiveAfterDays);
  const all = await listSessions();
  if (command === "maintain") {
    // Compression keeps each session's path, so one listing serves both steps.
    const idle = Date.now() - settings.compressAfterDays * DAY_MS;
    const measured = record ? await measureSessions(all.filter(s => s.modified <= idle)) : [];
    let compression;
    try {
      compression = await compress(settings.compressAfterDays, dryRun, text && !quiet);
    } finally {
      // OMP may have compressed files before it reported an error.
      for (const change of await compressedSince(measured)) record?.compressed(change.info, change.compression);
    }
    const skipped = compressionSkipped(compression);
    if (skipped !== undefined) record?.compressionSkipped(skipped);
    const lines = describeCompression(compression);
    // Machine stdout carries only archive results, so the compression summary goes to stderr.
    if (text) { if (!quiet) console.log(`${lines.join("\n")}\n`); }
    else if (!quiet) console.error(lines.join("\n"));
  }
  const before = Date.now() - days * DAY_MS;
  const sessions = all.filter(s => (!request.project || s.project === request.project) &&
    (request.session === undefined || request.session === s.id));
  if (request.session !== undefined && !sessions.length) {
    const scope = request.project ? ` in ${oneLine(request.project)}` : "";
    throw new Error(`No OMP session${scope} has the ID ${oneLine(request.session)}.`);
  }
  const { database } = paths();
  const store = dryRun && !existsSync(database) ? undefined : new Store(database, dryRun);
  if (command === "list") {
    try { listSources(sessions.filter(s => s.modified <= before), store, text); } finally { store?.close(); }
    return;
  }
  let client: ModelClient | undefined;
  const complete: Complete | undefined = infer ? async (system, input, decode) => {
    client ??= await openModel(settings.extraction);
    return client.complete(system, input, decode);
  } : undefined;
  const tally: Tally = { total: sessions.length, recent: 0, current: 0, listed: 0, archived: 0, messages: 0, changed: 0, empty: 0,
    failed: 0, factsFailed: 0 };
  const listing: string[] = [];
  const skip = (info: SessionInfo, reason: string) => {
    if (request.verbose && text) console.error(`Skipped ${info.id}: ${reason}`);
  };
  try {
    for (const info of sessions) {
      if (info.modified > before) { tally.recent++; skip(info, `changed in the last ${count(days, "day")}`); continue; }
      if (store?.current(info, infer)) { tally.current++; skip(info, "already archived and unchanged"); continue; }
      if (dryRun) {
        tally.listed++;
        if (!text) {
          console.log(JSON.stringify({ session: info.id, project: info.project, title: info.title, modified: info.modified }));
          continue;
        }
        const note = infer && store?.current(info, false) ? ", archived without facts" : "";
        listing.push(`${info.id}\n  ${title(info)}\n  ${oneLine(info.project)}, last changed ${day(info.modified)}${note}\n`);
        continue;
      }
      try {
        const snapshot = statSync(info.file);
        if (snapshot.mtimeMs > before) { tally.changed++; skip(info, "changed during this run"); continue; }
        const conversation = await readSession(info);
        if (!conversation.messages.length) { tally.empty++; skip(info, "no messages"); continue; }
        const saved: SavedMessage[] = [];
        for (const message of conversation.messages) saved.push(await preserve(message, settings, complete));
        const save = (knowledge?: Knowledge, alternatives?: SessionSlug[]) => {
          const now = statSync(info.file);
          if (snapshot.size !== now.size || snapshot.mtimeMs !== now.mtimeMs || snapshot.ino !== now.ino) {
            throw new Error("the session file changed while it was being archived");
          }
          store!.save(conversation, saved, knowledge, alternatives);
        };
        let knowledge: Knowledge | undefined;
        if (complete) {
          try {
            knowledge = await extract(saved, settings.extraction.chunkBytes, complete, info.title, store!.previousFacts(info.id));
          } catch (error) {
            // The messages are saved and earlier facts stay. Only 'ompa fact rebuild --failed' retries the extraction.
            const unsaved = !store!.current(info, false);
            if (unsaved) save();
            const reason = `fact extraction failed: ${errorMessage(error)}`;
            store!.markFailed(info.id, reason);
            record?.archived(info, "facts failed", unsaved ? saved.length : 0, reason);
            tally.factsFailed++;
            console.error(`${text ? "Could not extract facts for " : ""}${info.id}: ${clean(reason)}`);
            continue;
          }
        }
        save(knowledge, knowledge && complete && !store!.has(info.id) ? await slugAlternatives(store!, knowledge, complete) : undefined);
        record?.archived(info, "archived", saved.length);
        tally.archived++;
        tally.messages += saved.length;
        if (text) {
          if (!quiet) console.log(`Archived ${info.id} (${count(saved.length, "message")}${infer ? ", with facts" : ""})\n  ${title(info)}`);
        } else {
          console.log(JSON.stringify({ session: info.id, messages: saved.length, extracted: infer }));
        }
      } catch (error) {
        tally.failed++;
        record?.archived(info, "failed", 0, errorMessage(error));
        console.error(`${text ? "Could not archive " : ""}${info.id}: ${clean(errorMessage(error))}`);
      }
    }
  } finally {
    store?.close();
    await client?.close();
  }
  if (listing.length) console.log(`${count(listing.length, "session")} to archive:\n\n${listing.join("\n")}`);
  const lines = text && !quiet ? summary(request, tally, { days, dryRun, infer }) : [];
  if (lines.length) console.log(lines.join("\n"));
  const problems: string[] = [];
  if (tally.failed) {
    problems.push(`${count(tally.failed, "session")} could not be fully archived. `
      + "Their OMP session files are unchanged. Run the same command again to retry.");
  }
  if (tally.factsFailed) {
    problems.push(`${count(tally.factsFailed, "session")} ${tally.factsFailed === 1 ? "was" : "were"} archived without new facts `
      + "because extraction failed. Run 'ompa fact rebuild --failed' to retry only those.");
  }
  if (command === "maintain") {
    for (const step of [vacuumArchive, syncEmbeddings]) {
      const problem = await step(settings, dryRun, text, quiet, record);
      if (problem) problems.push(problem);
    }
  }
  if (problems.length) throw new Error(problems.join(" "));
}

/**
 * Gives unused archive space back to the disk once it passes the [vacuum] limits. Runs after the
 * archive writes, so a busy archive only postpones it to the next run.
 */
function vacuumArchive(settings: Settings, dryRun: boolean, text: boolean, quiet: boolean, record?: RunLog) {
  const { database } = paths();
  if (!settings.vacuum.auto || !existsSync(database)) return;
  let store: Store | undefined;
  try {
    store = new Store(database, dryRun);
    const space = store.space();
    if (!vacuumDue(space, settings.vacuum)) return;
    if (dryRun) {
      if (text && !quiet) console.log(`Would vacuum the archive to give back ${size(space.freeBytes)}.`);
      else if (!text) console.log(JSON.stringify({ vacuum: space }));
      return;
    }
    const result = store.vacuum();
    record?.vacuumed(result.before, result.after);
    if (text && !quiet) console.log(`Vacuumed the archive: gave back ${size(result.before - result.after)}, now ${size(result.after)}.`);
    else if (!text) console.log(JSON.stringify({ vacuum: result }));
  } catch (error) {
    return `The archive was not vacuumed: ${clean(errorMessage(error))} The archive changes are saved; run 'ompa db vacuum' to retry.`;
  } finally {
    store?.close();
  }
}

/**
 * Updates the semantic index after archiving, when enabled. Runs after every archive write has been
 * committed, so a failure here never undoes an import; it is reported and the next run retries.
 * A dry run reports the plan without inference or writes.
 */
async function syncEmbeddings(settings: Settings, dryRun: boolean, text: boolean, quiet: boolean, record?: RunLog) {
  if (!settings.embedding.enabled || !settings.embedding.index.syncOnMaintenance) return;
  const { database } = paths();
  if (!existsSync(database)) return;
  let store: Store | undefined;
  try {
    const reason = unavailableReason(settings);
    if (reason) return `The semantic index was not updated: ${reason}`;
    store = new Store(database, true);
    if (dryRun) {
      const plan = planSync(store, settings);
      if (text && !quiet) console.log(plan.upToDate ? "The semantic index is up to date." : `The semantic index would embed ${count(plan.embed, "text")} locally and reuse ${plan.reused}.`);
      else if (!text) console.log(JSON.stringify({ embedding: plan }));
      return;
    }
    const result = await syncIndex(store, settings, { open: () => openEmbedder(settings) });
    record?.embedded(result.embedded);
    if (text && !quiet) {
      console.log(result.upToDate ? "The semantic index is up to date."
        : `Updated the semantic index: ${count(result.embedded, "text")} embedded locally, ${result.reused} reused.`);
    } else if (!text) console.log(JSON.stringify({ embedding: result }));
    if (result.failed) return `${count(result.failed, "text")} could not be embedded; keyword search still finds them. Run 'ompa embedding status' for details.`;
  } catch (error) {
    return `The semantic index was not updated: ${clean(errorMessage(error))} The archive changes are saved; run 'ompa embedding sync' to retry.`;
  } finally {
    store?.close();
  }
}

const SLUG_ATTEMPTS = 2;

/**
 * For a new session whose suggested slugs are all taken, asks the model for alternatives a bounded
 * number of times. The store falls back to title words and a short suffix when none is free.
 */
async function slugAlternatives(store: Store, knowledge: Knowledge, complete: Complete): Promise<SessionSlug[]> {
  const taken = [...knowledge.slugs ?? []];
  if (!taken.length || store.freeSlug(taken)) return [];
  for (let attempt = 0; attempt < SLUG_ATTEMPTS; attempt++) {
    let suggestions: SessionSlug[];
    try {
      suggestions = await alternativeSlugs(knowledge.summary, taken, complete);
    } catch (error) {
      if (error instanceof ModelCompletionError) return [];
      throw error;
    }
    const free = store.freeSlug(suggestions);
    if (free) return [free];
    taken.push(...suggestions);
  }
  return [];
}

/** Original OMP sessions and what the archive holds for each of them. */
function listSources(sessions: SessionInfo[], store: Store | undefined, text: boolean) {
  const rows = sessions.map(info => ({
    session: info.id, project: info.project, title: info.title, created: info.created, modified: info.modified,
    archive: store?.sourceStatus(info) ?? "missing",
  }));
  if (!text) { console.log(JSON.stringify(rows, null, 2)); return; }
  if (!rows.length) { console.log("No OMP sessions found."); return; }
  for (const row of rows) {
    console.log(`${row.session}\n  ${title(row)}\n  ${oneLine(row.project)}, last changed ${day(row.modified)}, archive: ${row.archive}\n`);
  }
  const has = (...statuses: string[]) => rows.some(row => statuses.includes(row.archive));
  console.log([
    `${count(rows.length, "session")}.`,
    ...has("missing", "outdated") ? ["Archive the missing or outdated ones with 'ompa source import'."] : [],
    ...has("messages only", "older extraction") ? ["Extract facts for the ones with no or older facts with 'ompa fact rebuild --outdated'."] : [],
    ...has("failed") ? ["Retry the failed ones with 'ompa fact rebuild --failed'."] : [],
  ].join(" "));
}

/** Session counts for one run. Each session is counted once, by the first reason that applies. */
type Tally = { total: number; recent: number; current: number; listed: number; archived: number; messages: number;
  changed: number; empty: number; failed: number; factsFailed: number };

function summary(request: Request, t: Tally, run: { days: number; dryRun: boolean; infer: boolean }): string[] {
  const scope = request.session !== undefined ? "" : request.project ? ` in ${oneLine(request.project)}` : "";
  if (!t.total) return [`No OMP sessions found${scope}.`];
  const lines: string[] = [];
  if (t.listed) {
    const next = request.command === "scan" ? "run 'ompa source import' with the same options" : "run the same command without --dry-run";
    lines.push(`Nothing was written. To archive ${t.listed === 1 ? "this session" : "these sessions"}, ${next}.`);
  }
  if (t.archived) lines.push("", `Archived ${count(t.archived, "session")} with ${count(t.messages, "message")}.`);
  if (!run.infer && (t.listed || t.archived)) {
    const verb = run.dryRun ? "will not be" : "were not";
    lines.push(request.extract
      ? `Facts ${verb} extracted because extraction.enabled is false in the config.`
      : `Facts ${verb} extracted because of --no-extract.`);
  }
  if (t.changed) lines.push(`Skipped ${count(t.changed, "session")} that changed during this run.`);
  if (t.empty) lines.push(`Skipped ${count(t.empty, "session")} with no messages.`);
  if (!t.listed && !t.archived && !t.failed && !t.factsFailed) {
    if (!t.changed && !t.empty) lines.push(`No sessions${scope} need archiving.`);
    if (t.recent) lines.push(`${count(t.recent, "session")} changed in the last ${count(run.days, "day")}.`);
    if (t.current) lines.push(`${count(t.current, "session")} ${t.current === 1 ? "is" : "are"} already archived and unchanged.`);
  }
  return lines;
}

function count(n: number, one: string, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}

function day(ms: number) {
  const d = new Date(ms);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function title(info: Pick<SessionInfo, "title">) {
  const value = oneLine(info.title) || "(untitled)";
  return value.length > TITLE_WIDTH ? `${value.slice(0, TITLE_WIDTH - 1)}…` : value;
}

function oneLine(value: string) {
  return clean(value.replace(/\s+/g, " ")).trim();
}

/** Makes untrusted text safe for a terminal: no control or bidirectional characters, no credentials. */
function clean(value: string) {
  return value
    .replace(/[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]/g, "?")
    .replace(/\b(authorization["']?\s*[:=]\s*["']?)(?:(?:Bearer|Basic)\s+)?[^\s"',;&]+/gi, "$1[redacted]")
    .replace(/\b(Bearer\s+)[\w.~+/=-]{8,}/gi, "$1[redacted]")
    .replace(/\b(api[_-]?key|access[_-]?token|token|secret|password)(["']?\s*[:=]\s*["']?)[^\s"',;&]+/gi, "$1$2[redacted]")
    .replace(/([?&]key=)[^\s&#]+/gi, "$1[redacted]")
    .replace(/\b(sk|pk|rk)-[\w-]{12,}/g, "[redacted]");
}

process.umask(0o077);
try { await main(); } catch (error) {
  console.error(clean(errorMessage(error)));
  process.exitCode = 1;
}
