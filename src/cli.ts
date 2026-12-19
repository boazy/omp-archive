import { existsSync } from "node:fs";
import { join } from "node:path";
import { type Command, InvalidArgumentError, Option, type OptionValues } from "@commander-js/extra-typings";
import { ask } from "./ask";
import { createInterface } from "node:readline/promises";
import { type CacheStats, clearCache, SearchCache } from "./cache";
import { contextIncludes, editSettings, engines, loadSettings, paths, precisions, retrievals, type Settings, weightVariants } from "./config";
import { configuredProfile, modelReady, openEmbedder, unavailableReason } from "./embed-client";
import { installModel, installState, ModelName, models, profileHash, removeModel, verifyModel } from "./embed-model";
import { searchFacts, searchSessions } from "./semantic";
import { clearIndex, IndexIncomplete, indexStatus, pruneIndex, syncIndex, verifyIndex } from "./semantic-index";
import { BenchmarkArchive, checkReferences, loadBenchmark, runBenchmark } from "./benchmark";
import { dateRange, parseDay } from "./dates";
import { type EmbeddingStatusView, renderBenchmark, renderQuery, type QueryCommand, type QueryResults } from "./display";
import { factKinds, factStatuses } from "./extract";
import { concepts } from "./query";
import { EntryId, type Message, SessionId } from "./domain";
import { errorMessage } from "./errors";
import { examples, group, NAME, program, runCli } from "./help";
import { DailyTime, runJob } from "./job";
import { MaintenanceLog, RunId } from "./maintenance-log";
import { installSkill, skillStatus, uninstallSkill } from "./skill";
import { Store } from "./store";

type Output = { json?: boolean; text?: boolean };

function outputOptions<A extends unknown[], O extends OptionValues>(cmd: Command<A, O>, stream = false) {
  return cmd
    .addOption(new Option("-j, --json", stream ? "Write one JSON record per session" : "Print JSON for scripts").conflicts("text"))
    .option("--text", "Keep the terminal layout when piping output");
}

const isText = (options: Output) => !!options.text || (!options.json && !!process.stdout.isTTY);

function print<C extends QueryCommand>(view: C, result: QueryResults[C], options: Output) {
  console.log(isText(options) ? renderQuery(view, result, process.stdout.columns || 80) : JSON.stringify(result, null, 2));
}

function query<C extends QueryCommand>(view: C, options: Output, read: (store: Store) => QueryResults[C], writable = false) {
  const { database } = paths();
  if (!existsSync(database)) {
    throw new Error(`No archive found at ${database}.\nRun '${NAME} source scan' to preview sessions, then '${NAME} source import --no-extract' to save them locally.`);
  }
  const store = new Store(database, !writable);
  try { print(view, read(store), options); } finally { store.close(); }
}

async function queryAsync<C extends QueryCommand>(view: C, options: Output, read: (store: Store) => Promise<QueryResults[C]>) {
  const { database } = paths();
  if (!existsSync(database)) {
    throw new Error(`No archive found at ${database}.\nRun '${NAME} source scan' to preview sessions, then '${NAME} source import --no-extract' to save them locally.`);
  }
  const store = new Store(database, true);
  try { print(view, await read(store), options); } finally { store.close(); }
}

function nonempty(value: string) {
  if (!value.trim()) throw new InvalidArgumentError("Enter a nonempty value.");
  return value;
}

function days(value: string) {
  if (!/^\d{1,5}d?$/.test(value) || parseInt(value, 10) > 36500) {
    throw new InvalidArgumentError("Use 0 to 36500 whole days, such as 7 or 21d.");
  }
  return parseInt(value, 10);
}

function count(value: string) {
  if (!/^\d+$/.test(value) || Number(value) < 1 || Number(value) > 1000) {
    throw new InvalidArgumentError("Choose a whole number from 1 to 1000.");
  }
  return Number(value);
}

/** `ENTRY@SESSION`, splitting at the last `@`. */
function messageRef(value: string) {
  const at = value.lastIndexOf("@");
  if (at < 1 || at === value.length - 1) throw new InvalidArgumentError("Use ENTRY@SESSION, such as 0a1b2c3d@desk-lamp.");
  return { entry: EntryId.parse(value.slice(0, at)), session: value.slice(at + 1) };
}

type Operation = "list" | "scan" | "import" | "compress" | "maintain" | "rebuild";
interface RunOptions extends Output {
  rebuild?: { session?: string; outdated?: boolean; failed?: boolean; all?: boolean };
  project?: string;
  session?: SessionId;
  olderThan?: number;
  dryRun?: boolean;
  extract?: boolean;
  verbose?: boolean;
  quiet?: boolean;
}

// Only the worker loads the OMP SDK. Help and local queries never need a model.
async function runWorker(command: Operation, options: RunOptions) {
  const payload = JSON.stringify({
    command, olderThan: options.olderThan, project: options.project, session: options.session, rebuild: options.rebuild,
    dryRun: command === "scan" || command === "list" || !!options.dryRun, extract: options.extract !== false,
    text: isText(options), verbose: !!options.verbose, quiet: !!options.quiet,
  });
  const child = Bun.spawn([process.execPath, "--no-env-file", join(import.meta.dir, "maintenance.ts"), payload], {
    stdout: "inherit", stderr: "inherit", stdin: "ignore",
  });
  process.exitCode = await child.exited;
}

const project = () => new Option("-p, --project <dir>", "Match this exact project path").argParser(nonempty);
const tag = () => new Option("-t, --tag <tag>", "Match a session tag").argParser(nonempty);
const limit = () => new Option("-l, --limit <count>", "Show up to this many results").argParser(count).default(20);
const archived = () => new Option("-s, --session <session>", "Limit results to one archived session or a unique ID prefix").argParser(nonempty);
const age = () => new Option("-d, --older-than <days>", "Minimum days since last activity. Use 0 for any age.").argParser(days);
const noModel = () => new Option("-x, --no-extract", "Skip model calls and save messages only");
const preview = () => new Option("-n, --dry-run", "Preview changes without writing or calling a model");
const verbose = () => new Option("-v, --verbose", "Also explain why each skipped session was skipped").conflicts("quiet");
const quiet = () => new Option("-q, --quiet", "Print only errors and machine-readable records");
const words = "Words to match. Each word must match; separate alternatives with commas, such as chair,seat. Use -- before a word that starts with a dash.";
const any = () => new Option("--any", "Match any word or alternative instead of every word");
const since = () => new Option("--since <date>", "From this local day: YYYY-MM-DD, today, yesterday, or an age such as 10d, 3w, 4mo").argParser(value => parseDay(value, "start"));
const until = () => new Option("--until <date>", "Through this local day, in the same forms as --since").argParser(value => parseDay(value, "end"));
const repeat = <T extends string>(choices: readonly T[]) => (value: string, previous: T[] = []) => {
  if (!choices.includes(value as T)) throw new InvalidArgumentError(`Choose from ${choices.join(", ")}.`);
  return [...previous, value as T];
};

function dated<A extends unknown[], O extends OptionValues>(cmd: Command<A, O>) {
  return cmd.addOption(since()).addOption(until());
}

/** Validated dates and parsed concepts shared by the search commands. */
function scope<T extends { since?: number; until?: number; any?: boolean }>(options: T, terms: string[] = []) {
  return { filters: { ...options, ...dateRange(options.since, options.until) }, list: concepts(terms, options.any) };
}

program.commandsGroup("Search the archive:");

const distance = (value: string) => {
  if (!/^\d+$/.test(value) || Number(value) > 100) throw new InvalidArgumentError("Choose a whole number from 0 to 100.");
  return Number(value);
};

const retrieval = () => new Option("-R, --retrieval <mode>", "auto, keyword, semantic (local model) or hybrid (both, fused); default: search.retrieval")
  .choices(retrievals);
const noVectorCache = () => new Option("--no-cache", "Neither read nor store cached query vectors");

/** Search words as text for the semantic channel: alternatives keep their commas. */
const queryText = (terms: string[]) => terms.join(" ").replace(/,/g, ", ").replace(/\s+/g, " ").trim();

function money(value: string) {
  if (!/^\d+(\.\d+)?$/.test(value) || Number(value) > 1000) throw new InvalidArgumentError("Use a dollar amount from 0 to 1000, such as 0.5.");
  return Number(value);
}

/** Approval for a costly run. Without a terminal there is nobody to ask, so the run is refused. */
async function confirm(message: string) {
  if (!process.stdin.isTTY || !process.stderr.isTTY) return false;
  const prompt = createInterface({ input: process.stdin, output: process.stderr });
  try {
    return /^y(es)?$/i.test((await prompt.question(`${message} [y/N] `)).trim());
  } finally {
    prompt.close();
  }
}

outputOptions(dated(program.command("ask")
  .summary("Find evidence for a question, with optional model help")
  .description("Find evidence with IDs, dates and sources. The auto engine chooses local ranking, a grouped model request or individual judgments. For small archives it can send every fact in scope to your configured models. Use -e direct for local ranking only. Run 'ompa config show' to see the active thresholds and spending limits.")
  .argument("<question>", "The question, in quotes", nonempty)
  .option("--keyword <words>", "Extra search words; commas separate alternatives. Repeat for more.", (value: string, previous: string[] = []) => [...previous, nonempty(value)])
  .addOption(new Option("-e, --engine <engine>", "auto, direct (no model), smol (grouped LLM) or judge (one judgment per fact)").choices(engines))
  .addOption(retrieval())
  .option("-D, --deep", "Evaluate every fact in scope, not only retrieved candidates")
  .option("-C, --context", "Add messages and facts around the strongest results")
  .option("-n, --dry-run", "Preview local retrieval, eligible models and cost without sending evaluations")
  .option("--explain", "Report counts, engine, models, cache hits, tokens, cost and time")
  .option("--max-cost <usd>", "Allow up to this estimated cost for this run instead of search.maxCostUsd", money)
  .option("--no-cache", "Ignore and do not update the search cache")
  .addOption(project()).addOption(tag()).addOption(archived())
  .option("-k, --kind <kind>", "Match a fact kind; repeat for several", repeat(factKinds))
  .option("--status <status>", "Match a status; repeat for several", repeat(factStatuses)))
  .addOption(limit()))
  .addHelpText("after", examples("ask \"Which desk lamp did I pick?\" --dry-run", "ask \"Why did we drop the queue?\" -p \"$PWD\" -e judge --explain",
    "ask \"What did I order?\" --since 4mo --until 2mo -k user_action -D", "ask \"Which seat did I settle on?\" -R hybrid -e direct --explain"))
  .action(async (question, options) => {
    const settings = await loadSettings();
    const { cache: cachePath } = paths();
    const cached = options.cache && settings.search.cache.enabled;
    const cache = cached && (!options.dryRun || existsSync(cachePath)) ? new SearchCache(cachePath, !!options.dryRun) : undefined;
    try {
      await queryAsync("ask", options, async store => {
        const { filters } = factScope(store, options);
        const { limit: shown, ...scoped } = filters;
        const result = await ask(store, {
          question, keywords: options.keyword ?? [], filters: scoped, engine: options.engine ?? settings.search.engine,
          retrieval: options.retrieval ?? settings.search.retrieval,
          deep: !!options.deep, context: !!options.context, limit: shown, maxCost: options.maxCost, dryRun: !!options.dryRun,
        }, settings, {
          cache, confirm, semantic: { cache: cached && !options.dryRun },
          // Keep the SDK off the local search path. A preview uses only the offline catalog.
          llm: async () => (await import("./models")).openModel(settings.search.llm, !!options.dryRun),
          judge: async () => (await import("./judge")).openJudge(settings.search.judge, !!options.dryRun),
        });
        return options.explain || options.dryRun ? result : { ...result, explain: undefined };
      });
    } finally {
      if (!options.dryRun) cache?.prune(settings.search.cache.maxAgeDays, settings.search.cache.maxSizeMiB);
      cache?.close();
    }
  });

outputOptions(program.command("context")
  .summary("Read the messages and facts around a fact or message")
  .description(`Show the messages before and after an anchor on its branch, every continuation separately, the facts those messages support and facts directly related to the anchor. Distances count messages, even when only facts are shown. Defaults come from [search.context] in the configuration.`)
  .argument("<anchor>", "fact:ID, fact:SESSION/FACT-SLUG or message:ENTRY@SESSION", nonempty)
  .addOption(new Option("-i, --include <what>", "Show messages, facts or all").choices(contextIncludes))
  .option("-b, --before <count>", "Messages before each anchor message", distance)
  .option("-a, --after <count>", "Messages after each anchor message, along every continuation", distance))
  .addHelpText("after", examples("context fact:4f4", "context fact:desk-lamp/bulb-choice -i facts", "context message:0a1b2c3d@desk-lamp -b 5 -a 2"))
  .action(async (anchor, options) => {
    const defaults = (await loadSettings()).search.context;
    query("context", options, store => store.context(anchor, {
      include: options.include ?? defaults.include, before: options.before ?? defaults.before, after: options.after ?? defaults.after,
    }));
  });

const session = group(program, "session", "List, search and read archived sessions",
  "Work with archived conversations. These commands read only the local archive, never OMP's live sessions.",
  "session list -l 5", "session search migration", "session show 019c62");

outputOptions(dated(session.command("list")
  .summary("List archived sessions, most recent first")
  .description("List archived sessions by their last activity. Filters narrow the list without search words. With dates, only sessions with archived messages in that period are listed.")
  .addOption(project()).addOption(tag())
  .option("--id <pattern>", "Match session slugs: desk-* (prefix), *-lamp (suffix), *-office-* (word), or a slug or ID prefix", nonempty))
  .addOption(limit()))
  .addHelpText("after", examples("session list", "session list -t storage --since 30d", "session list --id 'desk-*'"))
  .action(options => query("sessions", options, store => store.sessions(scope(options).filters)));

outputOptions(dated(session.command("search")
  .summary("Search session titles, summaries and tags")
  .description("Find archived sessions whose title, summary or tags match the words, best match first. With semantic retrieval, sessions close in meaning match too, even without the words.")
  .argument("<words...>", words)
  .addOption(any()).addOption(project()).addOption(tag()).addOption(retrieval()).addOption(noVectorCache())
  .option("--explain", "Also report how the results were retrieved"))
  .addOption(limit()))
  .addHelpText("after", examples("session search backup", "session search --any lamp light bulb", "session search -- --dry-run",
    "session search 'home office' -R semantic"))
  .action(async (terms, options) => {
    const settings = await loadSettings();
    const { retrieval: mode, explain, cache, ...rest } = options;
    await queryAsync(explain ? "sessionSearch" : "search", options, async store => {
      const { filters, list } = scope(rest, terms);
      const found = await searchSessions(store, settings, { list, text: queryText(terms), filters, retrieval: mode ?? settings.search.retrieval },
        { cache: cache && settings.search.cache.enabled });
      return (explain ? found : found.results) as QueryResults["sessionSearch"] & QueryResults["search"];
    });
  });

for (const view of ["show", "tree"] as const) {
  const tree = view === "tree";
  outputOptions(session.command(view)
    .summary(tree ? "Browse branches and find message IDs" : "Read a conversation or one branch")
    .description(tree ? `View the branches of an archived session. Pass a message ID to '${NAME} session show --leaf' to read the conversation up to that point.`
      : `Read the messages of an archived session. Use '${NAME} session tree' to find a message ID, then --leaf to follow only that branch.`)
    .argument("<session>", "Session slug, ID, or a unique prefix of either", nonempty)
    .option("--leaf <entry>", "Show only the path from the first message to this ID", value => EntryId.parse(nonempty(value))))
    .addHelpText("after", examples(`session ${view} 019c62`, `session ${view} 019c62 --leaf 01234567`))
    .action((id, options) => query(view, options, store => store.show(store.resolve(id), tree, options.leaf)));
}

const message = group(program, "message", "Search and read archived messages",
  "Find individual archived messages and read them with their source details.",
  "message search 'connection pool'", "message show 0a1b2c3d@019c62");

outputOptions(dated(message.command("search")
  .summary("Search the text of archived messages")
  .description("Find archived messages that match the words, best match first. Dates apply to each message's own time.")
  .argument("<words...>", words)
  .addOption(any()).addOption(project()).addOption(tag()).addOption(archived())
  .addOption(new Option("-r, --role <role>", "Match messages from one author").choices(["user", "assistant", "advisor"] as const)))
  .addOption(limit()))
  .addHelpText("after", examples("message search timeout -r user", "message search retry,backoff -s 019c62", "message search lamp --since 2026-03-01 --until 2026-03-31"))
  .action((terms, options) => query("search", options, store => {
    const { filters, list } = scope(options, terms);
    return store.searchMessages(list, {
      ...filters, role: options.role as Message["role"] | undefined, session: options.session ? store.resolve(options.session) : undefined,
    });
  }));

outputOptions(message.command("show")
  .summary("Read one archived message")
  .description("Print one archived message with its author, time, model and preservation details.")
  .argument("<entry@session>", "Message ID, then @ and the session slug or ID", messageRef))
  .addHelpText("after", examples("message show 0a1b2c3d@019c62"))
  .action((ref, options) => query("message", options, store => store.message(store.resolve(ref.session), ref.entry)));

const fact = group(program, "fact", "List and search extracted facts",
  "Work with facts that a model extracted from archived conversations. Each fact lists the messages that support it.",
  "fact list -s 019c62", "fact search backup schedule");

function factFilters<A extends unknown[], O extends OptionValues>(cmd: Command<A, O>) {
  return outputOptions(dated(cmd.addOption(project()).addOption(tag()).addOption(archived())
    .option("-k, --kind <kind>", `Match a fact kind; repeat for several: ${factKinds.join(", ")}`, repeat(factKinds))
    .option("--status <status>", `Match a status; repeat for several: ${factStatuses.join(", ")}`, repeat(factStatuses))
    .option("-S, --subject <text>", "Match subjects containing this text", nonempty))
    .addOption(limit()));
}

/** Fact filters with the session resolved and dates checked. Dates apply to the latest supporting message. */
function factScope(store: Store, options: Parameters<typeof scope>[0] & { limit: number; session?: string; kind?: string[]; status?: string[] }, terms?: string[]) {
  const { filters, list } = scope(options, terms);
  return { list, filters: { ...filters, kinds: options.kind, statuses: options.status, session: options.session ? store.resolve(options.session) : undefined } };
}

factFilters(fact.command("list")
  .summary("List facts, newest evidence first")
  .description("List extracted facts with the IDs of the messages that support them. Filters narrow the list without search words. Dates apply to each fact's latest supporting message."))
  .addHelpText("after", examples("fact list -k decision -k user_choice", "fact list -s 019c62 -l 5", "fact list --since 4mo --until 2mo"))
  .action(options => query("facts", options, store => {
    const { filters } = factScope(store, options);
    return store.facts([], filters);
  }));

factFilters(fact.command("search")
  .summary("Search fact subjects, content and reasons")
  .description("Find facts that match the words, best match first. Subjects weigh most, then content, then reasons. Confirmed decisions and choices rank above alternatives, which stay in the list unless you filter them out. With semantic retrieval, facts close in meaning match too, even without the words; filters still apply first.")
  .argument("<words...>", words).addOption(any()).addOption(retrieval()).addOption(noVectorCache())
  .option("--explain", "Also report how the results were retrieved"))
  .addHelpText("after", examples("fact search lamp,light bulb", "fact search --any chair seat stool", "fact search backup --status confirmed",
    "fact search 'comfortable seating' -R hybrid --explain"))
  .action(async (terms, options) => {
    const settings = await loadSettings();
    const { retrieval: mode, explain, cache, ...rest } = options;
    await queryAsync(explain ? "factSearch" : "facts", options, async store => {
      const { filters, list } = factScope(store, rest, terms);
      const found = await searchFacts(store, settings, { list, text: queryText(terms), filters, retrieval: mode ?? settings.search.retrieval },
        { cache: cache && settings.search.cache.enabled });
      return (explain ? found : found.results) as QueryResults["factSearch"] & QueryResults["facts"];
    });
  });

outputOptions(fact.command("show")
  .summary("Show one fact with its sources")
  .description("Show a fact by its short ID or by SESSION/FACT-SLUG. A retired fact stays readable but never points to a different claim.")
  .argument("<fact>", "Short fact ID, such as 4f4, or session-slug/fact-slug", nonempty))
  .addHelpText("after", examples("fact show 4f4", "fact show desk-lamp/bulb-choice"))
  .action((ref, options) => query("fact", options, store => store.fact(ref)));

outputOptions(fact.command("related")
  .summary("Show facts explicitly linked to a fact")
  .description(`Show facts that this fact accepts, rejects, is based on, implements, supersedes, contradicts or supports, and facts that point to it. '${NAME} context' adds the nearby messages and facts.`)
  .argument("<fact>", "Short fact ID, such as 4f4, or session-slug/fact-slug", nonempty))
  .addHelpText("after", examples("fact related 4f4", "fact related desk-lamp/bulb-choice -j"))
  .action((ref, options) => query("related", options, store => store.related(ref)));

outputOptions(fact.command("rebuild").usage("(--session <session> | --outdated | --failed | --all) [options]")
  .summary("Extract facts again from archived messages")
  .description("Regenerate facts from archived messages, without the original OMP sessions. The extraction model receives the text and prior claims from the same branch. Matching claims keep their IDs. A failure leaves earlier facts in place. Maintenance never retries a failure or refreshes facts just because the extraction algorithm changed.")
  .addOption(new Option("-s, --session <session>", "Rebuild one session, by slug, ID or unique prefix").argParser(nonempty).conflicts(["outdated", "failed", "all"]))
  .addOption(new Option("--outdated", "Rebuild sessions whose facts are missing or older than the current extraction").conflicts(["failed", "all"]))
  .addOption(new Option("--failed", "Retry sessions whose last extraction failed").conflicts("all"))
  .option("--all", "Rebuild every session")
  .addOption(preview()).addOption(quiet()), true)
  .addHelpText("after", examples("fact rebuild --outdated --dry-run", "fact rebuild -s desk-lamp", "fact rebuild --failed"))
  .action(options => {
    const { session: target, outdated, failed, all } = options;
    if (!target && !outdated && !failed && !all) throw new InvalidArgumentError("Choose --session, --outdated, --failed or --all.");
    return runWorker("rebuild", { ...options, session: undefined, rebuild: { session: target, outdated, failed, all } });
  });

program.commandsGroup("Archive OMP sessions:");

const source = group(program, "source", "Preview, import and compress original OMP sessions",
  "Work with OMP's original session files. Importing copies conversations into the archive; OMP keeps the originals.",
  "source scan", "source import -x -p \"$PWD\"");

outputOptions(source.command("list")
  .summary("List original OMP sessions and their archive state")
  .description("List OMP's session files across all projects and show whether the archive holds their current version.")
  .addOption(age()).addOption(project()))
  .addHelpText("after", examples("source list", "source list -p \"$PWD\" -j"))
  .action(options => runWorker("list", options));

function selectSources(name: "scan" | "import") {
  return source.command(name)
    .addOption(age()).addOption(project())
    .option("-s, --session <id>", "Select one OMP session by its full ID", value => SessionId.parse(nonempty(value)));
}

outputOptions(selectSources("scan")
  .summary("Preview sessions ready to import")
  .description("List new or changed sessions without saving them or calling a model. The default wait is 21 days unless you change it in the configuration.")
  .option("-x, --no-extract", "Skip sessions that only need fact extraction"), true)
  .addHelpText("after", examples("source scan", "source scan -d 7 -p \"$PWD\""))
  .action(options => runWorker("scan", options));

outputOptions(selectSources("import")
  .summary("Save conversations and extract facts")
  .description("Save sessions after 21 days of inactivity by default. OMP keeps the originals. The configured model receives message text to summarize it and extract facts. Use -x to keep the text local.")
  .addOption(preview()).addOption(noModel()).addOption(verbose()).addOption(quiet()), true)
  .addHelpText("after", examples("source import -n -d 7", "source import -x -p \"$PWD\""))
  .action(options => runWorker("import", options));

outputOptions(source.command("compress")
  .summary("Compress idle OMP session files")
  .description("Compress idle session files in place on APFS or NTFS. OMP reads compressed files transparently. Nothing is archived.")
  .option("-d, --older-than <days>", "Minimum idle days. Defaults to compressAfterDays from the configuration.", days)
  .addOption(preview()).addOption(quiet()))
  .addHelpText("after", examples("source compress -n", "source compress -d 14"))
  .action(options => runWorker("compress", options));

function maintenanceRun(cmd: Command, prefix = "") {
  return outputOptions(cmd
    .summary("Compress idle sessions and update the archive")
    .description(`${prefix}Run maintenance across all projects. By default, OMP compresses sessions after 7 days on APFS or NTFS. Importing starts after 21 days and sends text to the configured model unless you use -x. Originals stay in OMP. Afterwards, maintenance vacuums the archive when its unused space passes the [vacuum] limits.`)
    .option("-d, --older-than <days>", "Change the import age for this run, not the compression age", days)
    .addOption(preview()).addOption(noModel()).addOption(verbose()).addOption(quiet()), true)
    .action(options => runWorker("maintain", options));
}

const maintenance = group(program, "maintenance", "Run maintenance and review past runs",
  `Run the same work as the scheduled job, and review what earlier runs did. '${NAME} maintain' is a shortcut for '${NAME} maintenance run'. Every run except a dry run is recorded in a maintenance log next to the archive: the sessions it archived or compressed and the disk space it gave back.`,
  "maintenance run -n", "maintenance list", "maintenance stats --since 30d");
maintenanceRun(maintenance.command("run")).addHelpText("after", examples("maintenance run -n", "maintenance run --no-extract"));

/** Reads the maintenance log. Before the first run there is no file, which reads as an empty log. */
function readLog<C extends QueryCommand>(view: C, options: Output, read: (log: MaintenanceLog) => QueryResults[C]) {
  const { maintenance: file } = paths();
  const log = existsSync(file) ? new MaintenanceLog(file, true) : new MaintenanceLog(":memory:");
  try { print(view, read(log), options); } finally { log.close(); }
}

outputOptions(dated(maintenance.command("list")
  .summary("List maintenance runs, newest first")
  .description("List recorded maintenance runs with their status, duration, the sessions they archived and compressed, and the disk space they gave back. Dates apply to each run's start.")
  .addOption(limit())))
  .addHelpText("after", examples("maintenance list", "maintenance list --since 7d", "maintenance list -l 5 -j"))
  .action(options => readLog("maintenanceRuns", options, log => log.runs({ ...dateRange(options.since, options.until), limit: options.limit })));

outputOptions(maintenance.command("show")
  .summary("Show one maintenance run and its sessions")
  .description("Show a run's settings and outcome, then every session it archived or compressed: messages saved, failures, and each session's disk use before and after compression.")
  .argument("<run>", "Run number from 'maintenance list'", value => {
    try { return RunId.parse(value); } catch (error) { throw new InvalidArgumentError(errorMessage(error)); }
  }))
  .addHelpText("after", examples("maintenance show 12", "maintenance show 12 -j"))
  .action((run, options) => readLog("maintenanceRun", options, log => log.run(run)));

outputOptions(dated(maintenance.command("stats")
  .summary("Summarize maintenance runs")
  .description("Count runs by status and total what they did: sessions and messages archived, failures, files compressed, disk space freed by compression and vacuuming, and texts embedded. A session archived again after it changed counts once per run. Dates apply to each run's start.")))
  .addHelpText("after", examples("maintenance stats", "maintenance stats --since 4w", "maintenance stats -j"))
  .action(options => readLog("maintenanceStats", options, log => log.stats(dateRange(options.since, options.until))));

maintenanceRun(program.command("maintain"), `Shortcut for '${NAME} maintenance run'. `)
  .summary(`Shortcut for '${NAME} maintenance run'`)
  .addHelpText("after", examples("maintain -n", "maintain --no-extract"));

program.commandsGroup("Manage:");

const db = group(program, "db", "Check the archive database",
  "Inspect the local archive database. Only 'db vacuum' changes the file, and it keeps every record.", "db stats", "db coverage --by month", "db verify", "db vacuum");

outputOptions(db.command("coverage")
  .summary("Show which periods and sessions the archive holds")
  .description("Show the earliest and latest archived messages, counts, and how many sessions have current facts. A period with archived messages may still miss sessions that were never imported, so an empty search is not proof that something never happened.")
  .addOption(new Option("--by <group>", "Also break the counts down by month or project").choices(["month", "project"] as const)))
  .addHelpText("after", examples("db coverage", "db coverage --by month", "db coverage --by project -j"))
  .action(async options => {
    const { archiveAfterDays } = await loadSettings();
    query("coverage", options, store => ({ ...store.coverage(options.by), archiveAfterDays }));
  });
for (const view of ["stats", "verify"] as const) {
  outputOptions(db.command(view)
    .summary(view === "stats" ? "Count sessions, messages, tags and facts, and show the database size" : "Check the archive for database errors")
    .description(view === "stats" ? "Count saved messages, facts and tags. See how many sessions have summaries and how large the database is, including space in unused pages."
      : "Check the SQLite database and its references without changing the archive. A failed check returns a nonzero exit code."))
    .addHelpText("after", examples(`db ${view}`, `db ${view} -j`))
    .action(options => query(view, options, store => store[view](), view === "verify"));
}

outputOptions(db.command("vacuum")
  .summary("Give unused space in the archive back to the disk")
  .description("Rewrite the database without its unused pages, which deleted and replaced records leave behind. 'db stats' shows how much space is unused. Every record is kept. The rewrite needs free disk space of up to twice the archive size and waits for other ompa commands to finish. Maintenance does this on its own once the unused space passes the limits under [vacuum] in the configuration."))
  .addHelpText("after", examples("db vacuum", "db vacuum -j"))
  .action(options => query("vacuum", options, store => store.vacuum(), true));

const embedding = group(program, "embedding", "Manage local semantic retrieval",
  "Semantic retrieval finds facts and sessions by meaning, with a model that runs on this computer. It is off until you install a model and set enabled = true under [embedding]. The index is derived from the archive, lives in the cache directory and can be deleted and rebuilt at any time. No command downloads anything except 'embedding model install'.",
  "embedding model install", "embedding sync --dry-run", "embedding status");

/** The model the settings select, or the one named on the command line. */
function chosenModel(settings: Settings, name?: string, quantization?: (typeof weightVariants)[number]) {
  return { name: name ? ModelName.parse(name) : settings.embedding.model.name, quantization: quantization ?? settings.embedding.model.quantization };
}

function openArchive() {
  const { database } = paths();
  if (!existsSync(database)) {
    throw new Error(`No archive found at ${database}.\nRun '${NAME} source scan' to preview sessions, then '${NAME} source import --no-extract' to save them locally.`);
  }
  return new Store(database, true);
}

const progressLine = (text: boolean) => text && process.stderr.isTTY ? (line: string) => process.stderr.write(`\r\x1b[2K${line}`) : undefined;
const endProgress = (text: boolean) => { if (text && process.stderr.isTTY) process.stderr.write("\r\x1b[2K"); };

outputOptions(embedding.command("status")
  .summary("Show the model, index coverage and next steps")
  .description("Show whether semantic retrieval is enabled and installed, which index generation is active, how much of the archive it covers, failures, disk use and what to run next. Reads only."))
  .addHelpText("after", examples("embedding status", "embedding status -j"))
  .action(async options => {
    const settings = await loadSettings();
    const { name, quantization } = settings.embedding.model;
    const store = existsSync(paths().database) ? new Store(paths().database, true) : undefined;
    try {
      const index = indexStatus(store, settings);
      const model = installState(name, quantization);
      const ready = modelReady(settings);
      const next: string[] = [];
      if (!ready) next.push(model.problem ?? `Run '${NAME} embedding model install' to download ${name} (${quantization}) once.`);
      if (!settings.embedding.enabled) next.push("Set enabled = true under [embedding] in config.toml to use semantic retrieval.");
      if (index.problem) {
        // Catalog errors already give recovery instructions. Rebuild alone cannot fix a broken catalog.
        if (index.generation) next.push(`Run '${NAME} embedding verify' to diagnose the index, then '${NAME} embedding rebuild'.`);
      } else if (settings.embedding.enabled && ready && !store) next.push(`Import sessions first with '${NAME} source import'.`);
      else if (settings.embedding.enabled && ready && (!index.generation || index.pending || index.matches?.profile === false || index.matches?.archive === false)) {
        next.push(index.matches && (!index.matches.profile || !index.matches.archive) ? `Run '${NAME} embedding rebuild'.` : `Run '${NAME} embedding sync' to index pending documents.`);
      }
      if (index.failures.count) next.push(`Run '${NAME} embedding sync' to retry missing documents. For a failed precision upgrade, repeat 'embedding rebuild' with the same --precision.`);
      const view: EmbeddingStatusView = { enabled: settings.embedding.enabled, model, profile: profileHash(configuredProfile(settings)), index, next };
      print("embeddingStatus", view, options);
    } finally { store?.close(); }
  });

for (const rebuild of [false, true]) {
  const name = rebuild ? "rebuild" : "sync";
  let cmd = embedding.command(name)
    .summary(rebuild ? "Build a fresh index generation" : "Embed new and changed facts and sessions")
    .description(rebuild
      ? "Build a new generation from the archive, at --precision or the configured precision. Vectors are reused when the precision stays the same or goes down; going up needs the model again. The current generation stays searchable until the new one is published."
      : "Bring the index up to date: embed only new or changed text locally, reuse everything else, drop what the archive no longer holds and publish a new generation atomically. An interrupted run resumes where it stopped. Keeps the precision of the current generation.")
    .addOption(preview()).addOption(quiet());
  if (rebuild) cmd = cmd.addOption(new Option("--precision <precision>", "Stored vector precision: int8, fp16 or fp32").choices(precisions));
  outputOptions(cmd)
    .addHelpText("after", examples(`embedding ${name} -n`, rebuild ? "embedding rebuild --precision fp16" : "embedding sync"))
    .action(async (options: { dryRun?: boolean; quiet?: boolean; precision?: (typeof precisions)[number]; json?: boolean; text?: boolean }) => {
      const settings = await loadSettings();
      if (!options.dryRun) {
        const reason = unavailableReason(settings);
        if (reason) throw new Error(reason);
      }
      const store = openArchive();
      const text = isText(options);
      try {
        const result = await syncIndex(store, settings, {
          dryRun: options.dryRun, rebuild: rebuild ? { precision: options.precision ?? settings.embedding.index.precision } : undefined,
          progress: options.quiet ? undefined : progressLine(text), open: () => openEmbedder(settings),
        });
        endProgress(text);
        // Left-out documents fail the command in every output mode, so scripts notice.
        if (result.failed) process.exitCode = 1;
        if (!text) return console.log(JSON.stringify(result, null, 2));
        if (options.quiet) return;
        const docs = `${result.documents.facts} facts and ${result.documents.sessions} sessions`;
        if (result.dryRun) {
          console.log(result.upToDate ? `The semantic index is up to date with ${docs}. Nothing was written.`
            : `Nothing was written. A ${name} would embed ${result.embed} texts locally, reuse ${result.reused}, and drop ${result.removed} changed or removed documents, for ${docs} at ${result.precision}.`);
          return;
        }
        if (!result.archive) return console.log("The archive is empty; there is nothing to index.");
        console.log(result.upToDate ? `The semantic index is up to date with ${docs}.`
          : `Published generation ${result.generation}: ${docs}, ${result.embedded} texts embedded, ${result.reused} reused, ${(result.bytes / 1048576).toFixed(1)} MiB at ${result.precision}${result.modelLoadMs === null ? "" : `, model loaded in ${result.modelLoadMs} ms`}, ${(result.elapsedMs / 1000).toFixed(1)} s.`);
        if (result.failed) {
          console.log(`${result.failed} texts could not be embedded and were left out; keyword search still finds them. Run '${NAME} embedding status' for details.`);
        }
      } catch (error) {
        endProgress(text);
        if (text || !(error instanceof IndexIncomplete)) throw error;
        process.exitCode = 1;
        console.log(JSON.stringify({ ...error.result, error: error.message }, null, 2));
      } finally {
        store.close();
      }
    });
}

embedding.command("verify")
  .summary("Check the index and the installed model")
  .description("Check the catalog, the active generation's checksum and its agreement with the catalog, and every byte of the installed model against its pinned digest. A failed check returns a nonzero exit code; 'embedding rebuild' or 'embedding model install' repairs it.")
  .addHelpText("after", examples("embedding verify"))
  .action(async () => {
    const settings = await loadSettings();
    const { name, quantization } = settings.embedding.model;
    const index = verifyIndex(settings);
    const state = installState(name, quantization);
    const model = state.problem ? [state.problem] : state.installed ? await verifyModel(name, quantization) : [];
    const problems = [...index.problems, ...model.map(p => `Model: ${p}`)];
    if (problems.length) throw new Error(problems.join("\n"));
    console.log([index.checked ? "The semantic index is intact." : "There is no semantic index.",
      state.installed ? `The ${name} model (${quantization}) matches its pinned digests.` : `The ${name} model (${quantization}) is not installed.`].join("\n"));
  });

embedding.command("prune")
  .summary("Remove unused index files and old cached queries")
  .description("Delete index generations no search is using, leftovers from interrupted runs, data for other models and cached query vectors unused for search.cache.maxAgeDays. The active generation, models and the archive stay.")
  .addHelpText("after", examples("embedding prune"))
  .action(async () => {
    const settings = await loadSettings();
    const store = existsSync(paths().database) ? openArchive() : undefined;
    try {
      const r = pruneIndex(settings, settings.search.cache.maxAgeDays, store);
      console.log(`Removed ${r.generations} old generations, ${r.files} leftover files, ${r.pending + r.failures} obsolete records and ${r.queries} cached queries.`);
    } finally { store?.close(); }
  });

embedding.command("clear")
  .summary("Delete the semantic index")
  .description("Remove the semantic index without touching other files or active readers. Run 'embedding sync' to rebuild it.")
  .addHelpText("after", examples("embedding clear"))
  .action(() => console.log(clearIndex() ? "Semantic index deleted." : "There is no semantic index."));

const embeddingModel = group(embedding, "model", "List, install and remove local embedding models",
  "Models are pinned to one upstream revision and every file to its SHA-256 digest. Installing downloads only those files and verifies them before use; it does not change config.toml.",
  "embedding model list", "embedding model install");

const variant = () => new Option("-w, --weights <precision>", "Model weight precision: int8 (default) or fp32").choices(weightVariants);

outputOptions(embeddingModel.command("list")
  .summary("List supported models and what is installed")
  .description("List every supported model and weight precision, its download size and whether it is installed."))
  .addHelpText("after", examples("embedding model list"))
  .action(async options => {
    const settings = await loadSettings();
    const rows = Object.values(models).flatMap(spec => weightVariants.map(w => {
      const state = installState(spec.name, w);
      const bytes = [...spec.common, spec.weights[w]].reduce((n, a) => n + a.size, 0);
      const selected = settings.embedding.model.name === spec.name && settings.embedding.model.quantization === w;
      return { model: spec.name, weights: w, bytes, installed: state.installed, selected, description: spec.description };
    }));
    if (!isText(options)) return console.log(JSON.stringify(rows, null, 2));
    for (const r of rows) {
      console.log(`${r.selected ? "*" : " "} ${r.model} ${r.weights.padEnd(4)}  ${(r.bytes / 1048576).toFixed(0).padStart(4)} MiB  ${r.installed ? "installed" : "not installed"}  ${r.description}`);
    }
    console.log("\n* selected in config.toml");
  });

outputOptions(embeddingModel.command("info")
  .summary("Show a model's source, files and digests")
  .description("Show the pinned repository and revision, license, dimensions, prefixes, languages, every file with its size and SHA-256 digest, and the install state.")
  .argument("[model]", "Model name; default: the configured one")
  .addOption(variant()))
  .addHelpText("after", examples("embedding model info", "embedding model info multilingual-e5-small -w fp32"))
  .action(async (name, options) => {
    const settings = await loadSettings();
    const chosen = chosenModel(settings, name, options.weights);
    const spec = models[chosen.name];
    const info = { ...spec, weights: undefined, files: [...spec.common, spec.weights[chosen.quantization]], quantization: chosen.quantization,
      profile: profileHash(configuredProfile({ ...settings, embedding: { ...settings.embedding, model: { ...settings.embedding.model, ...chosen } } })),
      install: installState(chosen.name, chosen.quantization) };
    if (!isText(options)) return console.log(JSON.stringify(info, null, 2));
    console.log([`${spec.name} (${chosen.quantization} weights)`, spec.description, `Source: ${spec.repository} at ${spec.revision}`, `License: ${spec.license}`,
      `Dimensions: ${spec.dimensions}, up to ${spec.maxTokens} tokens per chunk; longer text is split into overlapping chunks`,
      `Prefixes: "${spec.prefixes.query}" for questions, "${spec.prefixes.passage}" for documents`, `Languages: ${spec.languages}`,
      `Installed: ${info.install.installed ? `yes, ${info.install.directory}` : "no"}`, "Files:",
      ...info.files.map(f => `  ${f.file}  ${f.size} bytes  sha256 ${f.sha256}`)].join("\n"));
  });

embeddingModel.command("install")
  .summary("Download and verify a model")
  .description("Download the pinned files of a model into the cache directory, verify their sizes and SHA-256 digests, and publish each one only after it passes. Files already present and intact are kept. Nothing else ever downloads a model.")
  .argument("[model]", "Model name; default: the configured one")
  .addOption(variant())
  .addHelpText("after", examples("embedding model install", "embedding model install multilingual-e5-small -w fp32"))
  .action(async (name, options) => {
    const settings = await loadSettings();
    const chosen = chosenModel(settings, name, options.weights);
    const state = await installModel(chosen.name, chosen.quantization, progressLine(true));
    endProgress(true);
    console.log(`Installed ${chosen.name} (${chosen.quantization}) in ${state.directory}, ${(state.bytes / 1048576).toFixed(0)} MiB.`);
    if (!settings.embedding.enabled) console.log(`Set enabled = true under [embedding] in config.toml, then run '${NAME} embedding sync'.`);
  });

embeddingModel.command("remove")
  .summary("Delete a downloaded model")
  .description("Delete the files of one weight precision, and the shared tokenizer files when no other precision needs them. Semantic retrieval with that model stops working until it is installed again; the index stays.")
  .argument("[model]", "Model name; default: the configured one")
  .addOption(variant())
  .addHelpText("after", examples("embedding model remove", "embedding model remove multilingual-e5-small -w fp32"))
  .action(async (name, options) => {
    const chosen = chosenModel(await loadSettings(), name, options.weights);
    console.log(removeModel(chosen.name, chosen.quantization) ? `Removed ${chosen.name} (${chosen.quantization}).` : `${chosen.name} (${chosen.quantization}) is not installed.`);
  });

const cache = group(program, "cache", "Inspect and clear the search cache",
  "The search cache keeps model classifications so repeated questions cost less. It holds hashes, fact IDs and classes, never question or fact text, and can be deleted at any time.",
  "cache stats", "cache prune --older-than 30", "cache clear");

outputOptions(cache.command("stats")
  .summary("Show the cache size and age")
  .description("Show where the search cache is, how many entries it holds, its size and its oldest entry."))
  .addHelpText("after", examples("cache stats"))
  .action(options => {
    const { cache: file } = paths();
    let stats: CacheStats = { path: file, entries: 0, bytes: 0, oldest: null };
    if (existsSync(file)) {
      const c = new SearchCache(file);
      try { stats = c.stats(); } finally { c.close(); }
    }
    if (!isText(options)) return console.log(JSON.stringify(stats, null, 2));
    console.log(`Cache: ${stats.path}\nEntries: ${stats.entries}\nSize: ${(stats.bytes / 1024).toFixed(1)} KiB${stats.oldest ? `\nOldest: ${new Date(stats.oldest).toISOString().slice(0, 10)}` : ""}`);
  });

cache.command("prune")
  .summary("Remove old or excess cache entries")
  .description("Remove entries unused for the given number of days (default: search.cache.maxAgeDays), then the least recently used entries until the cache fits search.cache.maxSizeMiB.")
  .option("-d, --older-than <days>", "Remove entries unused for this many days", days)
  .addHelpText("after", examples("cache prune", "cache prune --older-than 30"))
  .action(async options => {
    const { search } = await loadSettings();
    const { cache: file } = paths();
    if (!existsSync(file)) return console.log("The search cache is empty.");
    const c = new SearchCache(file);
    try { console.log(`Removed ${c.prune(options.olderThan ?? search.cache.maxAgeDays, search.cache.maxSizeMiB)} cache entries.`); } finally { c.close(); }
  });

cache.command("clear")
  .summary("Delete the search cache")
  .description("Delete the cache file. The archive is not touched; later searches only run slower until the cache refills.")
  .addHelpText("after", examples("cache clear"))
  .action(() => console.log(clearCache(paths().cache) ? "Search cache deleted." : "The search cache is already empty."));

const benchmark = group(program, "benchmark", "Measure search quality with a benchmark file",
  "Run labeled questions from an explicit TOML file. A file either embeds a synthetic archive or names an existing archive, which is read through a temporary copy and never changed. Reports name cases by ID only.",
  "benchmark validate benchmarks/public.toml", "benchmark run benchmarks/public.toml");

benchmark.command("validate")
  .summary("Check a benchmark file and its references")
  .description("Parse the file and resolve every fact and message reference against its archive. A failed check returns a nonzero exit code.")
  .argument("<file>", "Benchmark TOML file", nonempty)
  .addHelpText("after", examples("benchmark validate benchmarks/public.toml"))
  .action(async file => {
    const bench = await loadBenchmark(file);
    const archive = await BenchmarkArchive.open(bench, file);
    try {
      const problems = checkReferences(bench, archive.store);
      if (problems.length) throw new Error(`${file} has unresolved references:\n${problems.join("\n")}`);
      console.log(`${file} is valid: ${bench.cases.length} cases${bench.sessions.length ? `, ${bench.sessions.length} sessions` : ""}${bench.scales.length ? `, ${bench.scales.length} scales` : ""}.`);
    } finally {
      archive.close();
    }
  });

outputOptions(benchmark.command("run")
  .summary("Run a benchmark and report retrieval metrics")
  .description("Measure retrieval at the file's result limit. All engines skip automatic deep search so misses count. Only cases marked deep evaluate the entire scope. The default direct engine ranks locally. Use -e to choose a model evaluator. Semantic runs build an in-memory index with the installed model. One budget covers all cases, scales and cache passes. A file may lower your spending and concurrency limits, never raise them. Failed cases do not score and cause a nonzero exit.")
  .argument("<file>", "Benchmark TOML file", nonempty)
  .addOption(new Option("-e, --engine <engine>", "Engine for every case").choices(engines))
  .addOption(new Option("-R, --retrieval <mode>", "Retrieval for every case; default: the file's, else keyword").choices(retrievals))
  .addOption(new Option("--precision <precision>", "Stored vector precision of the in-memory index").choices(precisions))
  .option("--no-cache", "Run each case once without a cache"))
  .addHelpText("after", examples("benchmark run benchmarks/public.toml", "benchmark run my-cases.toml -e judge --no-cache",
    "benchmark run benchmarks/semantic.toml -R hybrid -e direct"))
  .action(async (file, options) => {
    const bench = await loadBenchmark(file);
    const settings = await loadSettings();
    const text = isText(options);
    const report = await runBenchmark(bench, file, {
      engine: options.engine, cache: options.cache, settings, retrieval: options.retrieval, precision: options.precision,
      progress: text && process.stderr.isTTY ? line => process.stderr.write(`\r\x1b[2K${line}`) : undefined,
      deps: {
        confirm,
        // The OMP SDK loads only for model engines.
        llm: async () => (await import("./models")).openModel(settings.search.llm),
        judge: async () => (await import("./judge")).openJudge(settings.search.judge),
      },
    });
    if (text && process.stderr.isTTY) process.stderr.write("\r\x1b[2K");
    console.log(text ? renderBenchmark(report) : JSON.stringify(report, null, 2));
    if (report.cases.some(c => c.error)) process.exitCode = 1;
  });

const job = group(program, "job", "Schedule daily maintenance",
  `Schedule '${NAME} maintenance run' for your user account. Install the job first, then enable it when you are ready. Times are local.`,
  "job install --time 04:30", "job enable", "job status");

job.command("install")
  .summary("Create a daily job, initially disabled")
  .description("Create a disabled job or update an existing one. Reinstalling keeps its enabled state. Use 'job enable' to start the schedule.")
  .option("--time <HH:MM>", "Daily start time in 24-hour format", DailyTime.DEFAULT.toString())
  .addHelpText("after", examples("job install", "job install --time 04:30"))
  .action(options => runJob("install", options.time));

job.command("edit").usage("--time <HH:MM>")
  .summary("Change the daily start time")
  .description("Change the time without enabling or disabling the job.")
  .requiredOption("--time <HH:MM>", "New local start time in 24-hour format")
  .addHelpText("after", examples("job edit --time 23:00"))
  .action(options => runJob("edit", options.time));

for (const [action, summary, details] of [
  ["status", "Check the schedule and current state", "Check whether the job is installed and enabled. This does not run maintenance."],
  ["enable", "Start the daily schedule", "Enable the installed job. Scheduled runs use the extraction model from your configuration."],
  ["disable", "Pause the schedule", "Stop future runs without removing the job. Use 'job enable' to resume."],
  ["uninstall", "Remove the scheduled job", "Remove the schedule. Your archive, settings and original OMP sessions stay in place."],
] as const) {
  job.command(action).summary(summary).description(details)
    .addHelpText("after", examples(`job ${action}`))
    .action(() => runJob(action, undefined));
}

const config = group(program, "config", "Show, edit and check settings",
  "Settings live in config.toml. If it is missing, the built-in defaults apply.", "config show", "config validate");

outputOptions(config.command("show")
  .summary("Show settings and file locations")
  .description("Show the settings in effect and where to edit them."))
  .addHelpText("after", examples("config show", "config show -j"))
  .action(async options => print("config", { ...paths(), settings: await loadSettings() }, options));

config.command("path")
  .summary("Print the configuration file path")
  .description("Print where config.toml is read from. The file does not need to exist.")
  .addHelpText("after", examples("config path"))
  .action(() => console.log(paths().config));

config.command("validate")
  .summary("Check config.toml for errors")
  .description("Check the configuration file and report every invalid setting. A failed check returns a nonzero exit code.")
  .addHelpText("after", examples("config validate"))
  .action(async () => {
    const file = paths().config;
    const exists = await Bun.file(file).exists();
    await loadSettings(file);
    console.log(exists ? `${file} is valid.` : `${file} does not exist. The built-in defaults apply.`);
  });

config.command("edit")
  .summary("Open config.toml in your editor")
  .description("Open the configuration in $VISUAL or $EDITOR, creating a commented template if needed, then check it.")
  .addHelpText("after", examples("config edit"))
  .action(async () => console.log(`${await editSettings()} is valid.`));

const skill = group(program, "skill", "Set up archive search in OMP",
  "Give OMP instructions for searching archived conversations and tracing facts to their sources.", "skill install", "skill status");

skill.command("install")
  .summary("Install or update the search skill")
  .description("Copy the bundled skill to ~/.agents/skills/omp-archive. This does not import sessions or install a scheduled job.")
  .addHelpText("after", examples("skill install"))
  .action(async () => {
    const file = await installSkill();
    console.log(process.stdout.isTTY ? `Search skill installed at ${file}` : file);
  });

skill.command("uninstall")
  .summary("Remove the search skill")
  .description("Remove the skill that 'skill install' copied. A skill you wrote yourself is never removed.")
  .addHelpText("after", examples("skill uninstall"))
  .action(async () => console.log(await uninstallSkill() ? "Search skill removed." : "The search skill is not installed."));

outputOptions(skill.command("status")
  .summary("Check whether the installed skill is current")
  .description("Compare the installed skill with the one bundled with this version."))
  .addHelpText("after", examples("skill status"))
  .action(async options => {
    const status = await skillStatus();
    if (!isText(options)) return console.log(JSON.stringify(status, null, 2));
    const advice = { missing: "Run 'ompa skill install'.", current: "", outdated: "Run 'ompa skill install' to update it.",
      unmanaged: "This file was not installed by ompa, so ompa leaves it alone." }[status.state];
    console.log(`Skill: ${status.state}\nPath: ${status.path}${advice && `\n${advice}`}`);
  });

try { await runCli(process.argv.slice(2)); } catch (error) {
  console.error(`error: ${errorMessage(error)}`);
  process.exitCode = 1;
}
