import { existsSync } from "node:fs";
import { join } from "node:path";
import { type Command, InvalidArgumentError, Option, type OptionValues } from "@commander-js/extra-typings";
import { loadSettings, paths } from "./config";
import { renderQuery, type QueryCommand, type QueryResults } from "./display";
import { EntryId, SessionId } from "./domain";
import { errorMessage } from "./errors";
import { examples, program, runCli } from "./help";
import { DailyTime, runJob } from "./job";
import { installSkill } from "./skill";
import { Store } from "./store";

type Output = { json?: boolean; text?: boolean };

function outputOptions<A extends unknown[], O extends OptionValues>(cmd: Command<A, O>, stream = false) {
  return cmd
    .addOption(new Option("-j, --json", stream ? "Write one JSON record per session" : "Print JSON for scripts").conflicts("text"))
    .option("--text", "Keep the terminal layout when piping output");
}

function print<C extends QueryCommand>(view: C, result: QueryResults[C], options: Output) {
  const text = options.text || (!options.json && process.stdout.isTTY);
  console.log(text ? renderQuery(view, result, process.stdout.columns || 80) : JSON.stringify(result, null, 2));
}

function query<C extends QueryCommand>(view: C, options: Output, read: (store: Store) => QueryResults[C]) {
  const { database } = paths();
  if (!existsSync(database)) {
    throw new Error(`No archive found at ${database}.\nRun 'omp-archive scan' to preview sessions, then 'omp-archive archive --no-extract' to save them locally.`);
  }
  const store = new Store(database, true);
  try { print(view, read(store), options); } finally { store.close(); }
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

function limit(value: string) {
  if (!/^\d+$/.test(value) || Number(value) < 1 || Number(value) > 1000) {
    throw new InvalidArgumentError("Choose a whole number from 1 to 1000.");
  }
  return Number(value);
}

type Operation = "scan" | "archive" | "maintain";
interface RunOptions extends Output {
  project?: string;
  session?: SessionId;
  olderThan?: number;
  dryRun?: boolean;
  extract?: boolean;
}

// Only the worker loads the OMP SDK. Help and local queries never need a model.
async function runWorker(command: Operation, options: RunOptions) {
  const payload = JSON.stringify({
    command, olderThan: options.olderThan, project: options.project, session: options.session,
    dryRun: command === "scan" || !!options.dryRun, extract: options.extract !== false,
    text: !!options.text || (!options.json && !!process.stdout.isTTY),
  });
  const child = Bun.spawn([process.execPath, "--no-env-file", join(import.meta.dir, "maintenance.ts"), payload], {
    stdout: "inherit", stderr: "inherit", stdin: "ignore",
  });
  process.exitCode = await child.exited;
}

const project = () => new Option("-p, --project <dir>", "Match this exact project path").argParser(nonempty);
const age = () => new Option("-d, --older-than <days>", "Minimum days since last activity. Use 0 for any age.").argParser(days);
const noModel = () => new Option("-x, --no-extract", "Skip model calls and save messages only");
const preview = () => new Option("-n, --dry-run", "Preview changes without writing or calling a model");

program.commandsGroup("Archive sessions:");
function selectSessions(name: "scan" | "archive") {
  return program.command(name)
    .addOption(age()).addOption(project())
    .option("-s, --session <id>", "Select one OMP session by its full ID", value => SessionId.parse(nonempty(value)));
}

outputOptions(selectSessions("scan")
  .summary("Preview sessions ready to archive")
  .description("List new or changed sessions without saving them or calling a model. The default wait is 21 days unless you change it in the configuration.")
  .option("-x, --no-extract", "Skip sessions that only need fact extraction"), true)
  .addHelpText("after", examples("scan", "scan -d 7 -p \"$PWD\""))
  .action(options => runWorker("scan", options));

outputOptions(selectSessions("archive")
  .summary("Save conversations and extract facts")
  .description("Save sessions after 21 days of inactivity by default. OMP keeps the originals. The configured model receives message text to summarize it and extract facts. Use -x to keep the text local.")
  .addOption(preview()).addOption(noModel()), true)
  .addHelpText("after", examples("archive -n -d 7", "archive -x -p \"$PWD\""))
  .action(options => runWorker("archive", options));

outputOptions(program.command("maintain")
  .summary("Compress idle sessions and update the archive")
  .description("Run maintenance across all projects. By default, OMP compresses sessions after 7 days on APFS or NTFS. Archiving starts after 21 days and sends text to the configured model unless you use -x. Originals stay in OMP.")
  .option("-d, --older-than <days>", "Change the archive age for this run, not the compression age", days)
  .addOption(preview()).addOption(noModel()), true)
  .addHelpText("after", examples("maintain -n", "maintain --no-extract"))
  .action(options => runWorker("maintain", options));

program.commandsGroup("Find and read:");
function filtered(name: "search" | "facts") {
  return program.command(name).addOption(project())
    .option("-t, --tag <tag>", "Match a session tag", nonempty)
    .option("-l, --limit <count>", "Show up to this many results", limit, 20);
}

outputOptions(filtered("search")
  .summary("Find saved messages or list recent sessions")
  .description("Find messages and summaries that contain every search term. Leave out the terms to list the most recently active sessions first.")
  .argument("[words...]", "Words to match. Use -- before a term starting with a dash."))
  .addHelpText("after", examples("search -l 5", "search migration -t sqlite", "search -- --dry-run"))
  .action((words, options) => query("search", options, store => store.search(words.join(" "), options)));

outputOptions(filtered("facts")
  .summary("Find extracted facts and their sources")
  .description("List extracted facts with the IDs of the messages that support them. Only assistant messages can support a decision.")
  .option("-S, --subject <text>", "Find subjects containing this text", nonempty)
  .option("-s, --session <id>", "Limit results to one archived session or a unique ID prefix", nonempty))
  .addHelpText("after", examples("facts -S storage", "facts -s 019c62 -l 5"))
  .action(options => query("facts", options, store => store.facts(options.subject ?? "", options,
    options.session ? store.resolve(options.session) : undefined)));

for (const view of ["tree", "show"] as const) {
  const tree = view === "tree";
  outputOptions(program.command(view)
    .summary(tree ? "Browse branches and find message IDs" : "Read a conversation or one branch")
    .description(tree ? "View the branches of a saved session. Use a message ID with 'show -e' to read the conversation up to that point."
      : "Read the saved messages in a session. Use 'tree' to find a message ID and -e to follow just that branch.")
    .argument("<session>", "Session ID or unique prefix from 'search'", nonempty)
    .option("-e, --leaf <entry>", "Show only the path from the first message to this ID", value => EntryId.parse(nonempty(value))))
    .addHelpText("after", examples(`${view} 019c62`, `${view} 019c62 -e 01234567`))
    .action((id, options) => query(view, options, store => store.show(store.resolve(id), tree, options.leaf)));
}

program.commandsGroup("Manage:");
for (const view of ["stats", "verify"] as const) {
  outputOptions(program.command(view)
    .summary(view === "stats" ? "Count sessions, messages, tags and facts" : "Check the archive for database errors")
    .description(view === "stats" ? "Count saved messages, facts and tags. See how many sessions have summaries."
      : "Check the SQLite database and its references without changing the archive. A failed check returns a nonzero exit code."))
    .addHelpText("after", examples(view, `${view} -j`))
    .action(options => query(view, options, store => store[view]()));
}

outputOptions(program.command("config")
  .summary("Show settings and file locations")
  .description("Show the settings in effect and where to edit them. If config.toml is missing, the built-in defaults apply."))
  .addHelpText("after", examples("config", "config -j"))
  .action(async options => print("config", { ...paths(), settings: await loadSettings() }, options));

const job = program.command("job").usage("<command> [options]")
  .summary("Schedule daily maintenance")
  .description("Schedule 'omp-archive maintain' for your user account. Install the job first, then enable it when you are ready. Times are local.")
  .addHelpText("after", examples("job install -t 04:30", "job enable", "job status"));

job.command("install")
  .summary("Create a daily job, initially disabled")
  .description("Create a disabled job or update an existing one. Reinstalling keeps its enabled state. Use 'job enable' to start the schedule.")
  .option("-t, --time <HH:MM>", "Daily start time in 24-hour format", DailyTime.DEFAULT.toString())
  .addHelpText("after", examples("job install", "job install -t 04:30"))
  .action(options => runJob("install", options.time));

job.command("edit").usage("-t <HH:MM>")
  .summary("Change the daily start time")
  .description("Change the time without enabling or disabling the job.")
  .requiredOption("-t, --time <HH:MM>", "New local start time in 24-hour format")
  .addHelpText("after", examples("job edit -t 23:00"))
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

const skill = program.command("skill").usage("<command>")
  .summary("Set up archive search in OMP")
  .description("Give OMP instructions for searching saved conversations and tracing facts to their sources.")
  .addHelpText("after", examples("skill install"));

skill.command("install")
  .summary("Install or update the search skill")
  .description("Copy the bundled skill to ~/.agents/skills/omp-archive. This does not archive sessions or install a scheduled job.")
  .addHelpText("after", examples("skill install"))
  .action(async () => {
    const file = await installSkill();
    console.log(process.stdout.isTTY ? `Search skill installed at ${file}` : file);
  });

try { await runCli(process.argv.slice(2)); } catch (error) {
  console.error(`error: ${errorMessage(error)}`);
  process.exitCode = 1;
}
