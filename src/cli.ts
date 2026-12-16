import { join } from "node:path";
import { parseArgs } from "node:util";
import { existsSync } from "node:fs";
import { z } from "zod";
import { paths, loadSettings } from "./config";
import { EntryId } from "./domain";
import { runJob } from "./job";
import { installSkill } from "./skill";
import { Store } from "./store";

const help = `omp-archive — index, search and maintain local OMP history

  config                                     Show resolved XDG paths and defaults
  scan [--older-than 21d]                    List eligible sessions without writes
  archive [--project DIR] [--session ID]     Index eligible sessions, never delete originals
  maintain                                   Compress idle sessions and run archive
  search [WORDS...] [--tag TAG]              Search the archive, or list recent sessions
  facts [--subject WORDS] [--session ID]     Show extracted claims with supporting IDs
  tree ID | show ID [--leaf ENTRY]           Inspect branches or read a conversation
  stats | verify                             Count records or check SQLite integrity
  skill install                              Install the bundled OMP search skill
  job install [--time HH:MM]                 Install disabled; daily at 03:00 by default
  job edit --time HH:MM                      Set the daily time, preserving enabled state
  job enable | disable | status | uninstall  Manage the user's native scheduler

scan and archive accept --project DIR and --session ID. archive and maintain accept
--dry-run, --older-than DAYS and --no-extract. Extraction sends conversation text to
the configured model (default @smol). --no-extract forbids all model calls.
search and facts accept --tag TAG, --project DIR and --limit N (default 20).
Query commands return JSON. Session IDs for archived data may be unique prefixes.`;

const str = { type: "string" } as const;
const print = (result: unknown) => console.log(JSON.stringify(result, null, 2));

async function main() {
  const [command, ...args] = process.argv.slice(2);
  if (!command || ["help", "--help", "-h"].includes(command) || args[0] === "--help") return console.log(help);
  // Keep SDK initialization out of read-only queries and native job/skill management.
  if (["scan", "archive", "maintain"].includes(command)) {
    const child = Bun.spawn([process.execPath, "--no-env-file", join(import.meta.dir, "maintenance.ts"), command, ...args], {
      stdout: "inherit", stderr: "inherit", stdin: "ignore",
    });
    process.exitCode = await child.exited;
    return;
  }
  if (command === "skill" && args.length === 1 && args[0] === "install") return console.log(await installSkill());
  if (command === "job") {
    const { values, positionals } = parseArgs({ args, allowPositionals: true, options: { time: str } });
    if (positionals.length !== 1) throw new Error("Expected one job action. See omp-archive --help");
    return runJob(positionals[0], values.time);
  }
  const locations = paths();
  if (command === "config" && !args.length) return print({ ...locations, settings: await loadSettings() });
  const query = command === "search" || command === "facts";
  const view = command === "show" || command === "tree";
  if (!query && !view && command !== "stats" && command !== "verify") throw new Error("Unknown command. See omp-archive --help");
  const options: Record<string, typeof str> = {};
  if (query) Object.assign(options, { project: str, tag: str, limit: str });
  if (command === "facts") Object.assign(options, { subject: str, session: str });
  if (view) options.leaf = str;
  const { values, positionals } = parseArgs({ args, allowPositionals: true, options });
  if (command !== "search" && positionals.length !== (view ? 1 : 0)) throw new Error("Invalid arguments. See omp-archive --help");
  if (!existsSync(locations.database)) throw new Error(`No archive at ${locations.database}. Run omp-archive scan first, then archive.`);
  const store = new Store(locations.database, true);
  try {
    if (view) return print(store.show(store.resolve(positionals[0]), command === "tree",
      values.leaf === undefined ? undefined : EntryId.parse(values.leaf)));
    if (command === "stats") return print(store.stats());
    if (command === "verify") return print(store.verify());
    const filters = { tag: values.tag, project: values.project, limit: z.coerce.number().int().positive().max(1000).parse(values.limit ?? 20) };
    if (command === "search") return print(store.search(positionals.join(" "), filters));
    return print(store.facts(values.subject ?? "", filters, values.session ? store.resolve(values.session) : undefined));
  } finally { store.close(); }
}

try { await main(); } catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
