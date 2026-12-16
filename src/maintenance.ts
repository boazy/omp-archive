import { statSync, existsSync } from "node:fs";
import { parseArgs } from "node:util";
import { z } from "zod";
import { compress } from "./compress";
import { loadSettings, paths } from "./config";
import type { Complete } from "./domain";
import { extract, type Knowledge } from "./extract";
import { openModel, type ModelClient } from "./models";
import { preserve, type SavedMessage } from "./preserve";
import { listSessions, readSession } from "./source";
import { Store } from "./store";

async function main() {
  const { positionals, values } = parseArgs({ args: process.argv.slice(2), allowPositionals: true, options: {
    "dry-run": { type: "boolean" }, "no-extract": { type: "boolean" },
    "older-than": { type: "string" }, project: { type: "string" }, session: { type: "string" },
  } });
  const [command] = z.tuple([z.enum(["scan", "archive", "maintain"])]).parse(positionals);
  const settings = await loadSettings();
  const dryRun = command === "scan" || !!values["dry-run"];
  const infer = settings.extraction.enabled && !values["no-extract"];
  const days = values["older-than"] === undefined ? settings.archiveAfterDays :
    parseInt(z.string().regex(/^\d{1,5}d?$/, "Expected days, e.g. 21d").parse(values["older-than"]), 10);
  if (command === "maintain" && (values.project || values.session)) {
    throw new Error("Maintenance compresses across projects. Use archive for a targeted import.");
  }
  if (command === "maintain") await compress(settings.compressAfterDays, dryRun);
  const before = Date.now() - days * 86_400_000;
  const sessions = (await listSessions()).filter(s => (!values.project || s.project === values.project) &&
    (values.session === undefined || values.session === s.id));
  if (values.session !== undefined && !sessions.length) throw new Error("No such OMP session");
  const { database } = paths();
  const store = dryRun && !existsSync(database) ? undefined : new Store(database, dryRun);
  let client: ModelClient | undefined;
  const complete: Complete | undefined = infer ? async (system, input) => {
    client ??= await openModel(settings.extraction);
    return client.complete(system, input);
  } : undefined;
  let failed = 0;
  try {
    for (const info of sessions) {
      if (info.modified > before || store?.current(info, infer)) continue;
      if (dryRun) {
        console.log(JSON.stringify({ session: info.id, project: info.project, title: info.title, modified: info.modified }));
        continue;
      }
      try {
        const snapshot = statSync(info.file);
        if (snapshot.mtimeMs > before) continue;
        const conversation = await readSession(info);
        if (!conversation.messages.length) continue;
        const saved: SavedMessage[] = [];
        for (const message of conversation.messages) saved.push(await preserve(message, settings, complete));
        const save = (knowledge?: Knowledge) => {
          const now = statSync(info.file);
          if (snapshot.size !== now.size || snapshot.mtimeMs !== now.mtimeMs || snapshot.ino !== now.ino) {
            throw new Error("Source changed while archiving");
          }
          store!.save(conversation, saved, knowledge);
        };
        let knowledge: Knowledge | undefined;
        if (complete) {
          try {
            knowledge = await extract(saved, settings.extraction.chunkBytes, complete);
          } catch (error) {
            // A subsequent run retries missing facts. Don't replace an existing extraction on failure.
            if (!store!.current(info, false)) save();
            throw error;
          }
        }
        save(knowledge);
        console.log(JSON.stringify({ session: info.id, messages: saved.length, extracted: infer }));
      } catch (error) {
        failed++;
        console.error(`${info.id}: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
  } finally {
    store?.close();
    await client?.close();
  }
  if (failed) throw new Error(`${failed} session(s) could not be fully archived. Originals were not deleted.`);
}

process.umask(0o077);
try { await main(); } catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
