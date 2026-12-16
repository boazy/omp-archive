import { homedir } from "node:os";
import { mkdirSync } from "node:fs";
import { dirname, isAbsolute, join } from "node:path";
import { z } from "zod";
import { Selector } from "./domain";
import { errorMessage } from "./errors";

const days = z.int().min(0).max(36500);
const distance = z.int().min(0).max(100);
const count = z.int().min(1).max(100_000);
export const contextIncludes = ["messages", "facts", "all"] as const;
export const engines = ["auto", "direct", "smol", "judge"] as const;
export type Engine = (typeof engines)[number];
export const Settings = z.strictObject({
  maxMessageBytes: z.int().min(128).default(32 * 1024),
  archiveAfterDays: days.default(21),
  compressAfterDays: days.default(7),
  extraction: z.strictObject({
    enabled: z.boolean().default(true),
    model: Selector.default(Selector.parse("@smol")),
    fallbacks: z.array(Selector).default([]),
    chunkBytes: z.int().min(1024).default(64 * 1024),
  }).prefault({}),
  search: z.strictObject({
    engine: z.enum(engines).default("auto"),
    /** Up to this many candidates are returned without a model. */
    directLimit: count.default(14),
    /** Up to this many candidates go to one grouped request, if they fit llmInputTokenLimit. */
    llmLimit: count.default(100),
    llmInputTokenLimit: z.int().min(1000).max(1_000_000).default(12000),
    /** Up to this many candidates are judged one by one; above it, the best-ranked ones are, unless --deep. */
    judgeLimit: count.default(500),
    /** A scope with at most this many facts is evaluated whole, as with --deep. 0 turns this off. */
    autoDeepLimit: z.int().min(0).max(100_000).default(500),
    maxCostUsd: z.number().min(0).max(1000).default(0.10),
    /** When a model's price is unknown, evaluating more candidates than this needs approval. */
    maxUnpricedCandidates: count.default(500),
    llm: z.strictObject({ model: Selector.default(Selector.parse("@smol")), fallbacks: z.array(Selector).default([]) }).prefault({}),
    judge: z.strictObject({
      model: Selector.default(Selector.parse("@judge")),
      concurrency: z.int().min(1).max(64).default(16),
    }).prefault({}),
    deep: z.strictObject({ batchSize: z.int().min(1).max(1000).default(50) }).prefault({}),
    context: z.strictObject({
      include: z.enum(contextIncludes).default("all"),
      before: distance.default(3),
      after: distance.default(4),
    }).prefault({}),
    cache: z.strictObject({
      enabled: z.boolean().default(true),
      maxAgeDays: z.int().min(1).max(36500).default(90),
      maxSizeMiB: z.int().min(1).max(100_000).default(256),
    }).prefault({}),
  }).prefault({}),
}).refine(s => s.extraction.chunkBytes > s.maxMessageBytes, {
  error: "extraction.chunkBytes must exceed maxMessageBytes",
}).refine(s => s.search.directLimit < s.search.llmLimit && s.search.llmLimit <= s.search.judgeLimit, {
  error: "search limits must satisfy directLimit < llmLimit <= judgeLimit",
}).refine(s => s.search.deep.batchSize <= s.search.llmLimit, {
  error: "search.deep.batchSize must not exceed search.llmLimit",
});
export type Settings = z.infer<typeof Settings>;

function xdg(name: string, fallback: string) {
  const value = process.env[name];
  return join(value && isAbsolute(value) ? value : join(homedir(), fallback), "omp-archive");
}

export function paths() {
  return {
    config: join(xdg("XDG_CONFIG_HOME", ".config"), "config.toml"),
    database: join(xdg("XDG_DATA_HOME", ".local/share"), "archive.sqlite"),
    /** Disposable: deleting it only makes the next searches slower. Never back it up. */
    cache: join(xdg("XDG_CACHE_HOME", ".cache"), "search.sqlite"),
  };
}

const template = `# omp-archive settings. Remove the leading # to change a value.
# Run 'ompa config validate' after editing and 'ompa config show' to see every value in effect.

# archiveAfterDays = 21
# compressAfterDays = 7
# maxMessageBytes = 32768

# [extraction]
# enabled = true
# model = "@smol"
# fallbacks = []

# [search]
# engine = "auto"          # auto, direct, smol or judge
# directLimit = 14
# llmLimit = 100
# llmInputTokenLimit = 12000
# judgeLimit = 500
# autoDeepLimit = 500
# maxCostUsd = 0.10
# maxUnpricedCandidates = 500

# [search.llm]
# model = "@smol"

# [search.judge]
# model = "@judge"
# concurrency = 16

# [search.deep]
# batchSize = 50

# [search.context]
# include = "all"
# before = 3
# after = 4

# [search.cache]
# enabled = true
# maxAgeDays = 90
# maxSizeMiB = 256
`;

/** Opens the configuration in $VISUAL or $EDITOR, creating a commented template first. */
export async function editSettings(file = paths().config) {
  const editor = process.env.VISUAL || process.env.EDITOR;
  if (!process.stdin.isTTY || !process.stdout.isTTY) throw new Error(`config edit needs a terminal. Edit ${file} directly instead.`);
  if (!editor) throw new Error(`Set VISUAL or EDITOR, or edit ${file} directly.`);
  if (!await Bun.file(file).exists()) {
    mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
    await Bun.write(file, template);
  }
  // The editor variable may hold arguments, such as "code --wait".
  const argv = process.platform === "win32" ? ["cmd", "/c", `${editor} "${file}"`] : ["/bin/sh", "-c", `${editor} "$1"`, "sh", file];
  const child = Bun.spawn(argv, { stdio: ["inherit", "inherit", "inherit"] });
  if (await child.exited !== 0) throw new Error(`${editor} exited with code ${child.exitCode}. ${file} was not checked.`);
  await loadSettings(file);
  return file;
}

export async function loadSettings(file = paths().config): Promise<Settings> {
  const source = Bun.file(file);
  if (!await source.exists()) return Settings.parse({});
  const contents = await source.text();
  try {
    return Settings.parse(Bun.TOML.parse(contents));
  } catch (error) {
    throw new Error(`Check ${file}:\n${errorMessage(error)}`, { cause: error });
  }
}
