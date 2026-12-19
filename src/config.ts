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
export const fallbackPolicies = ["within-budget", "primary-only", "conservative"] as const;
export type FallbackPolicy = (typeof fallbackPolicies)[number];
const fallbackPolicy = z.enum(fallbackPolicies).default("within-budget");
/** How candidates are found, independently of how an engine evaluates them. */
export const retrievals = ["auto", "keyword", "semantic", "hybrid"] as const;
export type Retrieval = (typeof retrievals)[number];
export const embeddingModels = ["multilingual-e5-small"] as const;
export const weightVariants = ["int8", "fp32"] as const;
export const precisions = ["int8", "fp16", "fp32"] as const;
export type Precision = (typeof precisions)[number];
export const Settings = z.strictObject({
  maxMessageBytes: z.int().min(128).default(32 * 1024),
  archiveAfterDays: days.default(21),
  compressAfterDays: days.default(7),
  /** Maintenance vacuums the archive once its unused space passes both limits. */
  vacuum: z.strictObject({
    auto: z.boolean().default(true),
    minFreeMiB: z.number().min(0).max(100_000).default(8),
    minFreePercent: z.number().min(0).max(100).default(20),
  }).prefault({}),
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
    llm: z.strictObject({ model: Selector.default(Selector.parse("@smol")), fallbacks: z.array(Selector).default([]), fallbackPolicy }).prefault({}),
    judge: z.strictObject({
      model: Selector.default(Selector.parse("@judge")),
      fallbackPolicy,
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
    retrieval: z.enum(retrievals).default("auto"),
    semantic: z.strictObject({
      /** Nearest neighbours taken from the semantic index before fusion and evaluation. */
      candidateLimit: z.int().min(1).max(1000).default(100),
      /** Additional semantic-only candidates for automatic evaluation, not a limit on local retrieval. */
      evaluationLimit: z.int().min(1).max(1000).default(10),
      /** Overrides the model's calibrated floor for weak neighbours; 0 keeps every neighbour. */
      minSimilarity: z.number().min(0).max(1).optional(),
    }).prefault({}),
    hybrid: z.strictObject({
      keywordWeight: z.number().min(0).max(10).default(1),
      semanticWeight: z.number().min(0).max(10).default(1),
      rrfConstant: z.int().min(1).max(1000).default(60),
    }).prefault({}),
  }).prefault({}),
  /** Local semantic retrieval. Off until a model is installed and this is enabled. */
  embedding: z.strictObject({
    enabled: z.boolean().default(false),
    model: z.strictObject({
      name: z.enum(embeddingModels).default("multilingual-e5-small"),
      /** Model weight precision, separate from the stored vector precision. */
      quantization: z.enum(weightVariants).default("int8"),
      device: z.literal("cpu").default("cpu"),
    }).prefault({}),
    index: z.strictObject({
      /** Stored vector precision. Queries always use float32. */
      precision: z.enum(precisions).default("int8"),
      facts: z.boolean().default(true),
      sessions: z.boolean().default(true),
      /** Documents per worker request and per resumable checkpoint. */
      batchSize: z.int().min(1).max(64).default(16),
      syncOnMaintenance: z.boolean().default(true),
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
    /** History of maintenance runs. Deleting it loses only that history. */
    maintenance: join(xdg("XDG_DATA_HOME", ".local/share"), "maintenance.sqlite"),
    /** Disposable: deleting it only makes the next searches slower. Never back it up. */
    cache: join(xdg("XDG_CACHE_HOME", ".cache"), "search.sqlite"),
    /** Holds downloaded models and the derived semantic index. Both can be deleted and rebuilt. */
    cacheDir: xdg("XDG_CACHE_HOME", ".cache"),
  };
}

const template = `# omp-archive settings. Remove the leading # to change a value.
# Run 'ompa config validate' after editing and 'ompa config show' to see every value in effect.

# archiveAfterDays = 21
# compressAfterDays = 7
# maxMessageBytes = 32768

# Maintenance gives unused archive space back to the disk once it passes both limits.
# [vacuum]
# auto = true
# minFreeMiB = 8
# minFreePercent = 20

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
# retrieval = "auto"       # auto, keyword, semantic or hybrid

# [search.llm]
# model = "@smol"
# fallbackPolicy = "within-budget"  # within-budget, primary-only or conservative

# [search.judge]
# model = "@judge"
# fallbackPolicy = "within-budget"  # estimate the primary, check fallbacks as needed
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

# [search.semantic]
# candidateLimit = 100
# evaluationLimit = 10    # extra semantic candidates for the auto engine, except deep searches
# minSimilarity = 0.74     # default: the model's calibrated floor

# [search.hybrid]
# keywordWeight = 1.0
# semanticWeight = 1.0
# rrfConstant = 60

# Local semantic retrieval. Run 'ompa embedding model install' first.
# [embedding]
# enabled = false

# [embedding.model]
# name = "multilingual-e5-small"
# quantization = "int8"    # model weights: int8 or fp32
# device = "cpu"

# [embedding.index]
# precision = "int8"       # stored vectors: int8, fp16 or fp32
# facts = true
# sessions = true
# batchSize = 16
# syncOnMaintenance = true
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
