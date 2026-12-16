import { homedir } from "node:os";
import { mkdirSync } from "node:fs";
import { dirname, isAbsolute, join } from "node:path";
import { z } from "zod";
import { Selector } from "./domain";
import { errorMessage } from "./errors";

const days = z.int().min(0).max(36500);
const distance = z.int().min(0).max(100);
export const contextIncludes = ["messages", "facts", "all"] as const;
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
    context: z.strictObject({
      include: z.enum(contextIncludes).default("all"),
      before: distance.default(3),
      after: distance.default(4),
    }).prefault({}),
  }).prefault({}),
}).refine(s => s.extraction.chunkBytes > s.maxMessageBytes, {
  error: "extraction.chunkBytes must exceed maxMessageBytes",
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

# [search.context]
# include = "all"
# before = 3
# after = 4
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
