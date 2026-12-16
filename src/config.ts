import { homedir } from "node:os";
import { isAbsolute, join } from "node:path";
import { z } from "zod";
import { Selector } from "./domain";
import { errorMessage } from "./errors";

const days = z.int().min(0).max(36500);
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
