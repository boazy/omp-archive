import { homedir } from "node:os";
import { join } from "node:path";
import { mkdir, readFile, rm, rmdir, writeFile } from "node:fs/promises";

const MARKER = "<!-- managed by omp-archive skill install -->";
// OMP and the skills CLI both discover ~/.agents/skills/<name>/SKILL.md.
const defaultRoot = () => join(homedir(), ".agents", "skills");

export interface SkillStatus {
  path: string;
  state: "missing" | "current" | "outdated" | "unmanaged";
}

async function inspect(root: string) {
  const dir = join(root, "omp-archive");
  const path = join(dir, "SKILL.md");
  const bundled = await readFile(join(import.meta.dir, "../skills/omp-archive/SKILL.md"), "utf8");
  const existing = await Bun.file(path).exists() ? await readFile(path, "utf8") : undefined;
  const state: SkillStatus["state"] = existing === undefined ? "missing" : existing === bundled ? "current"
    : existing.includes(MARKER) ? "outdated" : "unmanaged";
  return { dir, path, bundled, state };
}

export async function skillStatus(root = defaultRoot()): Promise<SkillStatus> {
  const { path, state } = await inspect(root);
  return { path, state };
}

export async function installSkill(root = defaultRoot()) {
  const { dir, path, bundled, state } = await inspect(root);
  if (state === "unmanaged") throw new Error(`Refusing to replace an unmanaged skill: ${path}`);
  if (state !== "current") {
    await mkdir(dir, { recursive: true });
    await writeFile(path, bundled);
  }
  return path;
}

/** Removes the managed skill. Returns false when nothing was installed. */
export async function uninstallSkill(root = defaultRoot()) {
  const { dir, path, state } = await inspect(root);
  if (state === "unmanaged") throw new Error(`Refusing to remove an unmanaged skill: ${path}`);
  if (state === "missing") return false;
  await rm(path);
  // Keep the directory when it holds other files.
  await rmdir(dir).catch(error => { if (error?.code !== "ENOTEMPTY") throw error; });
  return true;
}
