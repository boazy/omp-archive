import { homedir } from "node:os";
import { join } from "node:path";
import { mkdir, readFile, writeFile } from "node:fs/promises";

// OMP and the skills CLI both discover ~/.agents/skills/<name>/SKILL.md.
export async function installSkill(root = join(homedir(), ".agents", "skills")) {
  const dir = join(root, "omp-archive");
  const target = join(dir, "SKILL.md");
  const contents = await readFile(join(import.meta.dir, "../skills/omp-archive/SKILL.md"), "utf8");
  await mkdir(dir, { recursive: true });
  if (await Bun.file(target).exists()) {
    const existing = await readFile(target, "utf8");
    if (existing === contents) return target;
    if (!existing.includes("<!-- managed by omp-archive skill install -->")) {
      throw new Error(`Refusing to replace an unmanaged skill: ${target}`);
    }
  }
  await writeFile(target, contents);
  return target;
}
