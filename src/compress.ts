import { runGcCommand, collectGcErrors } from "@oh-my-pi/pi-coding-agent/cli/gc-cli";

// Selecting only the compress phase prevents OMP's general GC defaults (including cold archival).
export async function compress(days: number, dryRun: boolean) {
  if (process.platform !== "darwin" && process.platform !== "win32") return;
  const result = await runGcCommand({ flags: { compress: true, compressAfterDays: days, apply: !dryRun } });
  const errors = collectGcErrors(result);
  if (errors.length) throw new Error(errors.join("\n"));
}
