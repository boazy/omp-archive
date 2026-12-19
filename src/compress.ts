import { lstat } from "node:fs/promises";
import { runGcCommand, type CompressGcResult, type GcResult } from "@oh-my-pi/pi-coding-agent/cli/gc-cli";
import { compressCandidate } from "@oh-my-pi/pi-coding-agent/cli/gc-compress";
import { z } from "zod";
import type { SessionInfo } from "./domain";
import { errorMessage } from "./errors";
import type { SessionCompression } from "./maintenance-log";

const Request = z.strictObject({ days: z.int().min(0), dryRun: z.boolean(), progress: z.boolean() });
type Request = z.infer<typeof Request>;

export type Compression =
  | { supported: false; reason: string }
  | { supported: true; dryRun: boolean; result: CompressGcResult };

/**
 * Runs OMP's compress phase in a child process. OMP's `runGcCommand` always prints its report to stdout,
 * so the child's stdout carries only that JSON report and never reaches this process's stdout.
 * Selecting only the compress phase prevents OMP's general GC defaults (including cold archival).
 */
export async function compress(days: number, dryRun: boolean, progress: boolean): Promise<Compression> {
  if (!supported()) {
    return { supported: false, reason: "OMP compresses sessions only on macOS and Windows" };
  }
  const request: Request = { days, dryRun, progress };
  const child = Bun.spawn([process.execPath, "--no-env-file", import.meta.path, JSON.stringify(request)], {
    stdin: "ignore", stdout: "pipe", stderr: "inherit",
  });
  const [output, code] = await Promise.all([new Response(child.stdout).text(), child.exited]);
  let report: { error: string } | GcResult;
  try {
    report = JSON.parse(output);
  } catch {
    throw new Error(`OMP compression stopped with exit code ${code} and no report.`);
  }
  if ("error" in report) throw new Error(`OMP compression failed: ${report.error}`);
  const result = report.compress!;
  if (!result.supported) return { supported: false, reason: "the sessions folder's file system has no transparent compression" };
  if (result.errors.length) {
    const shown = result.errors.slice(0, 5).map(error => `  ${error}`);
    if (result.errors.length > shown.length) shown.push(`  and ${result.errors.length - shown.length} more`);
    throw new Error(`OMP compression reported ${count(result.errors.length, "error")}, so no sessions were archived:\n${shown.join("\n")}`);
  }
  return { supported: true, dryRun, result };
}

const supported = () => process.platform === "darwin" || process.platform === "win32";

/** Why a compression run changed nothing, when it was skipped. */
export function compressionSkipped(compression: Compression): string | undefined {
  return compression.supported ? compression.result.probeFailure : compression.reason;
}

/** A candidate file at selection. Compression keeps a file's size and mtime, so a change to either means it was rewritten. */
export type Measured = { info: SessionInfo; files: { path: string; allocated: number; bytes: number; mtimeNs: bigint }[] };
const ARTIFACTS = new Bun.Glob("**/*");

/**
 * Disk use of each session's files that compression may rewrite: the transcript and its artifacts,
 * selected as OMP selects them. OMP reports only totals, so measuring before and after a run is how
 * maintenance learns what each session gave back.
 */
export async function measureSessions(sessions: SessionInfo[]): Promise<Measured[]> {
  if (!supported()) return [];
  const measured: Measured[] = [];
  for (const info of sessions) {
    const paths = [info.file];
    const artifacts = info.file.replace(/\.jsonl(?:\.gz)?$/, "");
    try {
      for await (const name of ARTIFACTS.scan({ cwd: artifacts, dot: true, onlyFiles: true })) paths.push(`${artifacts}/${name}`);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    const files: Measured["files"] = [];
    for (const path of paths) {
      const candidate = await compressCandidate(path).catch(() => undefined);
      if (candidate) files.push({ path, allocated: candidate.allocated, bytes: candidate.bytes, mtimeNs: candidate.mtimeNs });
    }
    if (files.length) measured.push({ info, files });
  }
  return measured;
}

/**
 * Sessions whose measured files now take less disk space with the same content, with their use before
 * and after. A file that was truncated, rewritten or removed is not counted, even if it shrank.
 */
export async function compressedSince(measured: Measured[]): Promise<{ info: SessionInfo; compression: SessionCompression }[]> {
  const changed: { info: SessionInfo; compression: SessionCompression }[] = [];
  for (const { info, files } of measured) {
    const compression: SessionCompression = { files: 0, before: 0, after: 0 };
    for (const file of files) {
      const stat = await lstat(file.path, { bigint: true }).catch(() => undefined);
      if (!stat || Number(stat.size) !== file.bytes || stat.mtimeNs !== file.mtimeNs) continue;
      const allocated = Number(stat.blocks) * 512;
      if (allocated >= file.allocated) continue;
      compression.files++;
      compression.before += file.allocated;
      compression.after += allocated;
    }
    if (compression.files) changed.push({ info, compression });
  }
  return changed;
}

/** Human-readable lines that summarize a compression run. */
export function describeCompression(compression: Compression): string[] {
  if (!compression.supported) return [`Compression skipped: ${compression.reason}.`];
  const { dryRun, result } = compression;
  const lines: string[] = [];
  if (result.probeFailure !== undefined) lines.push(`Compression skipped: ${result.probeFailure}.`);
  else if (!result.wouldCompress) lines.push("No idle sessions need compression.");
  else if (dryRun) {
    lines.push(`Would compress ${count(result.wouldCompress, "file")} in ${count(result.sessions, "session")}`
      + ` (${bytes(result.allocatedBefore)} on disk).`);
  } else {
    lines.push(`Compressed ${count(result.compressed, "file")} in ${count(result.sessions, "session")}.`,
      `Disk use for these files went from ${bytes(result.allocatedBefore)} to ${bytes(result.allocatedAfter)}.`);
  }
  if (result.skippedLive) lines.push(`${count(result.skippedLive, "session")} still in use ${result.skippedLive === 1 ? "was" : "were"} not compressed.`);
  if (result.leftoverScratchDirs) {
    lines.push(`${dryRun ? "Found" : "Removed"} ${count(result.leftoverScratchDirs, "leftover scratch directory", "leftover scratch directories")}.`);
  }
  return lines;
}

function count(n: number, one: string, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}

function bytes(n: number) {
  const units = ["bytes", "KB", "MB", "GB", "TB"];
  let unit = 0;
  while (n >= 1024 && unit < units.length - 1) { n /= 1024; unit++; }
  return unit ? `${n.toFixed(1)} ${units[unit]}` : `${n} bytes`;
}

if (import.meta.main) {
  // Child process: stdout carries exactly one JSON report for the parent.
  try {
    const request = Request.parse(JSON.parse(process.argv[2] ?? ""));
    await runGcCommand({
      flags: { compress: true, compressAfterDays: request.days, apply: !request.dryRun, json: true },
      // OMP draws transient progress bars only when stderr is a terminal and erases them afterwards.
      progress: request.progress ? process.stderr : undefined,
    });
  } catch (error) {
    process.stdout.write(JSON.stringify({ error: errorMessage(error) }));
  }
}
