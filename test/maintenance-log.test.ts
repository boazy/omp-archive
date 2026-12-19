import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, truncateSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { compressedSince, measureSessions } from "../src/compress";
import { SessionId, type SessionInfo } from "../src/domain";
import { MaintenanceLog, RunId } from "../src/maintenance-log";

const info = (n: number, file = `/sessions/${n}.jsonl`): SessionInfo =>
  ({ id: SessionId.parse(`session-${n}`), file, project: "/example", title: `Example ${n}`, created: 0, modified: 0 });
const day = (n: number) => Date.UTC(2026, 0, n);

test("a session archived and compressed in one run is one row; stats total runs in the date range", () => {
  const log = new MaintenanceLog(":memory:");
  const settings = { archiveAfterDays: 21, compressAfterDays: 7, extract: false };
  const first = log.start(settings, day(1));
  first.compressed(info(1), { files: 2, before: 8192, after: 2048 });
  first.archived(info(1), "archived", 5);
  first.archived(info(2), "failed", 0, "example failure");
  first.vacuumed(100_000, 40_000);
  first.finish(undefined, day(1) + 90_000);
  const second = log.start(settings, day(10));
  second.archived(info(3), "facts failed", 2, "fact extraction failed: example");
  second.finish("1 session was archived without new facts.", day(10) + 30_000);
  log.start(settings, day(20));

  const detail = log.run(RunId.of(1));
  expect(detail.status).toBe("completed");
  expect(detail.sessions).toEqual([
    { session: info(1).id, project: "/example", title: "Example 1", archive: "archived", messages: 5, error: null,
      compression: { files: 2, before: 8192, after: 2048 } },
    { session: info(2).id, project: "/example", title: "Example 2", archive: "failed", messages: 0, error: "example failure", compression: null },
  ]);
  expect(log.runs({ limit: 10 }).map(r => [r.id.value, r.status, r.archived, r.factsFailed])).toEqual([
    [3, "running", 0, 0], [2, "failed", 1, 1], [1, "completed", 1, 0]]);

  expect(log.stats({})).toMatchObject({
    runs: { total: 3, completed: 1, failed: 1, running: 1 }, lastCompleted: day(1), averageMs: 60_000,
    archived: { sessions: 2, messages: 7, failed: 1, factsFailed: 1 },
    compressed: { sessions: 1, files: 2, before: 8192, after: 2048 }, vacuum: { runs: 1, freed: 60_000 },
  });
  expect(log.stats({ since: day(5), until: day(15) })).toMatchObject({
    runs: { total: 1, completed: 0, failed: 1, running: 0 }, archived: { sessions: 1, messages: 2 }, compressed: { sessions: 0 },
  });
  expect(() => log.run(RunId.of(9))).toThrow("No maintenance run 9");
  log.close();
});

test.skipIf(process.platform !== "darwin" && process.platform !== "win32")(
  "per-session compression ignores files that were truncated, rewritten or left alone", async () => {
    const dir = mkdtempSync(join(tmpdir(), "omp-archive-compress-"));
    try {
      const transcript = join(dir, "a.jsonl");
      await Bun.write(transcript, "x".repeat(65536));
      await Bun.write(join(dir, "a/artifact.log"), "y".repeat(65536));
      await Bun.write(join(dir, "b.jsonl"), "{}\n");
      const measured = await measureSessions([info(1, transcript), info(2, join(dir, "b.jsonl"))]);
      // The small file is never a candidate, as in OMP.
      expect(measured.map(m => [m.info.id, m.files.length])).toEqual([[info(1).id, 2]]);
      expect(await compressedSince(measured)).toEqual([]);
      // Shrinking a live file by truncating or rewriting it is not compression.
      truncateSync(transcript, 0);
      await Bun.write(join(dir, "a/artifact.log"), "y");
      expect(await compressedSince(measured)).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
