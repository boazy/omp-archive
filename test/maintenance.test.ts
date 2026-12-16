import { expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const id = "019c625b-b900-7000-8000-000000000002";

async function sandbox(title: string) {
  const home = mkdtempSync(join(tmpdir(), "omp-archive-maint-"));
  const env = {
    PATH: process.env.PATH, HOME: home, USERPROFILE: home, XDG_CONFIG_HOME: join(home, "cfg"),
    XDG_DATA_HOME: join(home, "data"), PI_CODING_AGENT_DIR: join(home, "agent"),
  };
  const timestamp = "2026-02-16T10:20:30.000Z";
  await Bun.write(join(home, "agent/sessions/--example--", `2026-02-16T10-20-30-000Z_${id}.jsonl`), [
    { type: "session", version: 3, id, timestamp, cwd: "/example", title },
    { type: "message", id: "01234567", timestamp, parentId: null, message: { role: "user", content: "Hi", timestamp: Date.parse(timestamp) } },
  ].map(row => JSON.stringify(row)).join("\n") + "\n");
  return {
    run(request: Record<string, unknown> | string) {
      const payload = typeof request === "string" ? request
        : JSON.stringify({ dryRun: false, extract: false, text: false, olderThan: 0, ...request });
      const result = Bun.spawnSync([process.execPath, "--no-env-file", join(import.meta.dir, "../src/maintenance.ts"), payload], {
        env, cwd: home, stdout: "pipe", stderr: "pipe", timeout: 15000,
      });
      return { code: result.exitCode, out: result.stdout.toString(), err: result.stderr.toString() };
    },
    [Symbol.dispose]() { rmSync(home, { recursive: true, force: true }); },
  };
}

test("text scan strips terminal controls from titles and explains the empty state", async () => {
  using box = await sandbox("Evil\u001b[2J title\u202e\nsecond line");
  const scan = box.run({ command: "scan", text: true });
  expect(scan.code).toBe(0);
  expect(scan.out).toContain(id);
  expect(scan.out).toContain("[2J title?\n");
  expect(scan.out).not.toMatch(/[\u001b\u202e]/);
  expect(scan.out).toContain('run "omp-archive archive" with the same options');
  expect(box.run({ command: "archive" }).code).toBe(0);
  const empty = box.run({ command: "scan", text: true });
  expect(empty.out).toContain("No sessions need archiving.\n1 session is already archived and unchanged.");
  expect(box.run({ command: "scan", text: true, olderThan: 30, project: "/elsewhere" }).out.trim()).toBe("No OMP sessions found in /elsewhere.");
}, 30000);

test("machine maintain prints only archive JSON lines and nothing when unchanged", async () => {
  using box = await sandbox("A fixture");
  const first = box.run({ command: "maintain" });
  expect(first.code).toBe(0);
  expect(first.out.trim().split("\n").map(line => JSON.parse(line))).toEqual([{ session: id, messages: 1, extracted: false }]);
  const again = box.run({ command: "maintain" });
  expect(again.code).toBe(0);
  expect(again.out).toBe("");
}, 30000);

test("invalid requests fail with one short message", async () => {
  using box = await sandbox("A fixture");
  for (const request of ["not json", JSON.stringify({ command: "maintain", project: "/x", dryRun: false, extract: false, text: true })]) {
    const result = box.run(request);
    expect(result.code).toBe(1);
    expect(result.out).toBe("");
    expect(result.err).not.toContain("    at ");
    expect(result.err.trim().split("\n").length).toBe(1);
  }
  const missing = box.run({ command: "archive", session: "019c625b-b900-7000-8000-00000000ffff", text: true });
  expect(missing.err.trim()).toBe("No OMP session has the ID 019c625b-b900-7000-8000-00000000ffff.");
}, 30000);
