import { Database } from "bun:sqlite";
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, utimesSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const id = "019c625b-b900-7000-8000-000000000002";

async function sandbox(title: string, extra: Record<string, string> = {}) {
  const home = mkdtempSync(join(tmpdir(), "omp-archive-maint-"));
  const env = {
    PATH: process.env.PATH, HOME: home, USERPROFILE: home, XDG_CONFIG_HOME: join(home, "cfg"),
    XDG_DATA_HOME: join(home, "data"), XDG_CACHE_HOME: join(home, "cache"), PI_CODING_AGENT_DIR: join(home, "agent"), ...extra,
  };
  const timestamp = "2026-02-16T10:20:30.000Z";
  await Bun.write(join(home, "agent/sessions/--example--", `2026-02-16T10-20-30-000Z_${id}.jsonl`), [
    { type: "session", version: 3, id, timestamp, cwd: "/example", title },
    { type: "message", id: "01234567", timestamp, parentId: null, message: { role: "user", content: "Hi", timestamp: Date.parse(timestamp) } },
  ].map(row => JSON.stringify(row)).join("\n") + "\n");
  return {
    home,
    database: join(home, "data/omp-archive/archive.sqlite"),
    log: join(home, "data/omp-archive/maintenance.sqlite"),
    /** Runs `ompa` itself and parses its JSON output. */
    cli(...args: string[]) {
      const result = Bun.spawnSync([process.execPath, "--no-env-file", join(import.meta.dir, "../src/cli.ts"), ...args, "-j"], {
        env, cwd: home, stdout: "pipe", stderr: "pipe", timeout: 15000,
      });
      if (result.exitCode !== 0) throw new Error(result.stderr.toString());
      return JSON.parse(result.stdout.toString());
    },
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
  expect(scan.out).toContain("run 'ompa source import' with the same options");
  expect(box.run({ command: "import" }).code).toBe(0);
  const empty = box.run({ command: "scan", text: true });
  expect(empty.out).toContain("No sessions need archiving.\n1 session is already archived and unchanged.");
  expect(box.run({ command: "scan", text: true, olderThan: 30, project: "/elsewhere" }).out.trim()).toBe("No OMP sessions found in /elsewhere.");
}, 30000);

test("maintenance updates an enabled semantic index after archiving, and a failure there keeps the archived session", async () => {
  using box = await sandbox("Desk lamp", { OMPA_EMBED_WORKER: join(import.meta.dir, "fixtures/fake-worker.ts") });
  await Bun.write(join(box.home, "cfg/omp-archive/config.toml"), "[embedding]\nenabled = true\n");
  const preview = box.run({ command: "maintain", dryRun: true });
  expect(preview.code).toBe(0);
  // Bun may cache transpiled code there; ompa must not write anything.
  expect(existsSync(join(box.home, "cache/omp-archive"))).toBe(false);
  const first = box.run({ command: "maintain" });
  expect(first.code).toBe(0);
  const lines = first.out.trim().split("\n").map(line => JSON.parse(line));
  expect(lines[0]).toEqual({ session: id, messages: 1, extracted: false });
  expect(lines[1].embedding).toMatchObject({ generation: 1, documents: { facts: 0, sessions: 1 }, embedded: 1 });

  // A worker that dies at once, as a broken native runtime would.
  await Bun.write(join(box.home, "dying-worker.ts"), "process.exit(7);\n");
  using broken = await sandbox("Desk lamp", { OMPA_EMBED_WORKER: join(box.home, "dying-worker.ts") });
  await Bun.write(join(broken.home, "cfg/omp-archive/config.toml"), "[embedding]\nenabled = true\n");
  const failed = broken.run({ command: "maintain" });
  expect(failed.code).toBe(1);
  expect(failed.err).toContain("The semantic index was not updated");
  expect(failed.err).toContain("archive changes are saved");
  const db = new Database(broken.database, { readonly: true });
  expect(db.query("SELECT count(*) n FROM sessions").get()).toEqual({ n: 1 });
  db.close();
  const [run] = broken.cli("maintenance", "list");
  expect(run).toMatchObject({ status: "failed", archived: 1, embedded: null });
  expect(run.error).toContain("The semantic index was not updated");
}, 60000);

test("maintenance records each run and the sessions it archived; dry runs are not recorded", async () => {
  using box = await sandbox("A fixture");
  expect(box.cli("maintenance", "list")).toEqual([]);
  expect(box.cli("maintenance", "stats").runs.total).toBe(0);
  expect(box.run({ command: "maintain", dryRun: true }).code).toBe(0);
  expect(existsSync(box.log)).toBe(false);
  expect(box.run({ command: "maintain" }).code).toBe(0);
  expect(box.run({ command: "maintain" }).code).toBe(0);

  const runs = box.cli("maintenance", "list");
  expect(runs.map((r: { id: number; status: string; archived: number; messages: number }) => [r.id, r.status, r.archived, r.messages]))
    .toEqual([[2, "completed", 0, 0], [1, "completed", 1, 1]]);
  expect(runs[1]).toMatchObject({ archiveAfterDays: 0, compressAfterDays: 7, extract: false, error: null });
  expect(runs[1].finished).toBeGreaterThanOrEqual(runs[1].started);
  expect(box.cli("maintenance", "show", "1").sessions).toEqual([{ session: id, project: "/example", title: "A fixture", archive: "archived",
    messages: 1, error: null, compression: null }]);
  expect(box.cli("maintenance", "stats")).toMatchObject({ runs: { total: 2, completed: 2 }, archived: { sessions: 1, messages: 1 } });
  expect(box.cli("maintenance", "list", "--until", "yesterday")).toEqual([]);
  expect(() => box.cli("maintenance", "show", "3")).toThrow("No maintenance run 3");
  expect(() => box.cli("maintenance", "show", "x")).toThrow("Invalid run");
}, 60000);

test.skipIf(process.platform !== "darwin")("maintenance records what OMP's compression saved for each session", async () => {
  using box = await sandbox("A fixture");
  const transcript = join(box.home, "agent/sessions/--example--", `2026-02-16T10-20-30-000Z_${id}.jsonl`);
  const artifact = join(transcript.slice(0, -".jsonl".length), "artifact.log");
  await Bun.write(artifact, "a compressible line of session output\n".repeat(8192));
  const idle = new Date("2026-02-16T10:20:30.000Z");
  for (const file of [artifact, transcript]) utimesSync(file, idle, idle);
  expect(box.run({ command: "maintain" }).code).toBe(0);
  const run = box.cli("maintenance", "show", "1");
  expect(run.compressionSkipped).toBeNull();
  const [session] = run.sessions;
  expect(session).toMatchObject({ session: id, archive: "archived", compression: { files: 1 } });
  expect(session.compression.before).toBeGreaterThanOrEqual(8192 * 38);
  expect(session.compression.after).toBeLessThan(session.compression.before / 4);
  expect(Bun.file(artifact).size).toBe(8192 * 38);
}, 60000);

test("maintenance vacuums the archive only once its unused space passes both limits", async () => {
  using box = await sandbox("A fixture");
  expect(box.run({ command: "maintain" }).code).toBe(0);
  const db = new Database(box.database);
  db.exec(`CREATE TABLE filler(x); WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<200)
    INSERT INTO filler SELECT randomblob(4000) FROM n; DROP TABLE filler`);
  const free = db.query<{ n: number }, []>("SELECT freelist_count n FROM pragma_freelist_count").get()!.n;
  db.close();
  expect(free).toBeGreaterThan(100);
  // Under 8 MiB unused by default: nothing to do, and nothing printed.
  expect(box.run({ command: "maintain" }).out).toBe("");
  // Enough MiB, but not enough of the file.
  await Bun.write(join(box.home, "cfg/omp-archive/config.toml"), "[vacuum]\nminFreeMiB = 0.5\nminFreePercent = 99\n");
  expect(box.run({ command: "maintain" }).out).toBe("");
  await Bun.write(join(box.home, "cfg/omp-archive/config.toml"), "[vacuum]\nminFreeMiB = 0.5\nminFreePercent = 50\n");
  const preview = box.run({ command: "maintain", dryRun: true });
  expect(JSON.parse(preview.out).vacuum.freeBytes).toBeGreaterThan(512 * 1024);
  const vacuumed = box.run({ command: "maintain" });
  expect(vacuumed.code).toBe(0);
  const { before, after } = JSON.parse(vacuumed.out).vacuum;
  expect(after).toBeLessThan(before - 512 * 1024);
  expect(box.cli("maintenance", "list")[0].vacuum).toEqual({ before, after });
  expect(box.run({ command: "maintain", text: true }).out).not.toContain("Vacuumed");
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

test("scans and maintenance leave older and failed extractions to 'fact rebuild'; the source list names each state", async () => {
  using box = await sandbox("A fixture");
  const status = () => (JSON.parse(box.run({ command: "list" }).out) as { archive: string }[]).map(row => row.archive);
  const set = (sql: string) => { const db = new Database(box.database); db.run(sql); db.close(); };
  expect(box.run({ command: "import" }).code).toBe(0);
  expect(status()).toEqual(["messages only"]);
  expect(box.run({ command: "scan", extract: true, text: true }).out).toContain("1 session to archive:");

  for (const [sql, state, hint] of [
    ["UPDATE sessions SET extraction_status='complete',extraction_version=0", "older extraction", "'ompa fact rebuild --outdated'"],
    ["UPDATE sessions SET extraction_status='failed',extraction_error='example failure'", "failed", "'ompa fact rebuild --failed'"],
  ]) {
    set(sql);
    expect(status()).toEqual([state]);
    expect(box.run({ command: "list", text: true }).out).toContain(hint);
    expect(box.run({ command: "scan", extract: true, text: true }).out)
      .toContain("No sessions need archiving.\n1 session is already archived and unchanged.");
    const maintain = box.run({ command: "maintain", extract: true });
    expect(maintain.code).toBe(0);
    expect(maintain.out).toBe("");
  }
}, 60000);

test("an archive in an obsolete format is reported, never upgraded or replaced", async () => {
  using box = await sandbox("A fixture");
  mkdirSync(join(box.database, ".."), { recursive: true });
  const old = new Database(box.database, { create: true });
  old.exec("CREATE TABLE sessions(id TEXT PRIMARY KEY, title TEXT); INSERT INTO sessions VALUES('a','Old'); PRAGMA user_version=2");
  old.close();
  const before = readFileSync(box.database);
  for (const request of [{ command: "scan", text: true }, { command: "list" }, { command: "import" }, { command: "import", dryRun: true },
    { command: "maintain", text: true }]) {
    const result = box.run(request);
    expect(result.code).toBe(1);
    expect(result.err.trim().split("\n")).toHaveLength(1);
    expect(result.err).toContain("format 2");
  }
  expect(readFileSync(box.database).equals(before)).toBe(true);
  expect(readdirSync(join(box.database, "..")).sort()).toEqual(["archive.sqlite", "maintenance.sqlite"]);
  const [run] = box.cli("maintenance", "list");
  expect(run.status).toBe("failed");
  expect(run.error).toContain("format 2");
}, 60000);

test("invalid requests fail with one short message", async () => {
  using box = await sandbox("A fixture");
  for (const request of ["not json", JSON.stringify({ command: "maintain", project: "/x", dryRun: false, extract: false, text: true })]) {
    const result = box.run(request);
    expect(result.code).toBe(1);
    expect(result.out).toBe("");
    expect(result.err).not.toContain("    at ");
    expect(result.err.trim().split("\n").length).toBe(1);
  }
  const missing = box.run({ command: "import", session: "019c625b-b900-7000-8000-00000000ffff", text: true });
  expect(missing.err.trim()).toBe("No OMP session has the ID 019c625b-b900-7000-8000-00000000ffff.");
}, 30000);
