import { expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function sandbox() {
  const home = mkdtempSync(join(tmpdir(), "omp-archive-test-"));
  const env = {
    PATH: process.env.PATH, HOME: home, USERPROFILE: home, XDG_CONFIG_HOME: join(home, "cfg"),
    XDG_DATA_HOME: join(home, "data"), PI_CODING_AGENT_DIR: join(home, "agent"),
  };
  return {
    home,
    run(...args: string[]) {
      const result = Bun.spawnSync([process.execPath, "--no-env-file", join(import.meta.dir, "../src/cli.ts"), ...args], {
        env, cwd: home, stdout: "pipe", stderr: "pipe", timeout: 8000,
      });
      if (result.exitCode !== 0) throw new Error(result.stderr.toString());
      return result.stdout.toString().trim();
    },
    [Symbol.dispose]() { rmSync(home, { recursive: true, force: true }); },
  };
}

test("nested help opens the requested command without loading settings or scheduling a job", async () => {
  using box = sandbox();
  await Bun.write(join(box.home, "cfg/omp-archive/config.toml"), "bad = [");
  const group = box.run("job");
  expect(group).toContain("install");
  expect(group).toContain("disable");
  expect(group).not.toContain("--project");
  const edit = box.run("help", "job", "edit");
  expect(edit).toBe(box.run("job", "edit", "-h"));
  expect(edit).toBe(box.run("job", "help", "edit"));
  expect(edit).toContain("omp-archive job edit");
  expect(edit).toContain("-t, --time");
  expect(box.run("skill", "install", "--help")).toContain("omp-archive skill install");
  expect(existsSync(join(box.home, ".agents"))).toBe(false);
  expect(box.run("show", "-h")).toContain("--leaf");
  expect(() => box.run("job", "edit")).toThrow("job edit --help");
  expect(() => box.run("job", "edit", "-t", "25:00")).toThrow("00:00");
  expect(() => box.run("help", "job", "unknown")).toThrow("job --help");
});

test("invalid options point to the relevant help before opening the database", () => {
  using box = sandbox();
  expect(() => box.run("search", "-l", "0")).toThrow("search --help");
  expect(() => box.run("archive", "-d", "-2")).toThrow("archive --help");
  expect(() => box.run("maintain", "--project", "x")).toThrow("maintain --help");
  expect(() => box.run("tree")).toThrow("tree --help");
  expect(() => box.run("search", "-j", "--text")).toThrow("search --help");
  expect(() => box.run("job", "status", "--time", "05:00")).toThrow("job status --help");
  expect(() => box.run("facts", "-s", "abc")).toThrow("omp-archive scan");
});

test("XDG overrides and model chains work; malformed selectors are not ignored", async () => {
  using box = sandbox();
  const config = join(box.home, "cfg", "omp-archive", "config.toml");
  await Bun.write(config, `maxMessageBytes = 8192\n[extraction]\nmodel = "provider/cheap"\nfallbacks = ["@smol", "provider/backup"]`);
  const parsed = JSON.parse(box.run("config"));
  expect(parsed.database).toBe(join(box.home, "data", "omp-archive", "archive.sqlite"));
  expect(parsed.settings).toMatchObject({ maxMessageBytes: 8192, extraction: { model: "provider/cheap", fallbacks: ["@smol", "provider/backup"] } });
  writeFileSync(config, `[extraction]\nmodel = "not a selector"`);
  expect(() => box.run("config")).toThrow("@role");
});

test("skill install is repeatable and will not replace a user skill", () => {
  using box = sandbox();
  const target = box.run("skill", "install");
  expect(target).toBe(join(box.home, ".agents", "skills", "omp-archive", "SKILL.md"));
  expect(box.run("skill", "install")).toBe(target);
  writeFileSync(target, "my own skill");
  expect(() => box.run("skill", "install")).toThrow("unmanaged");
  expect(readFileSync(target, "utf8")).toBe("my own skill");
});

test("scan and no-model archive select isolated OMP sessions without altering sources", async () => {
  using box = sandbox();
  const id = "019c625b-b900-7000-8000-000000000001";
  const timestamp = "2026-02-16T10:20:30.000Z";
  const path = join(box.home, "agent/sessions/--example--", `2026-02-16T10-20-30-000Z_${id}.jsonl`);
  const original = [
    { type: "session", version: 3, id, timestamp, cwd: "/example", title: "A fixture" },
    { type: "message", id: "01234567", timestamp, parentId: null, message: { role: "user", content: "Locate the windmill", timestamp: Date.parse(timestamp) } },
  ].map(row => JSON.stringify(row)).join("\n") + "\n";
  await Bun.write(path, original);
  const select = ["--older-than", "0d", "--session", id, "--no-extract"];
  expect(box.run("scan", ...select)).toContain(id);
  expect(JSON.parse(box.run("archive", "-n", "-x", "-d", "0", "-s", id, "-p", "/example", "-j")).session).toBe(id);
  expect(box.run("scan", "-d", "0", "-x", "-p", "/different")).toBe("");
  expect(existsSync(join(box.home, "data/omp-archive/archive.sqlite"))).toBe(false);
  box.run("archive", "-d", "0", "-x", "-s", id);
  const hit = [{ id, entry: "01234567" }];
  expect(JSON.parse(box.run("search", "windmill"))).toMatchObject(hit);
  expect(JSON.parse(box.run("search", "-j", "-l", "1", "-p", "/example", "windmill"))).toMatchObject(hit);
  expect(JSON.parse(box.run("search", "-t", "absent"))).toEqual([]);
  expect(JSON.parse(box.run("search", "--", "--help"))).toEqual([]);
  expect(JSON.parse(box.run("search"))).toMatchObject([{ id, title: "A fixture" }]);
  expect(JSON.parse(box.run("facts", "-s", "019c62", "-S", "windmill"))).toEqual([]);
  expect(JSON.parse(box.run("show", "019c62", "-e", "01234567")).messages).toMatchObject([{ text: "Locate the windmill" }]);
  expect(box.run("tree", id, "--text")).toContain("01234567");
  expect(box.run("show", id, "--text")).toContain("Locate the windmill");
  expect(box.run("archive", ...select)).toBe("");
  expect(JSON.parse(box.run("verify"))).toMatchObject({ sessions: 1, messages: 1, extracted: 0 });
  expect(readFileSync(path, "utf8")).toBe(original);
}, 20000);
