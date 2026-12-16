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
  expect(edit).toContain("ompa job edit");
  expect(edit).toContain("--time");
  expect(box.run("skill", "install", "--help")).toContain("ompa skill install");
  expect(existsSync(join(box.home, ".agents"))).toBe(false);
  expect(box.run("session", "show", "-h")).toContain("--leaf");
  expect(box.run("help", "session", "show")).toBe(box.run("session", "show", "--help"));
  for (const name of ["session", "message", "fact", "source", "db", "config", "maintenance"]) {
    expect(box.run(name)).toBe(box.run("help", name));
  }
  expect(box.run("maintain", "-h")).toContain("maintenance run");
  expect(() => box.run("job", "edit")).toThrow("job edit --help");
  expect(() => box.run("job", "edit", "--time", "25:00")).toThrow("00:00");
  expect(() => box.run("help", "job", "unknown")).toThrow("job --help");
  expect(() => box.run("help", "session", "unknown")).toThrow("session --help");
  expect(() => box.run("search", "x")).toThrow("ompa --help");
});

test("invalid options point to the relevant help before opening the database", () => {
  using box = sandbox();
  expect(() => box.run("session", "list", "-l", "0")).toThrow("session list --help");
  expect(() => box.run("source", "import", "-d", "-2")).toThrow("source import --help");
  expect(() => box.run("maintain", "--project", "x")).toThrow("maintain --help");
  expect(() => box.run("maintenance", "run", "--project", "x")).toThrow("maintenance run --help");
  expect(() => box.run("session", "tree")).toThrow("session tree --help");
  expect(() => box.run("fact", "search")).toThrow("fact search --help");
  expect(() => box.run("message", "search", "-j", "--text", "x")).toThrow("message search --help");
  expect(() => box.run("message", "show", "no-session")).toThrow("ENTRY@SESSION");
  expect(() => box.run("source", "import", "-v", "-q")).toThrow("source import --help");
  expect(() => box.run("job", "status", "--time", "05:00")).toThrow("job status --help");
  expect(() => box.run("fact", "list", "-s", "abc")).toThrow("ompa source scan");
  expect(() => box.run("fact", "list", "-k", "guess")).toThrow("recommendation");
  expect(() => box.run("fact", "list", "--since", "2026-02-30")).toThrow("Invalid date");
});

test("XDG overrides and model chains work; malformed selectors are not ignored", async () => {
  using box = sandbox();
  const config = join(box.home, "cfg", "omp-archive", "config.toml");
  await Bun.write(config, `maxMessageBytes = 8192\n[extraction]\nmodel = "provider/cheap"\nfallbacks = ["@smol", "provider/backup"]`);
  expect(box.run("config", "path")).toBe(config);
  const parsed = JSON.parse(box.run("config", "show"));
  expect(parsed.database).toBe(join(box.home, "data", "omp-archive", "archive.sqlite"));
  expect(parsed.settings).toMatchObject({ maxMessageBytes: 8192, extraction: { model: "provider/cheap", fallbacks: ["@smol", "provider/backup"] } });
  expect(box.run("config", "validate")).toContain("is valid");
  writeFileSync(config, `[extraction]\nmodel = "not a selector"`);
  expect(() => box.run("config", "show")).toThrow("@role");
  expect(() => box.run("config", "validate")).toThrow("@role");
  expect(() => box.run("config", "edit")).toThrow("needs a terminal");
});

test("skill install is repeatable, reports status and never replaces or removes a user skill", () => {
  using box = sandbox();
  expect(JSON.parse(box.run("skill", "status")).state).toBe("missing");
  const target = box.run("skill", "install");
  expect(target).toBe(join(box.home, ".agents", "skills", "omp-archive", "SKILL.md"));
  expect(box.run("skill", "install")).toBe(target);
  expect(JSON.parse(box.run("skill", "status"))).toEqual({ path: target, state: "current" });
  writeFileSync(target, "<!-- managed by omp-archive skill install -->\nolder");
  expect(JSON.parse(box.run("skill", "status")).state).toBe("outdated");
  expect(box.run("skill", "uninstall")).toBe("Search skill removed.");
  expect(existsSync(target)).toBe(false);
  expect(box.run("skill", "uninstall")).toBe("The search skill is not installed.");
  box.run("skill", "install");
  writeFileSync(target, "my own skill");
  expect(() => box.run("skill", "install")).toThrow("unmanaged");
  expect(() => box.run("skill", "uninstall")).toThrow("unmanaged");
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
  expect(box.run("source", "scan", ...select)).toContain(id);
  expect(JSON.parse(box.run("source", "list", "-j"))).toMatchObject([{ session: id, archive: "missing" }]);
  expect(JSON.parse(box.run("source", "import", "-n", "-x", "-d", "0", "-s", id, "-p", "/example", "-j")).session).toBe(id);
  expect(box.run("source", "scan", "-d", "0", "-x", "-p", "/different")).toBe("");
  expect(existsSync(join(box.home, "data/omp-archive/archive.sqlite"))).toBe(false);
  box.run("source", "import", "-d", "0", "-x", "-s", id);
  expect(JSON.parse(box.run("source", "list"))).toMatchObject([{ session: id, archive: "messages only" }]);
  const hit = [{ id, entry: "01234567" }];
  expect(JSON.parse(box.run("message", "search", "windmill"))).toMatchObject(hit);
  expect(JSON.parse(box.run("message", "search", "-j", "-l", "1", "-p", "/example", "-r", "user", "windmill"))).toMatchObject(hit);
  expect(JSON.parse(box.run("message", "search", "-r", "assistant", "windmill"))).toEqual([]);
  expect(JSON.parse(box.run("message", "search", "-t", "absent", "windmill"))).toEqual([]);
  expect(JSON.parse(box.run("message", "search", "--", "--help"))).toEqual([]);
  expect(JSON.parse(box.run("session", "list"))).toMatchObject([{ id, title: "A fixture" }]);
  expect(JSON.parse(box.run("session", "search", "fixture"))).toMatchObject([{ id, slug: "fixture-notes", entry: null }]);
  expect(JSON.parse(box.run("session", "list", "--id", "fixture-*"))).toMatchObject([{ id }]);
  expect(JSON.parse(box.run("session", "list", "--id", "*-other"))).toEqual([]);
  expect(JSON.parse(box.run("message", "show", "01234567@fixture-notes")).text).toBe("Locate the windmill");
  expect(() => box.run("fact", "show", "zz")).toThrow("Fact not found");
  expect(() => box.run("fact", "show", "fixture-notes/none")).toThrow("Fact not found");
  expect(JSON.parse(box.run("fact", "list", "-s", "019c62", "-S", "windmill"))).toEqual([]);
  expect(JSON.parse(box.run("fact", "search", "windmill"))).toEqual([]);
  expect(JSON.parse(box.run("message", "search", "--any", "nothing", "windmill,mill", "--since", "2026-02-16", "--until", "2026-02-16"))).toMatchObject(hit);
  expect(JSON.parse(box.run("message", "search", "windmill", "--until", "2026-02-15"))).toEqual([]);
  expect(JSON.parse(box.run("session", "list", "--since", "2026-02-17"))).toEqual([]);
  expect(() => box.run("fact", "list", "--since", "2mo", "--until", "4mo")).toThrow("later than --until");
  expect(JSON.parse(box.run("context", "message:01234567@fixture-notes"))).toMatchObject({ anchors: ["01234567"], facts: [], relations: [] });
  expect(JSON.parse(box.run("context", "message:01234567@fixture-notes", "-i", "messages", "-b", "0", "-a", "0")).messages).toHaveLength(1);
  expect(() => box.run("context", "fact:1", "-b", "101")).toThrow("0 to 100");
  expect(JSON.parse(box.run("ask", "windmill", "-n", "-j"))).toMatchObject({ engine: "direct", results: [],
    explain: { dryRun: true, requests: 0, plan: { requests: 0, candidates: 0 } } });
  expect(box.run("ask", "windmill", "--dry-run", "--text")).toContain("Evaluation plan");
  expect(existsSync(join(box.home, ".cache/omp-archive/search.sqlite"))).toBe(false);
  expect(JSON.parse(box.run("ask", "Where is the windmill?"))).toMatchObject({ engine: "direct", candidates: 0, complete: true, results: [] });
  expect(JSON.parse(box.run("ask", "windmill", "-e", "direct", "--explain")).explain).toMatchObject({ engine: "direct", scopeFacts: 0 });
  expect(() => box.run("ask", "x", "-e", "nope")).toThrow("ask --help");
  expect(() => box.run("ask", "x", "--max-cost", "-1")).toThrow("ask --help");
  expect(JSON.parse(box.run("cache", "stats"))).toMatchObject({ entries: 0 });
  expect(box.run("cache", "clear")).toBe("Search cache deleted.");
  expect(box.run("cache", "clear")).toBe("The search cache is already empty.");
  expect(JSON.parse(box.run("db", "coverage", "--by", "month"))).toMatchObject({ sessions: 1, messages: 1, archiveAfterDays: 21,
    extraction: { none: 1 }, groups: [{ key: "2026-02", sessions: 1 }] });
  expect(JSON.parse(box.run("session", "show", "019c62", "--leaf", "01234567")).messages).toMatchObject([{ text: "Locate the windmill" }]);
  expect(JSON.parse(box.run("message", "show", `01234567@${id}`))).toMatchObject({ session: id, text: "Locate the windmill" });
  expect(box.run("message", "show", "01234567@019c62", "--text")).toContain("Locate the windmill");
  expect(box.run("session", "tree", id, "--text")).toContain("01234567");
  expect(box.run("session", "show", id, "--text")).toContain("Locate the windmill");
  expect(box.run("source", "import", ...select)).toBe("");
  expect(JSON.parse(box.run("db", "verify"))).toMatchObject({ sessions: 1, messages: 1, extracted: 0 });
  expect(readFileSync(path, "utf8")).toBe(original);
}, 20000);
