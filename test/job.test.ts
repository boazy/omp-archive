import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  DailyTime,
  type JobContext,
  manageJob,
  parseTaskXml,
  type Platform,
  type RunResult,
  systemdQuote,
  systemdUnits,
  taskXml,
  windowsQuote,
} from "../src/job.ts";

const ok = (stdout = ""): RunResult => ({ code: 0, stdout, stderr: "" });
const fail = (stderr = "not found"): RunResult => ({ code: 1, stdout: "", stderr });

let home: string;
beforeEach(async () => { home = await mkdtemp(join(tmpdir(), "omp-archive-job-")); });
afterEach(async () => { await rm(home, { recursive: true, force: true }); });

/** Context whose runner simulates the platform scheduler instead of touching real jobs. */
function fakeContext(platform: Platform, env: Record<string, string> = {}) {
  const calls: string[][] = [];
  const out: string[] = [];
  const sim = { loaded: false, enabled: false, task: undefined as string | undefined };
  const run = async (argv: string[]): Promise<RunResult> => {
    calls.push(argv);
    const [cmd, ...a] = argv;
    if (cmd === "launchctl") {
      if (a[0] === "print") return sim.loaded ? ok() : fail();
      if (a[0] === "bootstrap") { if (sim.loaded) return fail("already loaded"); sim.loaded = true; }
      if (a[0] === "bootout") { if (!sim.loaded) return fail("not loaded"); sim.loaded = false; }
      return ok();
    }
    if (cmd === "systemctl") {
      if (a[1] === "is-enabled") return sim.enabled ? ok("enabled\n") : { code: 1, stdout: "disabled\n", stderr: "" };
      if (a[1] === "enable") sim.enabled = true;
      if (a[1] === "disable") sim.enabled = false;
      return ok();
    }
    if (cmd === "schtasks") {
      if (a[0] === "/Query") return sim.task ? ok(sim.task) : fail();
      if (a[0] === "/Create") sim.task = new TextDecoder("utf-16le").decode(readFileSync(a[4]!).subarray(2));
      if (a[0] === "/Change") {
        if (!sim.task) return fail();
        sim.task = sim.task.replace(/(<Settings>[\s\S]*?<Enabled>)\w+/, `$1${a[3] === "/ENABLE"}`);
      }
      if (a[0] === "/Delete") sim.task = undefined;
      return ok();
    }
    throw new Error(`unexpected command ${argv.join(" ")}`);
  };
  const ctx: JobContext = {
    platform,
    home,
    env: { PATH: "/usr/bin:/bin", ...env },
    uid: 501,
    command: ["/opt/bun/bin/bun", "/repo/src/cli.ts", "maintain"],
    run,
    log: line => out.push(line),
  };
  return { ctx, calls, out, sim, job: (action: string, time?: string) => manageJob(action, time, ctx) };
}

describe("DailyTime", () => {
  test("accepts valid bounds and pads", () => {
    expect(String(DailyTime.parse("3:05"))).toBe("03:05");
    expect(String(DailyTime.parse("23:59"))).toBe("23:59");
    expect(String(DailyTime.parse("00:00"))).toBe("00:00");
  });
  test.each(["24:00", "12:60", "1200", " 03:00", "3:5", "-1:00", "03:00:00", ""])("rejects %p", t => {
    expect(() => DailyTime.parse(t)).toThrow("Invalid --time");
  });
});

describe("argument validation", () => {
  test("rejects --time outside install/edit, edit without time, unknown actions", async () => {
    const { job, calls } = fakeContext("darwin");
    await expect(job("enable", "04:00")).rejects.toThrow("--time is only valid");
    await expect(job("edit")).rejects.toThrow("edit requires --time");
    await expect(job("start")).rejects.toThrow("Unknown job action");
    await expect(job("install", "25:00")).rejects.toThrow("Invalid --time");
    expect(calls).toEqual([]);
  });
  test.each(["enable", "disable"])("%s requires an installed job", async action => {
    const { job } = fakeContext("linux");
    await expect(job(action)).rejects.toThrow("not installed");
  });
  test("edit requires an installed job and writes nothing", async () => {
    const { job } = fakeContext("darwin");
    await expect(job("edit", "04:00")).rejects.toThrow("not installed");
    expect(existsSync(join(home, "Library/LaunchAgents"))).toBe(false);
  });
});

describe("launchd lifecycle", () => {
  const plist = () => join(home, "Library/LaunchAgents/dev.omp-archive.maintain.plist");
  const mutations = (calls: string[][]) => calls.filter(c => c[1] !== "print").map(c => c.slice(1, 2).join(" "));

  test("status works before install and makes no changes", async () => {
    const { job, out, calls } = fakeContext("darwin");
    await job("status");
    expect(out).toContain("State: not installed");
    expect(mutations(calls)).toEqual([]);
  });

  test("install is disabled, idempotent, and edit preserves enabled state", async () => {
    const { job, calls, sim, out } = fakeContext("darwin", { XDG_CONFIG_HOME: "/x/cfg", OPENAI_API_KEY: "sk-secret" });
    await job("install");
    expect(sim.loaded).toBe(false);
    expect(mutations(calls)).toEqual(["disable"]);
    const text = readFileSync(plist(), "utf8");
    expect(text).toContain("<key>Hour</key><integer>3</integer>");
    expect(text).toContain("<key>XDG_CONFIG_HOME</key><string>/x/cfg</string>");
    expect(text).toContain("<string>/opt/bun/bin:/usr/bin:/bin</string>");
    expect(text).not.toContain("sk-secret");
    expect(text).not.toContain("RunAtLoad");

    calls.length = 0;
    await job("install");
    expect(mutations(calls)).toEqual([]);
    expect(sim.loaded).toBe(false);

    await job("enable");
    expect(sim.loaded).toBe(true);
    calls.length = 0;
    await job("enable");
    expect(mutations(calls)).toEqual([]);

    calls.length = 0;
    await job("edit", "4:30");
    expect(mutations(calls)).toEqual(["bootout", "bootstrap"]);
    expect(sim.loaded).toBe(true);
    out.length = 0;
    await job("status");
    expect(out).toContain("State: enabled");
    expect(out).toContain("Schedule: daily at 04:30");

    await job("disable");
    expect(sim.loaded).toBe(false);
    calls.length = 0;
    await job("edit", "05:00");
    expect(mutations(calls)).toEqual([]);
    expect(sim.loaded).toBe(false);

    await job("uninstall");
    expect(existsSync(plist())).toBe(false);
    await job("uninstall");
    expect(out.at(-1)).toBe("Job is not installed");
  });

  test("uninstall of an enabled job unloads it first", async () => {
    const { job, sim } = fakeContext("darwin");
    await job("install");
    await job("enable");
    await job("uninstall");
    expect(sim.loaded).toBe(false);
    expect(existsSync(plist())).toBe(false);
  });

  test("XML-escapes command and environment values", async () => {
    const { job, ctx } = fakeContext("darwin", { PI_CODING_AGENT_DIR: "/a&b/<c>" });
    ctx.command = ["/opt/bun/bin/bun", "/r&d/\"x\"/cli.ts", "maintain"];
    await job("install");
    const text = readFileSync(plist(), "utf8");
    expect(text).toContain("<string>/r&amp;d/&quot;x&quot;/cli.ts</string>");
    expect(text).toContain("<string>/a&amp;b/&lt;c&gt;</string>");
  });

  test("refuses control characters instead of writing a broken definition", async () => {
    const { job, ctx } = fakeContext("darwin", { XDG_DATA_HOME: "/a\nb" });
    await expect(job("install")).rejects.toThrow("control characters");
    expect(existsSync(plist())).toBe(false);
    ctx.env.XDG_DATA_HOME = undefined;
    ctx.command = ["/bun", "/a\tb", "maintain"];
    await expect(job("install")).rejects.toThrow("control characters");
  });
});

describe("systemd", () => {
  test("quotes specifiers, dollars, quotes and backslashes", () => {
    expect(systemdQuote('a b%c$d"e\\f', true)).toBe('"a b%%c$$d\\"e\\\\f"');
    expect(systemdQuote("$HOME%h", false)).toBe('"$HOME%%h"');
  });

  test("units contain quoted ExecStart, environment, and daily calendar", () => {
    const units = systemdUnits({ env: { PATH: "/usr/bin", XDG_STATE_HOME: "/s 100%" }, command: ["/b/bun", "/my repo/cli.ts", "maintain"] }, DailyTime.parse("7:05"));
    expect(units.service).toContain('ExecStart="/b/bun" "/my repo/cli.ts" "maintain"');
    expect(units.service).toContain('Environment="XDG_STATE_HOME=/s 100%%"');
    expect(units.service).toContain('Environment="PATH=/b:/usr/bin"');
    expect(units.timer).toContain("OnCalendar=*-*-* 07:05:00");
    expect(units.timer).toContain("Persistent=true");
  });

  test("lifecycle uses XDG_CONFIG_HOME and preserves enabled state on edit", async () => {
    const cfg = join(home, "cfg");
    const { job, calls, sim, out } = fakeContext("linux", { XDG_CONFIG_HOME: cfg });
    const timer = join(cfg, "systemd/user/omp-archive-maintain.timer");
    await job("install", "02:15");
    expect(existsSync(timer)).toBe(true);
    expect(sim.enabled).toBe(false);
    expect(calls.map(c => c.slice(2).join(" "))).toEqual(["daemon-reload"]);

    await job("enable");
    calls.length = 0;
    await job("edit", "06:00");
    expect(calls.map(c => c.slice(2).join(" "))).toEqual(["is-enabled omp-archive-maintain.timer", "daemon-reload", "restart omp-archive-maintain.timer"]);
    expect(sim.enabled).toBe(true);
    out.length = 0;
    await job("status");
    expect(out).toContain("Schedule: daily at 06:00");
    expect(out).toContain("State: enabled");

    await job("uninstall");
    expect(sim.enabled).toBe(false);
    expect(existsSync(timer)).toBe(false);
    expect(existsSync(join(cfg, "systemd/user/omp-archive-maintain.service"))).toBe(false);
  });
});

describe("Task Scheduler", () => {
  test.each([
    ["plain", "plain"],
    ["", '""'],
    ["C:\\Program Files\\x", '"C:\\Program Files\\x"'],
    ["C:\\dir with space\\", '"C:\\dir with space\\\\"'],
    ['say "hi"', '"say \\"hi\\""'],
    ['a\\"b', '"a\\\\\\"b"'],
  ])("windowsQuote(%p)", (input, expected) => {
    expect(windowsQuote(input)).toBe(expected);
  });

  test("XML separates command from escaped arguments", () => {
    const xml = taskXml({ command: ["C:\\bun\\bun.exe", "C:\\R&D dir\\cli.ts", "maintain"] }, DailyTime.parse("03:00"), false);
    expect(xml).toContain("<Command>C:\\bun\\bun.exe</Command>");
    expect(xml).toContain("<Arguments>&quot;C:\\R&amp;D dir\\cli.ts&quot; maintain</Arguments>");
  });

  test("enabled state comes from task settings, not the trigger", () => {
    const xml = "<Task><Triggers><CalendarTrigger><StartBoundary>2024-05-01T21:45:00+02:00</StartBoundary><Enabled>true</Enabled></CalendarTrigger></Triggers><Settings><Enabled>false</Enabled></Settings></Task>";
    expect(parseTaskXml(xml)).toEqual({ enabled: false, time: DailyTime.parse("21:45") });
    expect(parseTaskXml("<Task><Settings></Settings></Task>").enabled).toBe(true);
  });

  test("lifecycle registers disabled and edit preserves enabled state", async () => {
    const { job, sim, calls } = fakeContext("win32");
    await job("install");
    expect(parseTaskXml(sim.task!).enabled).toBe(false);
    expect(calls.find(c => c[1] === "/Create")).toEqual(["schtasks", "/Create", "/TN", "omp-archive-maintain", "/XML", expect.any(String), "/F"]);
    expect(existsSync(calls.find(c => c[1] === "/Create")![5]!)).toBe(false);

    await job("enable");
    await job("edit", "22:10");
    expect(parseTaskXml(sim.task!)).toEqual({ enabled: true, time: DailyTime.parse("22:10") });
    await job("disable");
    expect(parseTaskXml(sim.task!).enabled).toBe(false);
    await job("uninstall");
    expect(sim.task).toBeUndefined();
  });
});
