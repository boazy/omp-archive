import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";

/** Daily wall-clock time for the scheduled maintenance run. */
export class DailyTime {
  private constructor(readonly hour: number, readonly minute: number) {}

  static readonly DEFAULT = new DailyTime(3, 0);

  static parse(text: string): DailyTime {
    const m = /^(\d{1,2}):(\d{2})$/.exec(text);
    const hour = m ? Number(m[1]) : NaN;
    const minute = m ? Number(m[2]) : NaN;
    if (!(hour <= 23 && minute <= 59)) throw new Error(`Invalid --time "${text}". Use a local time from 00:00 to 23:59, such as 04:30.`);
    return new DailyTime(hour, minute);
  }

  static of(hour: number, minute: number): DailyTime | undefined {
    return hour <= 23 && minute <= 59 ? new DailyTime(hour, minute) : undefined;
  }

  get hh(): string { return String(this.hour).padStart(2, "0"); }
  get mm(): string { return String(this.minute).padStart(2, "0"); }
  toString(): string { return `${this.hh}:${this.mm}`; }
}

export type Platform = "darwin" | "linux" | "win32";
export interface RunResult { code: number; stdout: string; stderr: string }
export type Runner = (argv: string[]) => Promise<RunResult>;

export interface JobContext {
  platform: Platform;
  home: string;
  env: Record<string, string | undefined>;
  uid: number;
  /** Absolute argv of the scheduled command. */
  command: string[];
  run: Runner;
  log: (line: string) => void;
}

interface JobState { installed: boolean; enabled: boolean; time?: DailyTime }

interface Scheduler {
  name: string;
  location: string;
  state(): Promise<JobState>;
  /** Writes/replaces the definition, keeping `prior.enabled`; new definitions are disabled. */
  write(time: DailyTime, prior: JobState): Promise<void>;
  enable(): Promise<void>;
  disable(): Promise<void>;
  remove(prior: JobState): Promise<void>;
  notes?: string[];
}

const LABEL = "dev.omp-archive.maintain";
const UNIT = "omp-archive-maintain";
const TASK = "omp-archive-maintain";
const ACTIONS = ["install", "enable", "disable", "uninstall", "edit", "status"] as const;
type Action = (typeof ACTIONS)[number];

/** Environment forwarded to the job. Only locations, never credentials. */
const FORWARDED_ENV = ["XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "PI_CODING_AGENT_DIR", "PI_CONFIG_DIR"];

export async function runJob(action: string, time: string | undefined): Promise<void> {
  const platform = process.platform;
  if (platform !== "darwin" && platform !== "linux" && platform !== "win32") throw new Error(`Scheduled jobs are not supported on ${platform}`);
  await manageJob(action, time, {
    platform,
    home: homedir(),
    env: process.env,
    uid: process.getuid?.() ?? -1,
    command: [process.execPath, join(import.meta.dir, "cli.ts"), "maintain"],
    run: spawnRunner,
    log: line => console.log(line),
  });
}

export async function manageJob(action: string, time: string | undefined, ctx: JobContext): Promise<void> {
  if (!(ACTIONS as readonly string[]).includes(action)) throw new Error(`Unknown job action "${action}"; expected one of: ${ACTIONS.join(", ")}`);
  const act = action as Action;
  if (time !== undefined && act !== "install" && act !== "edit") throw new Error("--time is only valid with install or edit");
  if (act === "edit" && time === undefined) throw new Error("edit requires --time HH:MM");
  const at = time === undefined ? DailyTime.DEFAULT : DailyTime.parse(time);

  const s = scheduler(ctx);
  const st = await s.state();
  const requireInstalled = () => {
    if (!st.installed) throw new Error("The maintenance job is not installed. Run 'omp-archive job install' first.");
  };
  switch (act) {
    case "install":
    case "edit":
      if (act === "edit") requireInstalled();
      await s.write(at, st);
      ctx.log(`${st.installed ? "Updated" : "Installed"} the daily maintenance job for ${at} local time.`);
      if (!st.enabled) ctx.log("The job is disabled. Run 'omp-archive job enable' to start the schedule.");
      return;
    case "enable":
      requireInstalled();
      if (!st.enabled) await s.enable();
      ctx.log(`Daily maintenance is enabled${st.time ? ` for ${st.time} local time` : ""}.`);
      return;
    case "disable":
      requireInstalled();
      if (st.enabled) await s.disable();
      ctx.log("Daily maintenance is disabled. Run 'omp-archive job enable' to resume.");
      return;
    case "uninstall":
      if (st.installed || st.enabled) await s.remove(st);
      ctx.log(st.installed ? "Removed the schedule. Your archive is unchanged." : "Job is not installed");
      return;
    case "status":
      ctx.log(`State: ${st.installed ? (st.enabled ? "enabled" : "disabled") : "not installed"}`);
      ctx.log(`Scheduler: ${s.name}`);
      if (!st.installed) {
        ctx.log("Run 'omp-archive job install' to create a daily schedule.");
        return;
      }
      ctx.log(`Schedule: ${st.time ? `daily at ${st.time}` : "unknown"}`);
      ctx.log(`Location: ${s.location}`);
      if (!st.enabled) ctx.log("Run 'omp-archive job enable' to start the schedule.");
      for (const note of s.notes ?? []) ctx.log(note);
      return;
  }
}

function scheduler(ctx: JobContext): Scheduler {
  switch (ctx.platform) {
    case "darwin": return launchd(ctx);
    case "linux": return systemd(ctx);
    case "win32": return taskScheduler(ctx);
  }
}

/** Environment for the job: PATH (with Bun's directory first) plus set location variables. */
export function jobEnv(ctx: Pick<JobContext, "env" | "command">): [string, string][] {
  const bunDir = dirname(ctx.command[0]!);
  const path = (ctx.env.PATH ?? "").split(delimiter).filter(Boolean);
  const out: [string, string][] = [["PATH", [bunDir, ...path.filter(p => p !== bunDir)].join(delimiter)]];
  for (const key of FORWARDED_ENV) {
    const value = ctx.env[key];
    if (value) out.push([key, value]);
  }
  for (const [key, value] of out) {
    // Control characters cannot be represented safely in every definition format.
    if (/[\0-\x1f\x7f]/.test(value)) throw new Error(`${key} contains control characters; cannot schedule it safely`);
  }
  return out;
}

function assertSafeArgs(argv: string[]): void {
  for (const a of argv) if (/[\0-\x1f\x7f]/.test(a)) throw new Error(`Command argument contains control characters: ${JSON.stringify(a)}`);
}

export function xmlEscape(s: string): string {
  return s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;" })[c]!);
}

// ---- macOS launchd ----

export function launchdPlist(ctx: Pick<JobContext, "env" | "command">, time: DailyTime): string {
  assertSafeArgs(ctx.command);
  const str = (s: string) => `<string>${xmlEscape(s)}</string>`;
  const env = jobEnv(ctx).map(([k, v]) => `\t\t<key>${xmlEscape(k)}</key>${str(v)}`).join("\n");
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>Label</key>${str(LABEL)}
\t<key>ProgramArguments</key>
\t<array>
${ctx.command.map(a => `\t\t${str(a)}`).join("\n")}
\t</array>
\t<key>EnvironmentVariables</key>
\t<dict>
${env}
\t</dict>
\t<key>StartCalendarInterval</key>
\t<dict>
\t\t<key>Hour</key><integer>${time.hour}</integer>
\t\t<key>Minute</key><integer>${time.minute}</integer>
\t</dict>
\t<key>ProcessType</key>${str("Background")}
\t<key>LowPriorityIO</key><true/>
</dict>
</plist>
`;
}

function launchd(ctx: JobContext): Scheduler {
  const file = join(ctx.home, "Library", "LaunchAgents", `${LABEL}.plist`);
  const domain = `gui/${ctx.uid}`;
  const service = `${domain}/${LABEL}`;
  return {
    name: "launchd",
    location: file,
    async state() {
      const installed = existsSync(file);
      const enabled = (await ctx.run(["launchctl", "print", service])).code === 0;
      if (!installed) return { installed, enabled };
      const text = await readFile(file, "utf8");
      const h = /<key>Hour<\/key>\s*<integer>(\d+)<\/integer>/.exec(text);
      const m = /<key>Minute<\/key>\s*<integer>(\d+)<\/integer>/.exec(text);
      return { installed, enabled, time: h && m ? DailyTime.of(Number(h[1]), Number(m[1])) : undefined };
    },
    async write(time, prior) {
      const plist = launchdPlist(ctx, time);
      await mkdir(dirname(file), { recursive: true });
      // Persistently disabled override keeps launchd from loading a new agent at login.
      if (!prior.installed) await must(ctx, ["launchctl", "disable", service]);
      await writeFile(file, plist);
      if (prior.enabled) {
        await must(ctx, ["launchctl", "bootout", service]);
        await must(ctx, ["launchctl", "bootstrap", domain, file]);
      }
    },
    async enable() {
      await must(ctx, ["launchctl", "enable", service]);
      await must(ctx, ["launchctl", "bootstrap", domain, file]);
    },
    async disable() {
      await must(ctx, ["launchctl", "bootout", service]);
      await must(ctx, ["launchctl", "disable", service]);
    },
    async remove(prior) {
      if (prior.enabled) await must(ctx, ["launchctl", "bootout", service]);
      await rm(file, { force: true });
    },
  };
}

// ---- Linux systemd user timer ----

/** Quotes a value for a systemd unit setting: C-style escapes, `%` specifiers, optional `$` expansion. */
export function systemdQuote(value: string, dollar: boolean): string {
  let s = value.replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/%/g, "%%");
  if (dollar) s = s.replace(/\$/g, "$$$$");
  return `"${s}"`;
}

export function systemdUnits(ctx: Pick<JobContext, "env" | "command">, time: DailyTime): { service: string; timer: string } {
  assertSafeArgs(ctx.command);
  const env = jobEnv(ctx).map(([k, v]) => `Environment=${systemdQuote(`${k}=${v}`, false)}`).join("\n");
  return {
    service: `[Unit]
Description=omp-archive maintenance

[Service]
Type=oneshot
${env}
ExecStart=${ctx.command.map(a => systemdQuote(a, true)).join(" ")}
`,
    timer: `[Unit]
Description=Daily omp-archive maintenance

[Timer]
OnCalendar=*-*-* ${time.hh}:${time.mm}:00
Persistent=true

[Install]
WantedBy=timers.target
`,
  };
}

function systemd(ctx: JobContext): Scheduler {
  const dir = join(ctx.env.XDG_CONFIG_HOME || join(ctx.home, ".config"), "systemd", "user");
  const serviceFile = join(dir, `${UNIT}.service`);
  const timerFile = join(dir, `${UNIT}.timer`);
  const timer = `${UNIT}.timer`;
  const sc = (...args: string[]) => must(ctx, ["systemctl", "--user", ...args]);
  return {
    name: "systemd user timer",
    location: timerFile,
    async state() {
      const installed = existsSync(timerFile);
      if (!installed) return { installed, enabled: false };
      const enabled = (await ctx.run(["systemctl", "--user", "is-enabled", timer])).stdout.trim() === "enabled";
      const m = /^OnCalendar=\*-\*-\* (\d{2}):(\d{2}):00$/m.exec(await readFile(timerFile, "utf8"));
      return { installed, enabled, time: m ? DailyTime.of(Number(m[1]), Number(m[2])) : undefined };
    },
    async write(time, prior) {
      const units = systemdUnits(ctx, time);
      await mkdir(dir, { recursive: true });
      await writeFile(serviceFile, units.service);
      await writeFile(timerFile, units.timer);
      await sc("daemon-reload");
      if (prior.enabled) await sc("restart", timer);
    },
    enable: () => sc("enable", "--now", timer).then(() => {}),
    disable: () => sc("disable", "--now", timer).then(() => {}),
    async remove(prior) {
      if (prior.enabled) await sc("disable", "--now", timer);
      await rm(timerFile, { force: true });
      await rm(serviceFile, { force: true });
      await sc("daemon-reload");
    },
  };
}

// ---- Windows Task Scheduler ----

/** Quotes one argument for CommandLineToArgvW / the MSVC runtime. */
export function windowsQuote(arg: string): string {
  if (arg !== "" && !/[\s"]/.test(arg)) return arg;
  return `"${arg.replace(/(\\*)"/g, '$1$1\\"').replace(/(\\+)$/, "$1$1")}"`;
}

export function taskXml(ctx: Pick<JobContext, "command">, time: DailyTime, enabled: boolean): string {
  assertSafeArgs(ctx.command);
  const [exe, ...args] = ctx.command;
  return `<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>omp-archive daily maintenance</Description></RegistrationInfo>
  <Triggers>
    <CalendarTrigger>
      <StartBoundary>2000-01-01T${time.hh}:${time.mm}:00</StartBoundary>
      <ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>
    </CalendarTrigger>
  </Triggers>
  <Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <Enabled>${enabled}</Enabled>
    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>${xmlEscape(exe!)}</Command>
      <Arguments>${xmlEscape(args.map(windowsQuote).join(" "))}</Arguments>
    </Exec>
  </Actions>
</Task>
`;
}

/** Reads enabled state and time from `schtasks /Query /XML` output (task-level <Enabled>, not the trigger's). */
export function parseTaskXml(xml: string): { enabled: boolean; time?: DailyTime } {
  const settings = /<Settings>([\s\S]*?)<\/Settings>/.exec(xml)?.[1] ?? "";
  const m = /<StartBoundary>[^<]*T(\d{2}):(\d{2})/.exec(xml);
  return {
    enabled: !/<Enabled>\s*false\s*<\/Enabled>/.test(settings),
    time: m ? DailyTime.of(Number(m[1]), Number(m[2])) : undefined,
  };
}

function taskScheduler(ctx: JobContext): Scheduler {
  const st = (...args: string[]) => must(ctx, ["schtasks", ...args]);
  return {
    name: "Task Scheduler",
    location: `\\${TASK}`,
    notes: ["Note: Task Scheduler runs the job with your saved user environment variables, not this shell's."],
    async state() {
      const q = await ctx.run(["schtasks", "/Query", "/TN", TASK, "/XML"]);
      if (q.code !== 0) return { installed: false, enabled: false };
      return { installed: true, ...parseTaskXml(q.stdout) };
    },
    async write(time, prior) {
      const xml = taskXml(ctx, time, prior.enabled);
      const dir = await mkdtemp(join(tmpdir(), "omp-archive-"));
      try {
        const file = join(dir, "task.xml");
        await writeFile(file, Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(xml, "utf16le")]));
        await st("/Create", "/TN", TASK, "/XML", file, "/F");
      } finally {
        await rm(dir, { recursive: true, force: true });
      }
    },
    enable: () => st("/Change", "/TN", TASK, "/ENABLE").then(() => {}),
    disable: () => st("/Change", "/TN", TASK, "/DISABLE").then(() => {}),
    remove: () => st("/Delete", "/TN", TASK, "/F").then(() => {}),
  };
}

// ---- process execution ----

async function must(ctx: JobContext, argv: string[]): Promise<RunResult> {
  const r = await ctx.run(argv);
  if (r.code !== 0) throw new Error(`${argv.slice(0, 3).join(" ")} failed (exit ${r.code}): ${(r.stderr || r.stdout).trim()}`);
  return r;
}

const spawnRunner: Runner = async argv => {
  let proc;
  try {
    proc = Bun.spawn(argv, { stdin: "ignore", stdout: "pipe", stderr: "pipe" });
  } catch (err) {
    throw new Error(`Cannot run ${argv[0]}: ${(err as Error).message}`);
  }
  const [stdout, stderr, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
  return { code, stdout, stderr };
};
