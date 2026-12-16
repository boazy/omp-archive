import { afterAll, beforeAll, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Match } from "../src/ask";
import { Settings } from "../src/config";
import type { EmbeddingStatusView } from "../src/display";
import type { RetrievalExplain } from "../src/semantic";
import type { SyncResult } from "../src/semantic-index";
import { EntryId, ModelId, SessionId, type Message } from "../src/domain";
import { preserve } from "../src/preserve";
import { Store } from "../src/store";

// The real CLI in a temporary home, with the fake worker standing in for the model. Nothing here
// downloads anything or touches the user's archive, settings or cache.
const home = mkdtempSync(join(tmpdir(), "ompa-embedding-cli-"));
const env: Record<string, string | undefined> = {
  PATH: process.env.PATH, HOME: home, USERPROFILE: home, XDG_CONFIG_HOME: join(home, "cfg"), XDG_DATA_HOME: join(home, "data"),
  XDG_CACHE_HOME: join(home, "cache"), PI_CODING_AGENT_DIR: join(home, "agent"),
  OMPA_EMBED_WORKER: join(import.meta.dir, "fixtures/fake-worker.ts"),
  // Any download attempt would fail loudly instead of reaching the network.
  OMPA_MODEL_BASE_URL: "http://127.0.0.1:9",
};
const config = join(home, "cfg/omp-archive/config.toml");
const enabled = "[embedding]\nenabled = true\n[search.semantic]\nminSimilarity = 0.0\n";

function run(...args: string[]) {
  const result = Bun.spawnSync([process.execPath, "--no-env-file", join(import.meta.dir, "../src/cli.ts"), ...args], {
    env, cwd: home, stdout: "pipe", stderr: "pipe", timeout: 20000,
  });
  return { code: result.exitCode, out: result.stdout.toString().trim(), err: result.stderr.toString().trim() };
}

function ok(...args: string[]) {
  const r = run(...args);
  if (r.code !== 0) throw new Error(`${args.join(" ")} failed: ${r.err}`);
  return r.out;
}

type Status = EmbeddingStatusView;
type Ask = { results: { fact: { subject: string }; match: Match }[]; explain: { retrieval: RetrievalExplain } };
type Explained = { results: { subject: string }[]; retrieval: RetrievalExplain };
/** Parsed JSON output. The shapes are this program's own output types. */
const json = <T>(...args: string[]): T => JSON.parse(ok(...args, "-j")) as T;

beforeAll(async () => {
  mkdirSync(join(home, "cfg/omp-archive"), { recursive: true });
  writeFileSync(config, enabled);
  const store = new Store(join(home, "data/omp-archive/archive.sqlite"));
  const at = (d: string) => new Date(`${d}T12:00:00`).getTime();
  const messages: Message[] = [
    { id: EntryId.parse("a1"), parent: null, role: "user", text: "Fabric or leather?", timestamp: at("2026-03-01") },
    { id: EntryId.parse("a2"), parent: EntryId.parse("a1"), role: "assistant", text: "Ordered the fabric one.", timestamp: at("2026-03-02") },
  ];
  store.save({ id: SessionId.parse("s-study"), project: "/work/home", title: "Study furniture", created: messages[0].timestamp,
    modified: messages[1].timestamp, file: "x.jsonl", messages }, await Promise.all(messages.map(m => preserve(m, Settings.parse({})))),
  { summary: "Choosing an armchair for the study", tags: ["furniture"], models: [ModelId.parse("example/small")], facts: [
    { kind: "user_action", status: "confirmed", subject: "Study armchair", content: "Purchased the blue fabric armchair.", sources: [EntryId.parse("a2")] },
    { kind: "finding", status: "confirmed", subject: "Backups", content: "Nightly backups run at two.", sources: [EntryId.parse("a1")] },
  ] });
  store.close();
});
afterAll(() => rmSync(home, { recursive: true, force: true }));

test("status, dry run, sync, semantic and hybrid search, verify, prune and clear work end to end", () => {
  const before = json<Status>("embedding", "status");
  expect(before.enabled).toBe(true);
  expect(before.index.generation).toBeNull();
  expect(before.next.join(" ")).toContain("embedding sync");

  const plan = json<SyncResult>("embedding", "sync", "--dry-run");
  expect(plan).toMatchObject({ dryRun: true, embed: 3, documents: { facts: 2, sessions: 1 } });
  expect(existsSync(join(home, "cache/omp-archive/embeddings"))).toBe(false);

  expect(ok("embedding", "sync", "--text")).toContain("Published generation 1");
  expect(ok("embedding", "sync", "--text")).toContain("up to date");
  const status = json<Status>("embedding", "status");
  expect(status.index.coverage).toEqual({ facts: { indexed: 2, total: 2 }, sessions: { indexed: 1, total: 1 } });
  expect(status.index.generation!.precision).toBe("int8");

  // No shared word: keyword search finds nothing, semantic search finds the purchase.
  expect(json<unknown[]>("fact", "search", "seat", "bought", "-R", "keyword")).toEqual([]);
  expect(json<{ subject: string }[]>("fact", "search", "seat", "bought", "-R", "semantic")[0].subject).toBe("Study armchair");
  const explained = json<Explained>("fact", "search", "chair", "bought", "--explain");
  expect(explained.retrieval).toMatchObject({ requested: "auto", used: "hybrid", coverage: { inScope: 2, indexed: 2 }, queryCache: "miss" });
  expect(explained.results[0].subject).toBe("Study armchair");
  expect(json<Explained>("fact", "search", "chair", "bought", "--explain").retrieval.queryCache).toBe("hit");
  expect(json<Explained>("fact", "search", "chair", "bought", "--explain", "--no-cache").retrieval.queryCache).toBe("off");
  expect(json<{ id: string }[]>("session", "search", "seating", "-R", "semantic")[0].id).toBe("s-study");

  const ask = json<Ask>("ask", "Which seat was bought?", "-e", "direct", "-R", "hybrid", "--explain");
  expect(ask.explain.retrieval.used).toBe("hybrid");
  expect(ask.results[0].fact.subject).toBe("Study armchair");
  expect(ask.results[0].match).toMatchObject({ keyword: null, semantic: 1 });
  // Filters still bound semantic results.
  expect(json<Ask>("ask", "Which seat was bought?", "-e", "direct", "-R", "semantic", "-k", "finding").results.map(r => r.fact.subject)).toEqual(["Backups"]);
  expect(ok("ask", "Which seat was bought?", "-e", "direct", "-R", "hybrid", "--explain", "--text")).toContain("Retrieval");

  // A worker crash after opening the index falls back only for automatic retrieval.
  for (const command of [["fact", "search"], ["session", "search"], ["ask", "-e", "direct"]]) {
    const terms = command[0] === "ask" ? ["CRASH-WORKER armchair"] : ["CRASH-WORKER", "armchair", "--any"];
    const automatic = json<{ results: unknown[]; retrieval?: RetrievalExplain; explain?: { retrieval: RetrievalExplain } }>(
      ...command, ...terms, "--explain", "--no-cache");
    const explanation = automatic.retrieval ?? automatic.explain!.retrieval;
    expect(explanation.used).toBe("keyword");
    expect(explanation.reason).toContain("stopped unexpectedly");
    expect(automatic.results).toHaveLength(1);
    for (const mode of ["semantic", "hybrid"]) expect(run(...command, ...terms, "-R", mode).code).toBe(1);
  }
  writeFileSync(config, enabled.replace("0.0", "0.99"));
  for (const engine of ["direct", "auto"]) {
    const miss = json<Ask>("ask", "unrelated", "-R", "semantic", "-e", engine, "--explain");
    expect(miss.explain.retrieval.semanticCandidates).toBe(0);
    expect(miss.results).toEqual([]);
  }
  expect(json<Ask>("ask", "unrelated", "-R", "semantic", "-e", "direct", "-D").results).toHaveLength(2);
  writeFileSync(config, enabled);

  const catalog = join(home, "cache/omp-archive/embeddings/index.sqlite");
  renameSync(catalog, `${catalog}.saved`);
  try {
    writeFileSync(catalog, "broken catalog".repeat(100));
    const fallback = json<Explained>("fact", "search", "armchair", "--explain");
    expect(fallback.retrieval.used).toBe("keyword");
    expect(fallback.results[0].subject).toBe("Study armchair");
    expect(run("fact", "search", "armchair", "-R", "hybrid").code).toBe(1);
    expect(run("embedding", "verify").code).toBe(1);
  } finally {
    renameSync(`${catalog}.saved`, catalog);
  }
  expect(ok("embedding", "verify")).toContain("intact");
  env.OMPA_TEST_FAIL_TEXT = "Nightly backups";
  try {
    const upgrade = run("embedding", "rebuild", "--precision", "fp16", "-j");
    expect(upgrade.code).toBe(1);
    expect(JSON.parse(upgrade.out)).toMatchObject({ failed: 1, generation: 1, error: expect.stringContaining("rebuild --precision fp16") });
    expect(json<Status>("embedding", "status").index.generation!.precision).toBe("int8");
  } finally {
    delete env.OMPA_TEST_FAIL_TEXT;
  }
  ok("embedding", "rebuild", "--precision", "fp16");
  expect(json<Status>("embedding", "status").index.generation!.precision).toBe("fp16");
  ok("embedding", "prune");
  expect(readdirSync(join(home, "cache/omp-archive/embeddings")).filter(f => f.endsWith(".vec"))).toEqual(["gen-000002.vec"]);
  // Losing a table leaves user_version untouched. Ordinary operations must fail closed, but clear must recover.
  const damaged = new Database(catalog);
  try { damaged.exec("DROP TABLE readers"); } finally { damaged.close(); }
  const broken = json<Status>("embedding", "status");
  expect(broken.index.problem).toContain("readers");
  expect(broken.next.join(" ")).not.toContain("embedding rebuild");
  expect(run("embedding", "verify").code).toBe(1);
  expect(run("embedding", "sync").err).toContain("embedding clear");
  expect(json<Explained>("fact", "search", "armchair", "--explain").retrieval.used).toBe("keyword");
  ok("embedding", "clear");
  expect(json<SyncResult>("embedding", "sync").generation).toBe(1);
  expect(json<{ subject: string }[]>("fact", "search", "seat", "bought", "-R", "semantic")[0].subject).toBe("Study armchair");
  expect(ok("embedding", "clear")).toContain("deleted");
  expect(json<Status>("embedding", "status").index.generation).toBeNull();
}, 60_000);

test("explicit semantic retrieval explains what is missing; auto falls back to keywords and says why", () => {
  writeFileSync(config, "");
  const off = run("fact", "search", "seat", "-R", "semantic");
  expect(off.code).toBe(1);
  expect(off.err).toContain("Semantic retrieval is off");
  const auto = json<Explained>("fact", "search", "armchair", "--explain");
  expect(auto.retrieval).toMatchObject({ used: "keyword", requested: "auto" });
  expect(auto.retrieval.reason).toContain("Semantic retrieval is off");
  expect(auto.results[0].subject).toBe("Study armchair");
  const sync = run("embedding", "sync");
  expect(sync.code).toBe(1);
  expect(sync.err).toContain("enabled = true");
  writeFileSync(config, enabled);
  const missing = run("ask", "Which seat?", "-e", "direct", "-R", "hybrid");
  expect(missing.code).toBe(1);
  expect(missing.err).toContain("embedding sync");
  // Messages stay lexical: there is no semantic option.
  expect(run("message", "search", "fabric", "-R", "semantic").code).not.toBe(0);
}, 30_000);

test("a document that cannot be embedded fails sync and rebuild in JSON, quiet and text output alike", async () => {
  writeFileSync(config, enabled);
  const store = new Store(join(home, "data/omp-archive/archive.sqlite"));
  const at = new Date("2026-04-01T12:00:00").getTime();
  const messages: Message[] = [{ id: EntryId.parse("b1"), parent: null, role: "assistant", text: "noted", timestamp: at }];
  store.save({ id: SessionId.parse("s-bad"), project: "/work/home", title: "Odd note", created: at, modified: at, file: "x.jsonl", messages },
    await Promise.all(messages.map(m => preserve(m, Settings.parse({})))),
    { summary: "Odd note", tags: [], models: [ModelId.parse("example/small")], facts: [
      { kind: "finding", status: "confirmed", subject: "Odd", content: "FAIL-ITEM in this text", sources: [EntryId.parse("b1")] },
    ] });
  store.close();
  const machine = run("embedding", "sync", "-j");
  expect(machine.code).toBe(1);
  const first = JSON.parse(machine.out) as SyncResult;
  expect(first.failed).toBe(1);
  const quiet = run("embedding", "sync", "-q", "--text");
  expect(quiet.code).toBe(1);
  expect(quiet.out).toBe("");
  const text = run("embedding", "sync", "--text");
  expect(text.code).toBe(1);
  expect(text.out).toContain("could not be embedded");
  // Retrying a persistent failure does not republish an unchanged generation.
  expect(text.out).toContain("up to date");
  expect(json<Status>("embedding", "status").index.generation!.id).toBe(first.generation!);
  expect(run("embedding", "rebuild", "-j").code).toBe(1);
  // The other documents are still published and searchable.
  expect(json<Status>("embedding", "status").index.coverage!.facts).toEqual({ indexed: 2, total: 3 });
}, 60_000);

test("a broken install record fails verification instead of looking uninstalled", () => {
  const { install } = json<{ install: { directory: string } }>("embedding", "model", "info");
  mkdirSync(install.directory, { recursive: true });
  const record = join(install.directory, "manifest-int8.json");
  writeFileSync(record, "broken");
  try {
    const verification = run("embedding", "verify");
    expect(verification.code).toBe(1);
    expect(verification.err).toContain("install record is damaged");
  } finally { rmSync(record); }
});

test("help lists the embedding commands and model management without loading anything", () => {
  const help = ok("embedding");
  for (const name of ["status", "sync", "rebuild", "verify", "prune", "clear", "model"]) expect(help).toContain(name);
  const model = ok("help", "embedding", "model");
  for (const name of ["list", "info", "install", "remove"]) expect(model).toContain(name);
  expect(ok("embedding", "model", "list")).toContain("multilingual-e5-small");
  expect(json<{ files: { file: string }[] }>("embedding", "model", "info").files.map(f => f.file)).toContain("onnx/model_quantized.onnx");
  expect(ok("fact", "search", "-h")).toContain("--retrieval");
  expect(ok("benchmark", "run", "-h")).toContain("--precision");
}, 30_000);
