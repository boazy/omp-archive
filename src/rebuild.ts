import type { Settings } from "./config";
import type { Complete } from "./domain";
import { errorMessage } from "./errors";
import { estimateExtraction, extract } from "./extract";
import type { ModelClient, Pricing } from "./models";
import type { RebuildSelection, Store } from "./store";

export interface RebuildOptions {
  dryRun: boolean;
  text: boolean;
  quiet: boolean;
}

/** Input cost in USD at the most expensive priced candidate, or undefined when any candidate has no known price. */
export function inputCost(tokens: number, pricing: readonly Pricing[]) {
  if (!pricing.length || pricing.some(p => !p.known)) return undefined;
  return tokens / 1e6 * Math.max(...pricing.map(p => p.input));
}

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/**
 * Re-extracts facts from archived messages, one session at a time. Each session is replaced in one
 * transaction after its extraction succeeds; a failure keeps that session's earlier facts, marks it
 * failed and moves on, so a later `--failed` run repeats only what failed.
 */
export async function rebuildFacts(store: Store, selection: RebuildSelection, settings: Settings, options: RebuildOptions,
  openClient: () => Promise<ModelClient>) {
  const targets = store.rebuildTargets(selection);
  const budget = settings.extraction.chunkBytes;
  const shortened = targets.reduce((sum, t) => sum + t.shortened, 0);
  const progress = (line: string) => { if (options.text && !options.quiet) console.error(line); };

  if (options.dryRun) {
    let requests = 0;
    let inputTokens = 0;
    for (const target of targets) {
      const estimate = estimateExtraction(store.archivedMessages(target.id), budget, target.title, store.previousFacts(target.id));
      requests += estimate.requests;
      inputTokens += estimate.inputTokens;
    }
    let pricing: Pricing[] = [];
    let unpriced: string | undefined;
    if (targets.length) {
      // Resolving the model chain reads OMP's catalog and credentials; it sends nothing to a model.
      try {
        const client = await openClient();
        pricing = client.pricing;
        await client.close();
      } catch (error) {
        unpriced = errorMessage(error);
      }
    }
    const cost = inputCost(inputTokens, pricing);
    const report = { sessions: targets.length, requests, inputTokens, shortenedMessages: shortened,
      models: pricing.map(p => p.model), estimatedInputCostUsd: cost ?? null };
    if (!options.text) return console.log(JSON.stringify(report));
    if (!targets.length) return console.log("No sessions match. Nothing would be rebuilt.");
    console.log([
      `Would rebuild facts for ${plural(targets.length, "session")} with ${plural(requests, "model request")}.`,
      `Estimated input: about ${plural(inputTokens, "token")}. Output tokens are not estimated.`,
      cost !== undefined ? `Estimated input cost: about $${cost.toFixed(4)} at the most expensive model in the chain (${pricing.map(p => p.model).join(", ")}).`
        : `Cost unknown: ${unpriced ?? "at least one model in the chain has no catalog price"}.`,
      ...shortened ? [`${plural(shortened, "message was", "messages were")} shortened at import; facts can only use the shortened text.`] : [],
      "Nothing was changed. Run the same command without --dry-run to rebuild.",
    ].join("\n"));
    return;
  }

  if (!targets.length) {
    if (options.text && !options.quiet) console.log("No sessions match. Nothing was rebuilt.");
    return;
  }
  let client: ModelClient | undefined;
  const complete: Complete = async (system, input, decode) => {
    client ??= await openClient();
    return client.complete(system, input, decode);
  };
  let failed = 0;
  try {
    for (const [index, target] of targets.entries()) {
      const label = `[${index + 1}/${targets.length}] ${target.slug}`;
      progress(`${label}: extracting…`);
      try {
        const knowledge = await extract(store.archivedMessages(target.id), budget, complete, target.title, store.previousFacts(target.id));
        const result = store.rebuild(target.id, knowledge);
        if (options.text) {
          if (!options.quiet) console.log(`Rebuilt ${target.slug}: ${plural(knowledge.facts.length, "fact")} (${result.kept} kept, ${result.added} new, ${result.retired} retired)`);
        } else console.log(JSON.stringify({ session: target.id, slug: target.slug, facts: knowledge.facts.length, ...result }));
      } catch (error) {
        failed++;
        const reason = `fact extraction failed: ${errorMessage(error)}`;
        store.markFailed(target.id, reason);
        console.error(`${label}: ${reason}`);
      }
    }
  } finally {
    await client?.close();
  }
  if (options.text && !options.quiet && shortened) {
    console.log(`${plural(shortened, "message was", "messages were")} shortened at import; facts can only use the shortened text.`);
  }
  if (failed) {
    throw new Error(`${plural(failed, "session")} could not be rebuilt and kept their earlier facts. Run 'ompa fact rebuild --failed' to retry only those.`);
  }
}
