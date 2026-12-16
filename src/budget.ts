import type { Settings } from "./config";
import type { ModelId } from "./domain";
import type { AttemptGate, Pricing } from "./models";

/**
 * Spending limits for model-assisted search. Known prices and unknown prices are limited separately:
 * USD for models with a catalog price, and a candidate count for models without one. A chain that mixes
 * both is held to both limits, so one unpriced fallback never switches off the USD limit.
 */

/** Raised by an attempt gate when the next provider request would exceed the approved spending. */
export class BudgetStop extends Error {
  override name = "BudgetStop";
}

/** What one provider attempt sends and may return, and how many candidates it evaluates. */
export interface AttemptSize {
  input: number;
  output: number;
  candidates: number;
}

/** What one search spent, for its explain report. */
export class Ledger {
  /** Provider requests admitted, fallbacks and retries included. */
  requests = 0;
  /** USD the finished requests reported; null until one reports a cost (a free model reports 0). */
  reported: number | null = null;
  /** Finished requests whose cost nobody reported: no known price, or a priced model returned no usage. */
  unreported = 0;
}

export type Confirm = (message: string) => Promise<boolean>;

const money = (usd: number) => `$${usd < 0.01 ? usd.toFixed(4) : usd.toFixed(2)}`;
/** Absorbs float rounding when the attempts add up to exactly the approved estimate. */
const EPSILON = 1e-9;

const usdOf = (size: AttemptSize, price: Pricing) => (size.input * price.input + size.output * price.output) / 1e6;
const isFree = (price: Pricing) => price.known && price.input === 0 && price.output === 0;

/** The attempt's cost at the most expensive model with a known price, or undefined when none has one. */
function worstUsd(size: AttemptSize, pricing: readonly Pricing[]) {
  let worst: number | undefined;
  for (const price of pricing) if (price.known) worst = Math.max(worst ?? 0, usdOf(size, price));
  return worst;
}

/**
 * Spending for one run: a single search, or every search that shares it, such as all cases and passes
 * of a benchmark. Approval raises the limits only to what was approved. Each provider attempt, fallbacks
 * and retries included, reserves its cost before it is sent, so concurrent attempts cannot all pass while
 * earlier ones are still unbilled. A finished attempt replaces its reservation with the reported cost, or
 * with its estimate when a priced model reported none.
 */
export class RunBudget {
  /** USD that requests to models with a known price may spend. */
  maxCostUsd: number;
  /** Candidates that may be sent to models without a known price, counted once per attempt. */
  maxUnpricedCandidates: number;
  spent = 0;
  reserved = 0;
  unpriced = 0;
  unpricedReserved = 0;

  constructor(search: Pick<Settings["search"], "maxCostUsd" | "maxUnpricedCandidates">, maxCostUsd = search.maxCostUsd) {
    this.maxCostUsd = maxCostUsd;
    this.maxUnpricedCandidates = search.maxUnpricedCandidates;
  }

  /**
   * Checks planned attempts, each sent once, against what is left of both limits, and asks `confirm`
   * when either would be exceeded. Returns the known-price estimate, or undefined when no model in the
   * chain has a known price. Throws when the user declines; nothing has been sent at that point.
   */
  async approve(pricing: readonly Pricing[], attempts: readonly AttemptSize[], confirm: Confirm): Promise<number | undefined> {
    const known = pricing.filter(p => p.known);
    const unknown = pricing.filter(p => !p.known);
    const total = attempts.reduce((sum, a) => ({ input: sum.input + a.input, output: sum.output + a.output, candidates: sum.candidates + a.candidates }),
      { input: 0, output: 0, candidates: 0 });
    const estimate = known.length ? attempts.reduce((sum, a) => sum + worstUsd(a, known)!, 0) : undefined;
    const units = unknown.length ? total.candidates : 0;
    const committed = this.spent + this.reserved;
    const counted = this.unpriced + this.unpricedReserved;
    const overCost = estimate !== undefined && estimate > 0 && committed + estimate > this.maxCostUsd + EPSILON;
    const overCount = units > 0 && counted + units > this.maxUnpricedCandidates;
    if (!overCost && !overCount) return estimate;
    const reasons: string[] = [];
    const remedies: string[] = [];
    if (overCost) {
      const priciest = known.reduce((a, b) => usdOf(total, b) > usdOf(total, a) ? b : a);
      reasons.push(`Estimated cost ${money(estimate)} for ${total.candidates} candidates with ${priciest.model} exceeds the ${money(this.maxCostUsd)} limit${
        committed > 0 ? `, of which ${money(committed)} is already committed` : ""}.`);
      remedies.push("raise the limit with --max-cost");
    }
    if (overCount) {
      reasons.push(`${unknown.map(p => p.model).join(", ")} ${unknown.length === 1 ? "has" : "have"} no known price, and ${total.candidates} candidates exceed search.maxUnpricedCandidates (${
        this.maxUnpricedCandidates}${counted > 0 ? `, ${counted} already used` : ""}).`);
      remedies.push("raise search.maxUnpricedCandidates");
    }
    const reason = reasons.join(" ");
    if (!await confirm(`${reason} Continue?`)) {
      throw new Error(`${reason} Nothing was sent. Narrow the scope, use --engine direct, or ${remedies.join(" and ")}.`);
    }
    if (overCost) this.maxCostUsd = committed + estimate;
    if (overCount) this.maxUnpricedCandidates = counted + units;
    return estimate;
  }

  /**
   * Admission for one evaluation's attempts. An attempt that names its model reserves at that model's
   * price; one that does not reserves the worst case on both limits. `release` frees what attempts that
   * never finished still hold, once the evaluation has settled.
   */
  gate(pricing: readonly Pricing[], size: AttemptSize, ledger: Ledger): AttemptGate & { release(): void } {
    const run = this;
    const prices = new Map(pricing.map(p => [p.model, p]));
    const worst = { usd: worstUsd(size, pricing) ?? 0, units: pricing.some(p => !p.known) ? size.candidates : 0 };
    // An attempt that names no model ran on one of the chain's, so it was free if they all are.
    const allFree = pricing.length > 0 && pricing.every(isFree);
    const held: { model: ModelId | undefined; usd: number; units: number }[] = [];
    const costOf = (price: Pricing | undefined) =>
      price === undefined ? worst : price.known ? { usd: usdOf(size, price), units: 0 } : { usd: 0, units: size.candidates };
    const settle = (model: ModelId | undefined) => {
      const index = held.findIndex(h => h.model === model);
      const [hold] = held.splice(Math.max(index, 0), 1);
      if (!hold) return;
      run.reserved -= hold.usd;
      run.unpricedReserved -= hold.units;
    };
    return {
      admit(model) {
        const { usd, units } = costOf(model === undefined ? undefined : prices.get(model));
        // A request that costs nothing never needs headroom.
        if (usd > 0 && run.spent + run.reserved + usd > run.maxCostUsd + EPSILON) {
          throw new BudgetStop(`The next model request would exceed the approved ${money(run.maxCostUsd)}.`);
        }
        if (units > 0 && run.unpriced + run.unpricedReserved + units > run.maxUnpricedCandidates) {
          throw new BudgetStop(`The next request to a model without a known price would exceed the approved ${run.maxUnpricedCandidates} candidates.`);
        }
        run.reserved += usd;
        run.unpricedReserved += units;
        held.push({ model, usd, units });
        ledger.requests++;
      },
      record(cost, model) {
        settle(model);
        const price = model === undefined ? undefined : prices.get(model);
        if (price && !price.known) run.unpriced += size.candidates;
        if (cost > 0 || (price ? isFree(price) : model === undefined && allFree)) {
          run.spent += cost;
          ledger.reported = (ledger.reported ?? 0) + cost;
        } else {
          // Nothing reported: a priced model keeps its estimate; an unnamed or unlisted one, the chain's worst case.
          const charge = costOf(price);
          run.spent += charge.usd;
          if (!price) run.unpriced += charge.units;
          ledger.unreported++;
        }
      },
      release() {
        while (held.length) settle(held[0].model);
      },
    };
  }
}
