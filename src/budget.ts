import type { FallbackPolicy, Settings } from "./config";
import type { ModelId } from "./domain";
import type { AttemptGate, Pricing } from "./models";

/**
 * Spending limits for model-assisted search. Known prices and unknown prices are limited separately:
 * USD for models with a catalog price, and a candidate count for models without one. A chain that mixes
 * both is held to both limits, so one unpriced fallback never switches off the USD limit.
 */

/** Which limit refused a request, and by how much. USD for `cost`, candidates for `unpriced`. */
export type BudgetShortfall =
  | { limit: "cost" | "unpriced"; model: ModelId | undefined; candidates: number; required: number; remaining: number }
  /** The request named a model outside the chain the budget was given, so its price cannot be checked. */
  | { limit: "unlisted"; model: ModelId; candidates: number };

/** The user declined a proposed increase, or a noninteractive run could not approve one. */
export class ApprovalDeclined extends Error {}

/** Raised by an attempt gate when the next provider request would exceed the approved spending. */
export class BudgetStop extends Error {
  override name = "BudgetStop";

  constructor(message: string, readonly shortfall: BudgetShortfall) {
    super(message);
  }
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
const plural = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;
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

/** What planned attempts are expected to spend on each limit, and which models that assumes. */
interface Plan {
  /** USD at the models with a known price, or undefined when the basis has none. */
  usd: number | undefined;
  /** Candidates counted against the unpriced limit. */
  units: number;
  candidates: number;
  /** The model the USD estimate is priced at. */
  priced: Pricing | undefined;
  /** The models without a known price that the count assumes. */
  unpriced: readonly Pricing[];
}

function totalSize(attempts: readonly AttemptSize[]): AttemptSize {
  const total = { input: 0, output: 0, candidates: 0 };
  for (const attempt of attempts) {
    total.input += attempt.input;
    total.output += attempt.output;
    total.candidates += attempt.candidates;
  }
  return total;
}

/**
 * The primary model, first in attempt order, is the expected basis. `conservative` instead assumes every
 * attempt may fall back to any model in the chain: the most expensive known price, plus the unpriced
 * count whenever any model lacks a price.
 */
function plan(pricing: readonly Pricing[], attempts: readonly AttemptSize[], policy: FallbackPolicy): Plan {
  const total = totalSize(attempts);
  if (policy !== "conservative") {
    const primary = pricing[0];
    if (!primary) return { usd: undefined, units: 0, candidates: total.candidates, priced: undefined, unpriced: [] };
    return primary.known
      ? { usd: usdOf(total, primary), units: 0, candidates: total.candidates, priced: primary, unpriced: [] }
      : { usd: undefined, units: total.candidates, candidates: total.candidates, priced: undefined, unpriced: [primary] };
  }
  const known = pricing.filter(p => p.known);
  const unpriced = pricing.filter(p => !p.known);
  return {
    usd: known.length ? attempts.reduce((sum, a) => sum + worstUsd(a, known)!, 0) : undefined,
    units: unpriced.length ? total.candidates : 0,
    candidates: total.candidates,
    priced: known.length ? known.reduce((a, b) => usdOf(total, b) > usdOf(total, a) ? b : a) : undefined,
    unpriced,
  };
}

/**
 * Spending for one run: a single search, or every search that shares it, such as all cases and passes
 * of a benchmark. Approval raises the limits only to what was approved. Each provider attempt, fallbacks
 * and retries included, reserves its cost before it is sent, so concurrent attempts cannot all pass while
 * earlier ones are still unbilled. A finished attempt replaces its reservation with the reported cost, or
 * with its estimate when a priced model reported none.
 */
export class RunBudget {
  #maxCostUsd: number;
  #maxUnpricedCandidates: number;
  #spent = 0;
  #reserved = 0;
  #unpriced = 0;
  #unpricedReserved = 0;

  constructor(search: Pick<Settings["search"], "maxCostUsd" | "maxUnpricedCandidates">, maxCostUsd = search.maxCostUsd) {
    this.#maxCostUsd = maxCostUsd;
    this.#maxUnpricedCandidates = search.maxUnpricedCandidates;
  }

  /** USD that requests to models with a known price may spend. */
  get maxCostUsd() { return this.#maxCostUsd; }
  /** Candidates that may be sent to models without a known price, counted once per attempt. */
  get maxUnpricedCandidates() { return this.#maxUnpricedCandidates; }
  /** USD finished requests cost: reported, or estimated when a priced model reported none. */
  get spent() { return this.#spent; }
  /** USD held by admitted requests that have not finished. */
  get reserved() { return this.#reserved; }
  /** Candidates finished requests sent to models without a known price. */
  get unpriced() { return this.#unpriced; }
  /** Candidates held by admitted requests to models without a known price that have not finished. */
  get unpricedReserved() { return this.#unpricedReserved; }

  /** Dry runs and interactive approval must agree, including reservations in shared budgets. */
  preview(pricing: readonly Pricing[], attempts: readonly AttemptSize[], policy: FallbackPolicy) {
    const estimate = plan(pricing, attempts, policy);
    const committed = this.#spent + this.#reserved;
    const counted = this.#unpriced + this.#unpricedReserved;
    const overCost = estimate.usd !== undefined && estimate.usd > 0 && committed + estimate.usd > this.#maxCostUsd + EPSILON;
    const overCount = estimate.units > 0 && counted + estimate.units > this.#maxUnpricedCandidates;
    return { ...estimate, committed, counted, overCost, overCount };
  }

  /**
   * Checks planned attempts, each sent once, against what is left of both limits, and asks `confirm`
   * when either would be exceeded. `within-budget` and `primary-only` expect the primary model, first in
   * `pricing`; `conservative` assumes the most expensive fallback. A single model with a subset of the
   * attempts asks for that model alone, such as a fallback the gate refused. Returns the USD estimate,
   * or undefined when its basis has no known price. Throws when the user declines; nothing has been sent
   * at that point.
   */
  async approve(pricing: readonly Pricing[], attempts: readonly AttemptSize[], confirm: Confirm, policy: FallbackPolicy = "within-budget"): Promise<number | undefined> {
    const { usd, units, candidates, priced, unpriced, committed, counted, overCost, overCount } = this.preview(pricing, attempts, policy);
    if (!overCost && !overCount) return usd;
    const conservative = policy === "conservative";
    const chain = pricing.length > 1 ? `, the first of ${pricing.length} models in the chain` : "";
    const reasons: string[] = [];
    const remedies: string[] = [];
    if (overCost) {
      const basis = conservative
        ? `Worst-case cost ${money(usd!)} for ${plural(candidates, "candidate")}, if every request falls back to ${priced!.model}, the most expensive of ${pricing.length} models in the chain,`
        : `Expected cost ${money(usd!)} for ${plural(candidates, "candidate")} with ${priced!.model}${chain && `${chain},`}`;
      reasons.push(`${basis} exceeds the ${money(this.#maxCostUsd)} limit: ${money(Math.max(0, this.#maxCostUsd - committed))} remains${
        committed > 0 ? `, ${money(committed)} already committed` : ""}.`);
      remedies.push("raise the limit with --max-cost");
    }
    if (overCount) {
      const basis = conservative
        ? `${unpriced.map(p => p.model).join(", ")} ${unpriced.length === 1 ? "has" : "have"} no known price, and if every request falls back to ${unpriced.length === 1 ? "it" : "one of them"}, ${plural(candidates, "candidate")}`
        : `${unpriced[0].model}${chain && `${chain},`} has no known price, and ${plural(candidates, "candidate")}`;
      reasons.push(`${basis} exceed search.maxUnpricedCandidates (${this.#maxUnpricedCandidates}): ${Math.max(0, this.#maxUnpricedCandidates - counted)} remain${
        counted > 0 ? `, ${counted} already used` : ""}.`);
      remedies.push("raise search.maxUnpricedCandidates");
    }
    if (policy === "within-budget" && pricing.length > 1) reasons.push("Fallback models are used only while they fit the approved limits.");
    const reason = reasons.join(" ");
    if (!await confirm(`${reason} Continue?`)) {
      throw new ApprovalDeclined(`${reason} Nothing was sent. Narrow the scope, use --engine direct, or ${remedies.join(" and ")}.`);
    }
    if (overCost) this.#maxCostUsd = committed + usd!;
    if (overCount) this.#maxUnpricedCandidates = counted + units;
    return usd;
  }

  /** Hold the primary estimate for queued evaluations so early fallbacks cannot crowd them out.
   * Each evaluation exchanges its share of this hold for an actual request reservation at dispatch. */
  reserveQueue(primary: Pricing, attempts: readonly AttemptSize[]) {
    const total = totalSize(attempts);
    if (primary.known) this.#reserved += usdOf(total, primary);
    else this.#unpricedReserved += total.candidates;
    return (size: AttemptSize) => {
      if (primary.known) this.#reserved -= usdOf(size, primary);
      else this.#unpricedReserved -= size.candidates;
    };
  }

  /**
   * Admission for one evaluation's attempts. An attempt that names its model reserves at that model's
   * price; one that does not reserves the worst case on both limits. A named model outside `pricing` is
   * refused, since its price cannot be checked. `release` frees what attempts that never finished still
   * hold, once the evaluation has settled.
   */
  gate(pricing: readonly Pricing[], size: AttemptSize, ledger: Ledger): AttemptGate & { release(): void } {
    const run = this;
    const prices = new Map(pricing.map(p => [p.model, p]));
    const worst = { usd: worstUsd(size, pricing) ?? 0, units: pricing.some(p => !p.known) ? size.candidates : 0 };
    // An attempt that names no model ran on one of the chain's, so it was free if they all are.
    const allFree = pricing.length > 0 && pricing.every(isFree);
    const held: { model: ModelId | undefined; usd: number; units: number }[] = [];
    // A model outside the chain has no price to trust, so it is charged on both limits.
    const costOf = (model: ModelId | undefined, price: Pricing | undefined) =>
      price ? price.known ? { usd: usdOf(size, price), units: 0 } : { usd: 0, units: size.candidates }
        : model === undefined ? worst : { usd: worst.usd, units: size.candidates };
    const settle = (model: ModelId | undefined) => {
      const index = held.findIndex(h => h.model === model);
      const [hold] = held.splice(Math.max(index, 0), 1);
      if (!hold) return;
      run.#reserved -= hold.usd;
      run.#unpricedReserved -= hold.units;
    };
    const who = (model: ModelId | undefined) =>
      model === undefined ? "The next model request, priced at the costliest model in the chain," : `The next request to ${model}`;
    return {
      admit(model) {
        const price = model === undefined ? undefined : prices.get(model);
        if (model !== undefined && !price) {
          throw new BudgetStop(`The next request names ${model}, which is not in the approved model chain, so its cost cannot be checked.`,
            { limit: "unlisted", model, candidates: size.candidates });
        }
        const { usd, units } = costOf(model, price);
        // A request that costs nothing never needs headroom.
        const cost = Math.max(0, run.#maxCostUsd - run.#spent - run.#reserved);
        if (usd > 0 && usd > cost + EPSILON) {
          throw new BudgetStop(`${who(model)} would cost about ${money(usd)} for ${plural(size.candidates, "candidate")}, but only ${money(cost)} of the approved ${
            money(run.#maxCostUsd)} remains. Raise the limit with --max-cost to allow it.`,
            { limit: "cost", model, candidates: size.candidates, required: usd, remaining: cost });
        }
        const count = Math.max(0, run.#maxUnpricedCandidates - run.#unpriced - run.#unpricedReserved);
        if (units > count) {
          throw new BudgetStop(`${who(model)} would send ${plural(units, "candidate")} to a model without a known price, but only ${count} of the approved ${
            run.#maxUnpricedCandidates} remain. Raise search.maxUnpricedCandidates to allow it.`,
            { limit: "unpriced", model, candidates: size.candidates, required: units, remaining: count });
        }
        run.#reserved += usd;
        run.#unpricedReserved += units;
        held.push({ model, usd, units });
        ledger.requests++;
      },
      record(cost, model) {
        settle(model);
        const price = model === undefined ? undefined : prices.get(model);
        if (price && !price.known) run.#unpriced += size.candidates;
        if (cost > 0 || (price ? isFree(price) : model === undefined && allFree)) {
          run.#spent += cost;
          ledger.reported = (ledger.reported ?? 0) + cost;
        } else {
          // Nothing reported: a priced model keeps its estimate; an unnamed or unlisted one, the chain's worst case.
          const charge = costOf(model, price);
          run.#spent += charge.usd;
          if (!price) run.#unpriced += charge.units;
          ledger.unreported++;
        }
      },
      release() {
        while (held.length) settle(held[0].model);
      },
    };
  }
}
