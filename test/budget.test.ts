import { describe, expect, test } from "bun:test";
import { BudgetStop, Ledger, RunBudget } from "../src/budget";
import { ModelId } from "../src/domain";
import type { Pricing } from "../src/models";

const priced: Pricing = { model: ModelId.parse("example/priced"), known: true, input: 10, output: 10 };
const cheap: Pricing = { model: ModelId.parse("example/cheap"), known: true, input: 1, output: 1 };
const unpriced: Pricing = { model: ModelId.parse("example/unpriced"), known: false, input: 0, output: 0 };
const free: Pricing = { model: ModelId.parse("example/free"), known: true, input: 0, output: 0 };
const stranger = ModelId.parse("example/stranger");
// 100,000 tokens at $10 per million: $1 at the priced model, $0.10 at the cheap one.
const size = { input: 50_000, output: 50_000, candidates: 4 };
const limits = (maxCostUsd: number, maxUnpricedCandidates = 500) => ({ maxCostUsd, maxUnpricedCandidates });
const totals = (b: RunBudget) => ({ spent: b.spent, reserved: b.reserved, unpriced: b.unpriced, unpricedReserved: b.unpricedReserved });
const stopOf = (admit: () => void) => {
  try {
    admit();
  } catch (error) {
    if (error instanceof BudgetStop) return error;
    throw error;
  }
  throw new Error("The request was admitted");
};
const recording = (answer: boolean) => {
  const messages: string[] = [];
  return { messages, confirm: async (message: string) => (messages.push(message), answer) };
};

describe("RunBudget gates", () => {
  test("at maxCostUsd 0 a mixed chain refuses its priced model but not its unpriced or free ones", () => {
    const budget = new RunBudget(limits(0));
    const gate = budget.gate([unpriced, priced, free], size, new Ledger());
    expect(() => gate.admit(priced.model)).toThrow(BudgetStop);
    expect(() => gate.admit(unpriced.model)).not.toThrow();
    expect(() => gate.admit(free.model)).not.toThrow();
    // Without a named model the gate assumes the costliest, which is priced.
    expect(() => gate.admit()).toThrow(BudgetStop);
  });

  test("an unnamed attempt reserves the worst case on both limits until it is recorded", () => {
    const budget = new RunBudget(limits(5, 10));
    const ledger = new Ledger();
    const gate = budget.gate([unpriced, priced], size, ledger);
    gate.admit();
    expect(totals(budget)).toMatchObject({ reserved: 1, unpricedReserved: 4 });
    // The finished attempt names the model, so only its own limit is charged.
    gate.record(0, unpriced.model);
    expect(totals(budget)).toEqual({ reserved: 0, unpricedReserved: 0, spent: 0, unpriced: 4 });
    expect(ledger).toMatchObject({ requests: 1, reported: null, unreported: 1 });
  });

  test("concurrent reservations cannot together pass the limit, and release frees unfinished ones", () => {
    const budget = new RunBudget(limits(2));
    const ledger = new Ledger();
    const gates = [0, 1, 2].map(() => budget.gate([priced], size, ledger));
    gates[0].admit(priced.model);
    gates[1].admit(priced.model);
    expect(() => gates[2].admit(priced.model)).toThrow(BudgetStop);
    gates[0].record(0.25, priced.model);
    gates[1].release();
    expect(totals(budget)).toMatchObject({ spent: 0.25, reserved: 0 });
    expect(ledger).toMatchObject({ requests: 2, reported: 0.25, unreported: 0 });
    expect(() => gates[2].admit(priced.model)).not.toThrow();
  });

  test("a priced model that reports nothing is charged its estimate; a free one reports zero", () => {
    const budget = new RunBudget(limits(10));
    const ledger = new Ledger();
    const gate = budget.gate([priced, free], size, ledger);
    gate.admit(priced.model);
    gate.record(0, priced.model);
    gate.admit(free.model);
    gate.record(0, free.model);
    expect(budget.spent).toBeCloseTo(1);
    expect(ledger).toMatchObject({ requests: 2, reported: 0, unreported: 1 });
  });

  test("a fallback that does not fit what remains stops with its model, cost and remaining allowance", () => {
    const budget = new RunBudget(limits(0.5, 6));
    const gate = budget.gate([cheap, priced, unpriced], size, new Ledger());
    gate.admit(cheap.model);
    const cost = stopOf(() => gate.admit(priced.model));
    expect(cost.shortfall).toMatchObject({ limit: "cost", model: priced.model, candidates: 4 });
    expect(cost.shortfall.limit === "cost" && cost.shortfall.required).toBeCloseTo(1);
    expect(cost.shortfall.limit === "cost" && cost.shortfall.remaining).toBeCloseTo(0.4);
    expect(cost.message).toContain("example/priced would cost about $1.00 for 4 candidates, but only $0.40 of the approved $0.50 remains");
    gate.admit(unpriced.model);
    const count = stopOf(() => gate.admit(unpriced.model));
    expect(count.shortfall).toEqual({ limit: "unpriced", model: unpriced.model, candidates: 4, required: 4, remaining: 2 });
    expect(count.message).toContain("only 2 of the approved 6 remain");
    expect(totals(budget)).toMatchObject({ unpricedReserved: 4 });
  });

  test("a named model outside the chain fails closed, even when every listed model is free", () => {
    const budget = new RunBudget(limits(100));
    const gate = budget.gate([free], size, new Ledger());
    const stop = stopOf(() => gate.admit(stranger));
    expect(stop.shortfall).toEqual({ limit: "unlisted", model: stranger, candidates: 4 });
    expect(totals(budget)).toEqual({ spent: 0, reserved: 0, unpriced: 0, unpricedReserved: 0 });
    // An unnamed attempt that turns out to have run elsewhere is charged on both limits, not as free.
    const priceyGate = budget.gate([priced], size, new Ledger());
    priceyGate.admit();
    priceyGate.record(0, stranger);
    expect(budget.spent).toBeCloseTo(1);
    expect(budget.unpriced).toBe(4);
  });
});

describe("RunBudget approval", () => {
  test("estimates the primary model, or the most expensive one when conservative", () => {
    const budget = new RunBudget(limits(1));
    expect(budget.preview([cheap, priced], [size, size], "within-budget").usd).toBeCloseTo(0.2);
    expect(budget.preview([cheap, priced], [size, size], "primary-only").usd).toBeCloseTo(0.2);
    expect(budget.preview([cheap, unpriced, priced], [size, size], "conservative").usd).toBeCloseTo(2);
    expect(budget.preview([unpriced, priced], [size], "within-budget").usd).toBeUndefined();
    expect(budget.preview([free, priced], [size], "within-budget").usd).toBe(0);
    expect(budget.preview([], [size], "conservative").usd).toBeUndefined();
  });

  test("within-budget asks nothing when the primary fits, though a fallback would not", async () => {
    const budget = new RunBudget(limits(0.5));
    const { messages, confirm } = recording(true);
    expect(await budget.approve([cheap, priced, unpriced], [size, size], confirm)).toBeCloseTo(0.2);
    expect(messages).toHaveLength(0);
    expect(budget.maxCostUsd).toBe(0.5);
  });

  test("an expected-cost alert names the primary model, the chain and what remains", async () => {
    const budget = new RunBudget(limits(1.5));
    budget.gate([priced], size, new Ledger()).admit(priced.model);
    const { messages, confirm } = recording(false);
    await expect(budget.approve([priced, cheap], [size], confirm)).rejects.toThrow("Nothing was sent");
    expect(messages[0]).toStartWith("Expected cost $1.00 for 4 candidates with example/priced, the first of 2 models in the chain, exceeds the $1.50 limit: $0.50 remains, $1.00 already committed.");
    expect(messages[0]).toContain("Fallback models are used only while they fit the approved limits.");
  });

  test("a conservative alert names the costliest fallback and every unpriced one", async () => {
    const budget = new RunBudget(limits(0.5, 5));
    const { messages, confirm } = recording(true);
    expect(await budget.approve([cheap, priced, unpriced], [size, size], confirm, "conservative")).toBeCloseTo(2);
    expect(messages).toHaveLength(1);
    expect(messages[0]).toContain("Worst-case cost $2.00 for 8 candidates, if every request falls back to example/priced, the most expensive of 3 models in the chain,");
    expect(messages[0]).toContain("example/unpriced has no known price, and if every request falls back to it, 8 candidates exceed search.maxUnpricedCandidates (5): 5 remain.");
    expect(budget.maxCostUsd).toBeCloseTo(2);
    expect(budget.maxUnpricedCandidates).toBe(8);
  });

  test("an unpriced primary is counted against the candidate limit, not priced as free", async () => {
    const budget = new RunBudget(limits(100, 3));
    const { messages, confirm } = recording(false);
    await expect(budget.approve([unpriced, priced], [size], confirm)).rejects.toThrow("raise search.maxUnpricedCandidates");
    expect(messages[0]).toStartWith("example/unpriced, the first of 2 models in the chain, has no known price, and 4 candidates exceed search.maxUnpricedCandidates (3): 3 remain.");
  });

  test("approving one refused fallback raises the limit to exactly that request, cumulatively", async () => {
    const budget = new RunBudget(limits(0.5));
    const ledger = new Ledger();
    const gates = [0, 1].map(() => budget.gate([cheap, priced], size, ledger));
    gates[0].admit(cheap.model);
    gates[0].record(0.1, cheap.model);
    gates[1].admit(cheap.model);
    const stop = stopOf(() => gates[1].admit(priced.model));
    const { messages, confirm } = recording(true);
    expect(await budget.approve([priced], [size], confirm)).toBeCloseTo(1);
    expect(messages[0]).toStartWith("Expected cost $1.00 for 4 candidates with example/priced exceeds the $0.50 limit: $0.30 remains, $0.20 already committed.");
    expect(stop.shortfall.model).toEqual(priced.model);
    expect(budget.maxCostUsd).toBeCloseTo(1.2);
    gates[1].admit(priced.model);
    // No margin: the next request at any price beyond what was approved is refused.
    expect(() => budget.gate([cheap], size, ledger).admit(cheap.model)).toThrow(BudgetStop);
    gates[1].record(1, priced.model);
    gates[1].release();
    expect(budget.reserved).toBeCloseTo(0);
    expect(budget.spent).toBeCloseTo(1.1);
  });
});
