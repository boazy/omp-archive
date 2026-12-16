import { describe, expect, test } from "bun:test";
import { BudgetStop, Ledger, RunBudget } from "../src/budget";
import { ModelId } from "../src/domain";
import type { Pricing } from "../src/models";

const priced: Pricing = { model: ModelId.parse("example/priced"), known: true, input: 10, output: 10 };
const unpriced: Pricing = { model: ModelId.parse("example/unpriced"), known: false, input: 0, output: 0 };
const free: Pricing = { model: ModelId.parse("example/free"), known: true, input: 0, output: 0 };
// 100,000 tokens at $10 per million: $1 at the priced model.
const size = { input: 50_000, output: 50_000, candidates: 4 };
const limits = (maxCostUsd: number, maxUnpricedCandidates = 500) => ({ maxCostUsd, maxUnpricedCandidates });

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
    expect(budget).toMatchObject({ reserved: 1, unpricedReserved: 4 });
    // The finished attempt names the model, so only its own limit is charged.
    gate.record(0, unpriced.model);
    expect(budget).toMatchObject({ reserved: 0, unpricedReserved: 0, spent: 0, unpriced: 4 });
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
    expect(budget).toMatchObject({ spent: 0.25, reserved: 0 });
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

  test("approval raises a limit only to what was approved", async () => {
    const budget = new RunBudget(limits(0.5, 2));
    const messages: string[] = [];
    const estimate = await budget.approve([priced, unpriced], [size, size], async message => {
      messages.push(message);
      return true;
    });
    expect(estimate).toBeCloseTo(2);
    expect(messages).toHaveLength(1);
    expect(messages[0]).toContain("maxUnpricedCandidates");
    expect(budget.maxCostUsd).toBeCloseTo(2);
    expect(budget.maxUnpricedCandidates).toBe(8);
    await expect(new RunBudget(limits(0.5)).approve([priced], [size], async () => false)).rejects.toThrow("Nothing was sent");
  });
});
