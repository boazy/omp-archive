/**
 * Search words for local queries. Each argument is a concept; commas inside an argument list
 * alternatives for that concept (`chair,seat,stool`). A result must match every concept unless
 * `any` is set, in which case one alternative from any concept is enough. An alternative with
 * several words needs all of them.
 */
export type Concept = string[][];

export function concepts(words: readonly string[], any = false): Concept[] {
  const parsed = words.map(word => word.split(",").map(alt => alt.trim().split(/\s+/).filter(Boolean)).filter(alt => alt.length));
  const nonempty = parsed.filter(concept => concept.length);
  if (words.length && !nonempty.length) throw new Error("Enter at least one search word.");
  return any && nonempty.length ? [nonempty.flat()] : nonempty;
}

// Scripts written without spaces between words. The full-text tokenizer indexes a whole run of these
// characters as one token, so words inside a run are matched as substrings instead.
// Words with no letters or digits, such as "?!", have no tokens at all and are matched the same way.
const unspaced = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
const substring = (alt: string[]) => alt.some(word => unspaced.test(word) || !/[\p{L}\p{N}]/u.test(word));

const quote = (token: string) => `"${token.replaceAll('"', '""')}"`;

export type Params = (string | number | null)[];

/** Collects SQL conditions and their parameters in order. */
export class Where {
  readonly parts: string[] = [];
  readonly params: Params = [];

  add(sql: string, ...params: Params) {
    this.parts.push(sql);
    this.params.push(...params);
    return this;
  }

  toString() { return this.parts.length ? this.parts.join(" AND ") : "1"; }
}

/**
 * Adds a condition per concept. `index` is the full-text table, `key` the column joined to its rowid,
 * and `text` an SQL expression with the same text for substring matching.
 */
export function matchConcepts(where: Where, list: Concept[], index: string, key: string, text: string) {
  for (const concept of list) {
    const fts = concept.filter(alt => !substring(alt));
    const substrings = concept.filter(substring);
    const options: string[] = [];
    const params: Params = [];
    if (fts.length) {
      options.push(`${key} IN (SELECT rowid FROM ${index} WHERE ${index} MATCH ?)`);
      params.push(ftsExpression(fts));
    }
    for (const alt of substrings) {
      options.push(`(${alt.map(() => `instr(lower(${text}),lower(?))>0`).join(" AND ")})`);
      params.push(...alt);
    }
    where.add(`(${options.join(" OR ")})`, ...params);
  }
}

/** One full-text expression that matches any alternative of any concept, for ranking. */
export function rankingExpression(list: Concept[]): string | undefined {
  const fts = list.flat().filter(alt => !substring(alt));
  return fts.length ? ftsExpression(fts) : undefined;
}

function ftsExpression(alternatives: string[][]) {
  return alternatives.map(alt => `(${alt.map(quote).join(" AND ")})`).join(" OR ");
}
