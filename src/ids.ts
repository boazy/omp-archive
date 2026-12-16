import { createHash } from "node:crypto";
import { z } from "zod";
import type { SessionId } from "./domain";

/**
 * Public identifiers. Sessions keep their OMP ID and also get an immutable slug such as `desk-lamp`.
 * Facts get a never-reused number, shown in base 36 (`4f4`), and a slug unique within their session.
 */

const segment = "[a-z0-9]+";
export const SessionSlug = z.string().regex(new RegExp(`^${segment}(?:-${segment}){1,5}$`), "Use 2 to 6 lowercase words joined by hyphens").brand<"SessionSlug">();
export type SessionSlug = z.infer<typeof SessionSlug>;
export const FactSlug = z.string().regex(new RegExp(`^${segment}(?:-${segment}){0,5}$`), "Use 1 to 6 lowercase words joined by hyphens").brand<"FactSlug">();
export type FactSlug = z.infer<typeof FactSlug>;

/** A fact's public number. Allocated from a database counter and never reused. */
export class FactId {
  private constructor(readonly value: number) {}

  /** Wraps a stored public number. */
  static of(value: number): FactId {
    if (!Number.isSafeInteger(value) || value < 1) throw new Error(`Invalid fact number ${value}`);
    return new FactId(value);
  }

  /** Parses the base-36 form, such as `4f4`. */
  static parse(text: string): FactId {
    if (!/^[0-9a-z]{1,10}$/.test(text)) throw new Error(`Invalid fact ID "${text}". Use the short ID, such as 4f4, or SESSION/FACT-SLUG.`);
    return FactId.of(parseInt(text, 36));
  }

  next(): FactId { return new FactId(this.value + 1); }
  toString(): string { return this.value.toString(36); }
  toJSON(): string { return this.toString(); }
}

// Words that say nothing about a conversation's subject.
export const filler = new Set([
  "a", "about", "after", "again", "all", "also", "an", "and", "any", "are", "as", "at", "be", "before", "best", "between",
  "but", "by", "can", "chat", "could", "discussion", "do", "does", "for", "from", "get", "help", "how", "i", "if", "in",
  "into", "is", "it", "its", "let", "lets", "me", "my", "need", "new", "of", "on", "or", "our", "please", "question",
  "session", "should", "some", "that", "the", "this", "to", "untitled", "up", "us", "use", "using", "want", "we", "what",
  "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
]);

/** Lowercase ASCII words, without filler, numbers-only tokens or long hexadecimal identifiers. */
export function slugWords(text: string): string[] {
  const ascii = text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  const words: string[] = [];
  for (const word of ascii.split(/[^a-z0-9]+/)) {
    if (word.length < 2 || filler.has(word) || /^\d+$/.test(word)) continue;
    if (word.length >= 8 && /\d/.test(word) && /^[0-9a-f]+$/.test(word)) continue;
    if (!words.includes(word)) words.push(word.slice(0, 24));
  }
  return words;
}

/**
 * Local slug candidates from a session title, shortest first. OMP's uppercase title prefix
 * (`DISK: Clean up space`) is only a hint: it leads when the title itself does not mention it.
 */
export function titleSlugs(title: string): SessionSlug[] {
  const prefix = /^\s*([A-Z][A-Z0-9]{1,11}):\s+(.*)$/s.exec(title);
  const words = slugWords(prefix ? prefix[2] : title);
  const hint = prefix && slugWords(prefix[1])[0];
  if (hint && !words.includes(hint)) words.unshift(hint);
  while (words.length < 2) words.push(words.length ? "notes" : "untitled");
  const slugs: SessionSlug[] = [];
  for (let size = 2; size <= Math.min(5, words.length); size++) slugs.push(SessionSlug.parse(words.slice(0, size).join("-")));
  return slugs;
}

/** A deterministic short suffix for the last resort, derived from the session ID. */
export function slugSuffix(session: SessionId, length: number) {
  return BigInt(`0x${createHash("sha256").update(session).digest("hex").slice(0, 16)}`).toString(36).slice(0, length);
}

/** A fact slug from its subject, used when a model did not suggest one. */
export function factSlug(subject: string): FactSlug {
  const words = slugWords(subject).slice(0, 3);
  return FactSlug.parse(words.length ? words.join("-") : "fact");
}
