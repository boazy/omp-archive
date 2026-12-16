import { z } from "zod";

export const SessionId = z.string().min(1).brand<"SessionId">();
export type SessionId = z.infer<typeof SessionId>;
export const EntryId = z.string().min(1).brand<"EntryId">();
export type EntryId = z.infer<typeof EntryId>;
export const ModelId = z.string().regex(/^[^\s/@]+\/\S+$/).brand<"ModelId">();
export type ModelId = z.infer<typeof ModelId>;
export const Selector = z.string().regex(/^(?:@[\w.-]+|[^\s/@]+\/\S+)$/, "Expected @role or provider/model").brand<"Selector">();
export type Selector = z.infer<typeof Selector>;

export interface SessionInfo {
  id: SessionId;
  file: string;
  project: string;
  title: string;
  created: number;
  modified: number;
}

// Entry IDs are scoped to their transcript. Qualify advisor entry IDs with the source name.
export interface Message {
  id: EntryId;
  parent: EntryId | null;
  timestamp: number;
  role: "user" | "assistant" | "advisor";
  text: string;
  model?: ModelId;
  effort?: "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" | "persistent";
  severity?: "nit" | "concern" | "blocker";
  advisor?: string;
  label?: string;
}

export interface Conversation extends SessionInfo {
  messages: Message[];
  parentSession?: string; // Opaque OMP lineage metadata: file path or session reference.
  leaf?: EntryId;
}

export interface ModelPlan {
  model: Selector;
  fallbacks: Selector[];
}

/** Only invalid model output should advance the chain. Never include reply text in the diagnostic. */
export class InvalidReply extends Error {}
export type Complete = <T>(system: string, input: string, decode: (text: string) => T) =>
  Promise<{ value: T; model: ModelId }>;
