import { stripVTControlCharacters } from "node:util";
import { ZodError } from "zod";

/** Report invalid fields without printing the input, stack or validation internals. */
export function errorMessage(error: unknown): string {
  if (error instanceof ZodError) {
    return error.issues.map(issue => {
      const field = issue.path.join(".");
      return field ? `${field}: ${issue.message}` : issue.message;
    }).join("\n");
  }
  return stripVTControlCharacters(error instanceof Error ? error.message : String(error));
}
