/** Inclusive time range from `--since` and `--until`, in milliseconds since the epoch. */
export interface DateRange {
  since?: number;
  until?: number;
}

const relative = /^(\d{1,4})(d|w|mo|y)$/;

/**
 * Parses a local calendar date (`2026-03-01`), `today`, `yesterday`, or a relative age (`10d`, `3w`,
 * `4mo`, `1y`). `start` gives the first millisecond of that local day, `end` the last.
 */
export function parseDay(text: string, edge: "start" | "end", now = new Date()): number {
  let day: Date | undefined;
  const iso = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text);
  const ago = relative.exec(text);
  if (iso) {
    const [year, month, date] = iso.slice(1).map(Number);
    day = new Date(year, month - 1, date);
    if (day.getFullYear() !== year || day.getMonth() !== month - 1 || day.getDate() !== date) day = undefined;
  } else if (text === "today" || text === "yesterday") {
    day = new Date(now.getFullYear(), now.getMonth(), now.getDate() - (text === "yesterday" ? 1 : 0));
  } else if (ago) {
    const amount = Number(ago[1]);
    const unit = ago[2];
    day = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    if (unit === "d" || unit === "w") day.setDate(day.getDate() - amount * (unit === "w" ? 7 : 1));
    else {
      // Calendar months and years, clamped to the end of a shorter month.
      const months = amount * (unit === "y" ? 12 : 1);
      const target = new Date(day.getFullYear(), day.getMonth() - months, 1);
      const last = new Date(target.getFullYear(), target.getMonth() + 1, 0).getDate();
      day = new Date(target.getFullYear(), target.getMonth(), Math.min(day.getDate(), last));
    }
  }
  if (!day) throw new Error(`Invalid date "${text}". Use YYYY-MM-DD, today, yesterday, or an age such as 10d, 3w, 4mo or 1y.`);
  if (edge === "end") day.setHours(23, 59, 59, 999);
  return day.getTime();
}

/** Checks that the range is not empty. */
export function dateRange(since?: number, until?: number): DateRange {
  if (since !== undefined && until !== undefined && since > until) {
    throw new Error("--since is later than --until. Swap them, or remember that 4mo is earlier than 2mo.");
  }
  return { since, until };
}
