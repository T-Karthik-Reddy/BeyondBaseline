import catalog from '../generated/catalog.json';
import type { Problem, ProblemSummary } from '../types';

export const PROBLEMS = catalog as ProblemSummary[];

const files = import.meta.glob<{ default: Problem }>('../generated/problems/*.json');

export async function loadProblem(slug: string): Promise<Problem> {
  const load = files[`../generated/problems/${slug}.json`];
  if (!load) throw new Error(`There is no problem called "${slug}".`);
  return (await load()).default;
}

const WEEK_MS = 7 * 86_400_000;
/** Monday 5 January 1970, so a new week starts on Monday (UTC) for everyone. */
const FIRST_MONDAY_MS = 4 * 86_400_000;

/** The Arena contest of the week. It depends only on the date, so it needs no server. */
export function weeklyArena(now = Date.now()): { problem: ProblemSummary | undefined; endsAt: Date } {
  const contests = PROBLEMS.filter((p) => p.track === 'arena');
  const week = Math.floor((now - FIRST_MONDAY_MS) / WEEK_MS);
  return {
    problem: contests[week % Math.max(1, contests.length)],
    endsAt: new Date(FIRST_MONDAY_MS + (week + 1) * WEEK_MS),
  };
}
