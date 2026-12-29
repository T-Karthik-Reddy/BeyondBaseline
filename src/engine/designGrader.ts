import type { CheckResult, DesignSpec, GradeResult } from '../types';

export function gradeSystemDesign(
  spec: DesignSpec,
  values: Record<string, string>,
  selectedOption: string
): GradeResult {
  const checks: CheckResult[] = [];
  let correctCount = 0;

  for (const field of spec.fields) {
    const raw = (values[field.id] || '').trim().replace(/[$,]/g, '');
    const parsed = Number(raw);
    if (!raw || Number.isNaN(parsed)) {
      checks.push({
        id: field.id,
        name: field.label,
        passed: false,
        message: 'Enter a numeric value',
      });
      continue;
    }
    const relErrPct = (Math.abs(parsed - field.expected) / Math.max(1e-9, Math.abs(field.expected))) * 100;
    const ok = relErrPct <= field.tolerance_pct;
    if (ok) correctCount += 1;
    checks.push({
      id: field.id,
      name: field.label,
      passed: ok,
      message: ok
        ? `Within ±${field.tolerance_pct}% (got ${parsed} ${field.unit}, ref ${field.expected} ${field.unit})`
        : `Off by ${relErrPct.toFixed(1)}% (tolerance ±${field.tolerance_pct}%) — hint: ${field.formula}`,
    });
  }

  const tradeoffOk = selectedOption === spec.tradeoff_question.correct_option;
  if (tradeoffOk) correctCount += 1;
  checks.push({
    id: spec.tradeoff_question.id,
    name: 'Architecture Trade-Off Selection',
    passed: tradeoffOk,
    message: tradeoffOk
      ? spec.tradeoff_question.explanation
      : selectedOption
      ? spec.tradeoff_question.wrong_hint ||
        'Not optimal for the given latency, memory, and reliability constraints — review the assumptions and try another option.'
      : 'Select an architecture option',
  });

  const total = spec.fields.length + 1;
  const passed = correctCount === total;
  return {
    passed,
    score: Math.round((100 * correctCount) / total),
    summary: `${correctCount}/${total} capacity & trade-off checks passed`,
    checks,
    metrics: { correct_count: correctCount, total_checks: total },
    source: 'design-calc',
  };
}
