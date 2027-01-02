import React, { useState } from 'react';
import { CheckCircle2, Play, RotateCcw, XCircle } from 'lucide-react';
import { engine } from '../engine/engineClient';
import { DEFAULT_PYODIDE_CDN, recordDrillPass } from '../services/storage';

interface SqlDrill {
  id: string;
  title: string;
  difficulty: string;
  prompt: string;
  schema: string;
  setupSql: string;
  starterSql: string;
  solutionSql: string;
  hint: string;
}

const DRILLS: SqlDrill[] = [
  {
    id: 'dedup-latest-user',
    title: '1. Deduplicate Multi-Event Users (Latest Snapshot)',
    difficulty: 'Easy',
    prompt: 'Return one row per user_id keeping only their latest event (highest ts), ordered by user_id ASC. Columns: user_id, ts, spend.',
    schema: 'events(user_id TEXT, ts INTEGER, spend REAL)',
    setupSql: `
CREATE TABLE events (user_id TEXT, ts INTEGER, spend REAL);
INSERT INTO events VALUES
 ('u1', 10, 40.0), ('u1', 25, 75.5),
 ('u2', 5, 12.0),  ('u2', 18, 22.0), ('u2', 18, 22.0),
 ('u3', 30, 99.0);
`,
    starterSql: `-- Keep only the latest row per user_id\nSELECT user_id, ts, spend\nFROM events\nORDER BY user_id ASC;`,
    solutionSql: `WITH ranked AS (
  SELECT user_id, ts, spend,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts DESC, spend DESC) AS rn
  FROM events
)
SELECT user_id, ts, spend
FROM ranked
WHERE rn = 1
ORDER BY user_id ASC;`,
    hint: 'Use ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts DESC) inside a CTE and filter WHERE rn = 1.',
  },
  {
    id: 'leak-free-lag',
    title: '2. Leakage-Free Previous Spend Feature (LAG)',
    difficulty: 'Medium',
    prompt: 'For every event, compute prev_spend = the user\'s previous chronological spend (0.0 for their first event). Never peek forward! Order by user_id, ts.',
    schema: 'tx(user_id TEXT, ts INTEGER, amount REAL)',
    setupSql: `
CREATE TABLE tx (user_id TEXT, ts INTEGER, amount REAL);
INSERT INTO tx VALUES
 ('u1', 1, 10.0), ('u1', 2, 30.0), ('u1', 3, 50.0),
 ('u2', 1, 20.0), ('u2', 4, 80.0);
`,
    starterSql: `SELECT user_id, ts, amount,\n       0.0 AS prev_spend\nFROM tx\nORDER BY user_id, ts;`,
    solutionSql: `SELECT user_id, ts, amount,
       COALESCE(LAG(amount, 1) OVER (PARTITION BY user_id ORDER BY ts), 0.0) AS prev_spend
FROM tx
ORDER BY user_id, ts;`,
    hint: 'Use COALESCE(LAG(amount, 1) OVER (PARTITION BY user_id ORDER BY ts), 0.0).',
  },
  {
    id: 'fraud-rate-having',
    title: '3. High-Risk Merchant Fraud Rate',
    difficulty: 'Easy',
    prompt: 'Return merchant categories with at least 3 transactions and fraud_rate rounded to 2 decimals, ordered by fraud_rate DESC, category ASC. Columns: category, total_tx, fraud_rate.',
    schema: 'charges(id INTEGER, category TEXT, is_fraud INTEGER)',
    setupSql: `
CREATE TABLE charges (id INTEGER, category TEXT, is_fraud INTEGER);
INSERT INTO charges VALUES
 (1, 'crypto', 1), (2, 'crypto', 0), (3, 'crypto', 1),
 (4, 'grocery', 0), (5, 'grocery', 0), (6, 'grocery', 0), (7, 'grocery', 0),
 (8, 'travel', 1), (9, 'travel', 0);
`,
    starterSql: `SELECT category, COUNT(*) AS total_tx, 0.0 AS fraud_rate\nFROM charges\nGROUP BY category;`,
    solutionSql: `SELECT category,
       COUNT(*) AS total_tx,
       ROUND(AVG(CAST(is_fraud AS REAL)), 2) AS fraud_rate
FROM charges
GROUP BY category
HAVING COUNT(*) >= 3
ORDER BY fraud_rate DESC, category ASC;`,
    hint: 'Group by category, filter HAVING COUNT(*) >= 3, and use ROUND(AVG(CAST(is_fraud AS REAL)), 2).',
  },
  {
    id: 'cohort-retention',
    title: '4. Cohort Conversion Rate (NULL-Safe LEFT JOIN)',
    difficulty: 'Medium',
    prompt: 'For each cohort in signups, compute total_users and converted_users (users with >=1 row in purchases), ordered by cohort ASC. Include cohorts with 0 conversions!',
    schema: 'signups(user_id TEXT, cohort TEXT), purchases(user_id TEXT, revenue REAL)',
    setupSql: `
CREATE TABLE signups (user_id TEXT, cohort TEXT);
CREATE TABLE purchases (user_id TEXT, revenue REAL);
INSERT INTO signups VALUES ('u1','W1'), ('u2','W1'), ('u3','W2'), ('u4','W2'), ('u5','W3');
INSERT INTO purchases VALUES ('u1', 50.0), ('u1', 30.0), ('u3', 20.0);
`,
    starterSql: `SELECT s.cohort, COUNT(DISTINCT s.user_id) AS total_users, 0 AS converted_users\nFROM signups s\nGROUP BY s.cohort\nORDER BY s.cohort ASC;`,
    solutionSql: `SELECT s.cohort,
       COUNT(DISTINCT s.user_id) AS total_users,
       COUNT(DISTINCT p.user_id) AS converted_users
FROM signups s
LEFT JOIN purchases p ON s.user_id = p.user_id
GROUP BY s.cohort
ORDER BY s.cohort ASC;`,
    hint: 'LEFT JOIN purchases ON s.user_id = p.user_id and use COUNT(DISTINCT p.user_id) so repeat purchases count once and empty cohorts return 0.',
  },
  {
    id: 'rolling-7d-avg',
    title: '5. Causal 3-Row Rolling Average',
    difficulty: 'Medium',
    prompt: 'For each day, compute rolling_avg over the current day and up to 2 preceding days (rounded to 2 decimals), ordered by day ASC. Never include future days!',
    schema: 'metrics(day INTEGER, val REAL)',
    setupSql: `
CREATE TABLE metrics (day INTEGER, val REAL);
INSERT INTO metrics VALUES (1, 10.0), (2, 20.0), (3, 30.0), (4, 60.0), (5, 90.0);
`,
    starterSql: `SELECT day, val, 0.0 AS rolling_avg\nFROM metrics\nORDER BY day ASC;`,
    solutionSql: `SELECT day, val,
       ROUND(AVG(val) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS rolling_avg
FROM metrics
ORDER BY day ASC;`,
    hint: 'Use AVG(val) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).',
  },
  {
    id: 'train-test-entity-leak',
    title: '6. Detect Duplicate Entities Across Splits',
    difficulty: 'Easy',
    prompt: 'Return every entity_id that appears in BOTH train and test splits, ordered by entity_id ASC. Columns: entity_id.',
    schema: 'splits(entity_id TEXT, split TEXT)',
    setupSql: `
CREATE TABLE splits (entity_id TEXT, split TEXT);
INSERT INTO splits VALUES ('e1','train'), ('e2','train'), ('e2','test'), ('e3','test'), ('e4','train'), ('e4','test'), ('e5','train');
`,
    starterSql: `SELECT DISTINCT entity_id\nFROM splits\nORDER BY entity_id ASC;`,
    solutionSql: `SELECT entity_id
FROM splits
GROUP BY entity_id
HAVING COUNT(DISTINCT split) > 1
ORDER BY entity_id ASC;`,
    hint: 'GROUP BY entity_id and filter HAVING COUNT(DISTINCT split) > 1.',
  },
  {
    id: 'top-2-per-group',
    title: '7. Top-2 Highest Scored Items per Category',
    difficulty: 'Medium',
    prompt: 'Return the top 2 highest-score items per category (tie-break by item_id ASC). Columns: category, item_id, score. Order by category ASC, score DESC, item_id ASC.',
    schema: 'recs(category TEXT, item_id TEXT, score REAL)',
    setupSql: `
CREATE TABLE recs (category TEXT, item_id TEXT, score REAL);
INSERT INTO recs VALUES
 ('books','b1',0.9), ('books','b2',0.7), ('books','b3',0.9),
 ('music','m1',0.8), ('music','m2',0.95), ('music','m3',0.6);
`,
    starterSql: `SELECT category, item_id, score\nFROM recs\nORDER BY category ASC, score DESC, item_id ASC;`,
    solutionSql: `WITH ranked AS (
  SELECT category, item_id, score,
         ROW_NUMBER() OVER (PARTITION BY category ORDER BY score DESC, item_id ASC) AS rn
  FROM recs
)
SELECT category, item_id, score
FROM ranked
WHERE rn <= 2
ORDER BY category ASC, score DESC, item_id ASC;`,
    hint: 'Use ROW_NUMBER() OVER (PARTITION BY category ORDER BY score DESC, item_id ASC) and filter WHERE rn <= 2.',
  },
  {
    id: 'class-imbalance-share',
    title: '8. Class Distribution Percentage',
    difficulty: 'Easy',
    prompt: 'Return each label, its row count cnt, and pct (percentage of total rows rounded to 1 decimal), ordered by label ASC. Columns: label, cnt, pct.',
    schema: 'labels(id INTEGER, label TEXT)',
    setupSql: `
CREATE TABLE labels (id INTEGER, label TEXT);
INSERT INTO labels VALUES (1,'neg'),(2,'neg'),(3,'neg'),(4,'pos'),(5,'neg');
`,
    starterSql: `SELECT label, COUNT(*) AS cnt, 0.0 AS pct\nFROM labels\nGROUP BY label\nORDER BY label ASC;`,
    solutionSql: `SELECT label,
       COUNT(*) AS cnt,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM labels), 1) AS pct
FROM labels
GROUP BY label
ORDER BY label ASC;`,
    hint: 'Divide 100.0 * COUNT(*) by the scalar subquery (SELECT COUNT(*) FROM labels).',
  },
];

interface QueryResult {
  ok: boolean;
  passed: boolean;
  columns: string[];
  rows: (string | number | null)[][];
  expectedRows: (string | number | null)[][];
  error?: string;
}

const STORAGE_KEY = 'bb-sql-drills-v1';

function loadSolved(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, boolean>)
      : {};
  } catch {
    return {};
  }
}

export const SqlDrills: React.FC<{ pyodideIndexUrl?: string }> = ({
  pyodideIndexUrl = DEFAULT_PYODIDE_CDN,
}) => {
  const [idx, setIdx] = useState(0);
  const [sqls, setSqls] = useState<Record<string, string>>(() =>
    Object.fromEntries(DRILLS.map((d) => [d.id, d.starterSql]))
  );
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('Runs sqlite3 in sandboxed Worker A via Pyodide');
  const [result, setResult] = useState<QueryResult | null>(null);
  const [showHint, setShowHint] = useState(false);
  const [solved, setSolved] = useState<Record<string, boolean>>(loadSolved);

  const drill = DRILLS[idx];
  const currentSql = sqls[drill.id] ?? drill.starterSql;

  const runCheck = async () => {
    setBusy(true);
    setResult(null);
    const harness = `
import json, sqlite3

setup = ${JSON.stringify(drill.setupSql)}
user_sql = ${JSON.stringify(currentSql)}
ref_sql = ${JSON.stringify(drill.solutionSql)}

def _run(sql):
    con = sqlite3.connect(":memory:")
    con.execute("PRAGMA max_page_count = 4096")
    con.executescript(setup)
    cur = con.execute(sql)
    cols = [d[0] for d in (cur.description or [])]
    rows = [[v for v in r] for r in cur.fetchall()]
    con.close()
    return cols, rows

try:
    exp_cols, exp_rows = _run(ref_sql)
    got_cols, got_rows = _run(user_sql)
    ok_match = (got_cols == exp_cols) and (got_rows == exp_rows)
    print(json.dumps({
        "ok": True,
        "passed": ok_match,
        "columns": got_cols,
        "rows": got_rows[:25],
        "expectedRows": exp_rows[:25],
    }))
except Exception as exc:
    print(json.dumps({"ok": False, "passed": False, "columns": [], "rows": [], "expectedRows": [], "error": str(exc)}))
`;
    const res = await engine.runSnippet(
      { 'run_sql.py': harness },
      'run_sql.py',
      ['sqlite3'],
      pyodideIndexUrl,
      15000,
      (_p, d) => setStatus(d)
    );
    setBusy(false);
    try {
      const last = res.stdout.trim().split('\n').pop() || '';
      const parsed = JSON.parse(last) as QueryResult;
      setResult(parsed);
      if (parsed.passed) {
        const next = { ...loadSolved(), ...solved, [drill.id]: true };
        setSolved(next);
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        } catch {
          // ignore quota
        }
        recordDrillPass(drill.id, 'sql');
        setStatus('Exact match!');
      } else if (parsed.error) {
        setStatus('SQL error');
      } else {
        setStatus('Output did not match expected rows/columns');
      }
    } catch {
      setResult({
        ok: false,
        passed: false,
        columns: [],
        rows: [],
        expectedRows: [],
        error: res.stderr || 'Failed to run SQL drill in Worker A.',
      });
      setStatus('Runtime error');
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {DRILLS.map((d, i) => (
          <button
            key={d.id}
            type="button"
            onClick={() => {
              setIdx(i);
              setResult(null);
              setShowHint(false);
            }}
            className="text-xs font-medium px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
            style={{
              background: i === idx ? 'var(--accent-soft)' : 'var(--surface)',
              borderColor: i === idx ? 'var(--accent)' : 'var(--border)',
              color: i === idx ? 'var(--accent)' : 'var(--text)',
            }}
          >
            {solved[d.id] && <CheckCircle2 size={12} style={{ color: 'var(--ok)' }} />}
            {d.title.split('.')[0]}. {d.title.split('. ')[1].split(' (')[0]}
          </button>
        ))}
      </div>

      <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold">{drill.title}</h2>
            <p className="text-xs mt-0.5" style={{ color: 'var(--muted)' }}>{drill.prompt}</p>
          </div>
          <span className="text-[11px] font-semibold px-2 py-0.5 rounded" style={{ background: 'var(--surface-2)' }}>
            {drill.difficulty}
          </span>
        </div>

        <div className="text-[11px] font-mono px-3 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
          Schema: {drill.schema}
        </div>

        <label className="block space-y-1">
          <span className="sr-only">SQL query editor</span>
          <textarea
            id={`sql-editor-${drill.id}`}
            name={`sql-editor-${drill.id}`}
            rows={7}
            spellCheck={false}
            value={currentSql}
            onChange={(e) => setSqls((prev) => ({ ...prev, [drill.id]: e.target.value }))}
            className="w-full p-3 rounded-lg border text-xs font-mono leading-relaxed"
            style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
          />
        </label>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={runCheck}
            className="text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            <Play size={13} /> {busy ? 'Running...' : 'Run & Grade SQL'}
          </button>
          <button
            type="button"
            onClick={() => setShowHint((h) => !h)}
            className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            {showHint ? 'Hide Hint' : 'Show Hint'}
          </button>
          <button
            type="button"
            onClick={() => setSqls((prev) => ({ ...prev, [drill.id]: drill.solutionSql }))}
            className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            Load Solution
          </button>
          <button
            type="button"
            onClick={() => {
              setSqls((prev) => ({ ...prev, [drill.id]: drill.starterSql }));
              setResult(null);
            }}
            className="text-xs px-2.5 py-2 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            aria-label="Reset SQL query"
          >
            <RotateCcw size={12} />
          </button>
          <span className="text-[11px] font-mono ml-auto" style={{ color: 'var(--muted)' }}>
            {status}
          </span>
        </div>

        {showHint && (
          <div className="text-xs px-3 py-2 rounded-lg border" style={{ background: 'var(--accent-soft)', borderColor: 'var(--accent)' }}>
            Hint: {drill.hint}
          </div>
        )}

        {result && (
          <div className="space-y-2.5 pt-1">
            <div
              className="text-xs font-bold px-3 py-2 rounded-lg border flex items-center gap-1.5"
              style={{
                background: result.passed ? 'var(--ok-bg)' : 'var(--danger-bg)',
                borderColor: result.passed ? 'var(--ok)' : 'var(--danger)',
                color: result.passed ? 'var(--ok)' : 'var(--danger)',
              }}
            >
              {result.passed ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
              {result.passed ? 'Query matches expected schema and rows!' : result.error || 'Rows or column names do not match expected output.'}
            </div>

            {result.columns.length > 0 && (
              <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }}>
                <table className="bb-table text-xs font-mono">
                  <thead>
                    <tr>
                      {result.columns.map((c) => (
                        <th key={c} className="px-3 py-2 text-left font-semibold">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {result.rows.map((r, ri) => (
                      <tr key={ri} className="border-t" style={{ borderColor: 'var(--border)' }}>
                        {r.map((cell, ci) => (
                          <td key={ci} className="px-3 py-1.5">{cell === null ? 'NULL' : String(cell)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {!result.passed && result.expectedRows.length > 0 && (
              <div className="space-y-1">
                <div className="text-[11px] font-semibold" style={{ color: 'var(--muted)' }}>
                  Expected rows ({result.expectedRows.length}):
                </div>
                <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                  <table className="bb-table text-xs font-mono">
                    <tbody>
                      {result.expectedRows.map((r, ri) => (
                        <tr key={ri} className={ri > 0 ? 'border-t' : ''} style={{ borderColor: 'var(--border)' }}>
                          {r.map((cell, ci) => (
                            <td key={ci} className="px-3 py-1.5">{cell === null ? 'NULL' : String(cell)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
