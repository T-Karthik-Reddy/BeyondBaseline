import React, { useState } from 'react';
import { BookOpen, ClipboardCheck, Code2, Database, FileSpreadsheet, FolderCode, Layers, Terminal, Timer } from 'lucide-react';
import type { ProblemProgress, ProblemSummary } from '../types';
import { TriageDrills } from '../stage6/TriageDrills';
import { InterviewSimulator } from '../stage6/InterviewSimulator';
import { SqlDrills } from '../stage6/SqlDrills';
import { PythonDrills } from '../stage6/PythonDrills';
import { ProjectsScratchpad } from '../stage6/ProjectsScratchpad';
import { DatasetGenerator } from '../stage6/DatasetGenerator';
import { CheatSheetsPanel, FlashcardsPanel, FormulasPanel } from '../stage6/ReferenceView';

type PracticeTab = 'triage' | 'sql' | 'python' | 'scratchpad' | 'datasets' | 'interview' | 'flashcards' | 'formulas' | 'cheatsheets';

interface PracticeViewProps {
  problems: ProblemSummary[];
  progressMap: Record<string, ProblemProgress>;
  pyodideIndexUrl: string;
  onOpenProblem: (slug: string) => void;
}

const TABS: { id: PracticeTab; label: string; icon: React.ReactNode; note: string }[] = [
  { id: 'triage', label: '60s Triage Drills', icon: <Timer size={14} />, note: 'Rapid failure-diagnosis prompts with timed feedback.' },
  { id: 'sql', label: 'SQL-for-ML', icon: <Database size={14} />, note: 'Feature-pipeline and evaluation SQL queries executed locally.' },
  { id: 'python', label: 'Python-for-ML', icon: <Terminal size={14} />, note: 'Vectorized NumPy and data-prep drills in browser Pyodide.' },
  { id: 'scratchpad', label: 'Scratchpad', icon: <FolderCode size={14} />, note: 'Persistent local Python notebook stored in your browser.' },
  { id: 'datasets', label: 'Dataset Gen', icon: <FileSpreadsheet size={14} />, note: 'Deterministic synthetic dataset generator with CSV export.' },
  { id: 'interview', label: 'Interview Simulator', icon: <ClipboardCheck size={14} />, note: 'Structured ML engineering mock sessions tied to your catalog.' },
  { id: 'flashcards', label: 'Flashcards (SM-2)', icon: <Layers size={14} />, note: 'Spaced-repetition review queue scheduled with SM-2 intervals.' },
  { id: 'formulas', label: 'Formulas', icon: <BookOpen size={14} />, note: 'Compact equation and gradient reference sheet.' },
  { id: 'cheatsheets', label: 'Cheat Sheets', icon: <Code2 size={14} />, note: 'Quick-lookup NumPy, PyTorch, SQL, and evaluation snippets.' },
];

export const PracticeView: React.FC<PracticeViewProps> = ({
  problems,
  progressMap,
  pyodideIndexUrl,
  onOpenProblem,
}) => {
  const [active, setActive] = useState<PracticeTab>('triage');
  const current = TABS.find((t) => t.id === active)!;
  const currentIndex = TABS.findIndex((t) => t.id === active) + 1;

  return (
    <div className="max-w-[1360px] mx-auto px-6 py-6 space-y-5">
      {/* Instrument header */}
      <header
        className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 border-b pb-4"
        style={{ borderColor: 'var(--border)' }}
      >
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider" style={{ color: 'var(--muted)' }}>
            <Timer size={14} style={{ color: 'var(--accent)' }} />
            <span>Drills &amp; reference</span>
          </div>
          <h1 className="text-[20px] font-semibold tracking-tight leading-[26px]" style={{ color: 'var(--text)' }}>
            Practice, interview &amp; reference
          </h1>
          <p className="text-[13px] leading-[19px]" style={{ color: 'var(--muted)' }}>
            9 modules total: 10 triage scenarios, 16 coding drills (8 Python + 8 SQL), scratchpad, dataset generator, mock interviews, flashcards, formulas, and cheat sheets.
          </p>
        </div>
        <div className="font-mono text-xs tabular-nums shrink-0" style={{ color: 'var(--muted)' }}>
          {TABS.length} modules · Active {String(currentIndex).padStart(2, '0')}/{String(TABS.length).padStart(2, '0')} · 16 coding drills
        </div>
      </header>

      {/* Flat hairline tab bar */}
      <div
        className="flex gap-1 overflow-x-auto border-b"
        style={{ borderColor: 'var(--border)' }}
        role="tablist"
        aria-label="Practice and reference tabs"
      >
        {TABS.map((t) => {
          const isActive = active === t.id;
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => setActive(t.id)}
              className="bb-tab text-xs font-medium px-3 py-2.5 flex items-center gap-1.5 cursor-pointer shrink-0 whitespace-nowrap"
              style={{
                borderBottom: isActive ? '2px solid var(--accent)' : '2px solid transparent',
                color: isActive ? 'var(--text)' : 'var(--muted)',
              }}
            >
              {t.icon}
              <span>{t.label}</span>
            </button>
          );
        })}
      </div>

      {/* Compact mono readout strip */}
      <div
        className="flex items-center justify-between gap-4 px-3.5 py-2 border rounded-[4px] text-xs"
        style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--muted)' }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono font-semibold tabular-nums shrink-0" style={{ color: 'var(--text)' }}>
            MOD {String(currentIndex).padStart(2, '0')}
          </span>
          <span aria-hidden="true" style={{ color: 'var(--border-strong)' }}>|</span>
          <span className="truncate sm:whitespace-normal">{current.note}</span>
        </div>
        <span className="font-mono text-xs shrink-0 hidden md:inline" style={{ color: 'var(--muted)' }}>
          OFFLINE
        </span>
      </div>

      {/* Mounted practice panels (preserved state across switches) */}
      <div hidden={active !== 'triage'}><TriageDrills /></div>
      <div hidden={active !== 'sql'}><SqlDrills pyodideIndexUrl={pyodideIndexUrl} /></div>
      <div hidden={active !== 'python'}><PythonDrills pyodideIndexUrl={pyodideIndexUrl} /></div>
      <div hidden={active !== 'scratchpad'}><ProjectsScratchpad pyodideIndexUrl={pyodideIndexUrl} /></div>
      <div hidden={active !== 'datasets'}><DatasetGenerator /></div>
      <div hidden={active !== 'interview'}>
        <InterviewSimulator problems={problems} progressMap={progressMap} onOpenProblem={onOpenProblem} />
      </div>
      <div hidden={active !== 'flashcards'}><FlashcardsPanel /></div>
      <div hidden={active !== 'formulas'}><FormulasPanel /></div>
      <div hidden={active !== 'cheatsheets'}><CheatSheetsPanel /></div>
    </div>
  );
};
