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

const TABS: { id: PracticeTab; label: string; icon: React.ReactNode }[] = [
  { id: 'triage', label: '60s Triage Drills', icon: <Timer size={14} /> },
  { id: 'sql', label: 'SQL-for-ML', icon: <Database size={14} /> },
  { id: 'python', label: 'Python-for-ML', icon: <Terminal size={14} /> },
  { id: 'scratchpad', label: 'Scratchpad', icon: <FolderCode size={14} /> },
  { id: 'datasets', label: 'Dataset Gen', icon: <FileSpreadsheet size={14} /> },
  { id: 'interview', label: 'Interview Simulator', icon: <ClipboardCheck size={14} /> },
  { id: 'flashcards', label: 'Flashcards (SM-2)', icon: <Layers size={14} /> },
  { id: 'formulas', label: 'Formulas', icon: <BookOpen size={14} /> },
  { id: 'cheatsheets', label: 'Cheat Sheets', icon: <Code2 size={14} /> },
];

export const PracticeView: React.FC<PracticeViewProps> = ({
  problems,
  progressMap,
  pyodideIndexUrl,
  onOpenProblem,
}) => {
  const [active, setActive] = useState<PracticeTab>('triage');

  return (
    <div className="max-w-7xl mx-auto px-4 py-6 space-y-5">
      <div className="space-y-1">
        <h1 className="text-xl font-bold flex items-center gap-2">
          <Timer size={20} style={{ color: 'var(--accent)' }} /> Practice, Interview &amp; Reference
        </h1>
        <p className="text-sm" style={{ color: 'var(--muted)' }}>
          Diagnostic triage, SQL/Python drills, local scratchpad, dataset generator, mock interviews, SM-2 flashcards, formulas, and cheat sheets—100% offline.
        </p>
      </div>

      <div className="flex gap-1.5 overflow-x-auto border-b" style={{ borderColor: 'var(--border)' }} role="tablist" aria-label="Practice and reference tabs">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={active === t.id}
            onClick={() => setActive(t.id)}
            className="bb-tab text-xs font-medium px-3 py-2.5 flex items-center gap-1.5 cursor-pointer"
          >
            {t.icon} {t.label}
          </button>
        ))}
      </div>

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
