import React, { useState } from 'react';
import { BarChart3, Bot, FlaskConical, Search, ShieldCheck, SlidersHorizontal, Sparkles } from 'lucide-react';
import { MlPlayground } from '../labs/MlPlayground';
import { TransformerInspector } from '../labs/TransformerInspector';
import { RagPlayground } from '../labs/RagPlayground';
import { AgentFailureLab } from '../labs/AgentFailureLab';
import { AblationLab } from '../labs/AblationLab';
import { StatsLab } from '../labs/StatsLab';
import { RobustnessLab } from '../labs/RobustnessLab';

type LabId = 'ml' | 'transformer' | 'rag' | 'agent' | 'ablation' | 'stats' | 'robustness';

const LABS: { id: LabId; label: string; icon: React.ReactNode; note: string }[] = [
  { id: 'ml', label: 'ML Playground', icon: <SlidersHorizontal size={14} />, note: 'Real 2-layer MLP trained in-browser with live Canvas decision boundary.' },
  { id: 'transformer', label: 'Transformer Inspector', icon: <Sparkles size={14} />, note: 'Tiny deterministic 8-dim model illustrating exact attention, masking & KV-cache math.' },
  { id: 'rag', label: 'RAG Playground', icon: <Search size={14} />, note: 'Client-side chunking, metadata filtering, BM25, TF-IDF cosine & Hybrid RRF.' },
  { id: 'agent', label: 'Agent Failure Lab', icon: <Bot size={14} />, note: 'Scripted tool-calling state machine with fault injection & loop-guard toggles.' },
  { id: 'ablation', label: 'Research & Ablations', icon: <FlaskConical size={14} />, note: 'Multi-seed controlled ablation runner with Markdown report export.' },
  { id: 'stats', label: 'Statistics & Rigor', icon: <BarChart3 size={14} />, note: 'Bootstrap 95% CIs, paired McNemar test, p-hacking simulator, calibration reliability diagrams & A/B power analysis.' },
  { id: 'robustness', label: 'Error, XAI & Fairness', icon: <ShieldCheck size={14} />, note: 'Confusion-matrix error slicer, permutation feature importance, perturbation flip rate & slice fairness audit.' },
];

export const LabsView: React.FC = () => {
  const [active, setActive] = useState<LabId>('ml');
  const current = LABS.find((l) => l.id === active)!;
  const currentIndex = LABS.findIndex((l) => l.id === active) + 1;

  return (
    <div className="max-w-[1360px] mx-auto px-6 py-6 space-y-5">
      {/* Instrument header */}
      <header
        className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 border-b pb-4"
        style={{ borderColor: 'var(--border)' }}
      >
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider" style={{ color: 'var(--muted)' }}>
            <FlaskConical size={14} style={{ color: 'var(--accent)' }} />
            <span>Sandboxes</span>
          </div>
          <h1 className="text-[20px] font-semibold tracking-tight leading-[26px]" style={{ color: 'var(--text)' }}>
            Interactive labs
          </h1>
          <p className="text-[13px] leading-[19px]" style={{ color: 'var(--muted)' }}>
            Seven self-contained, offline-ready sandboxes. All math runs locally in your browser with no external API keys or servers.
          </p>
        </div>
        <div className="font-mono text-xs tabular-nums shrink-0" style={{ color: 'var(--muted)' }}>
          {LABS.length} labs · Active {String(currentIndex).padStart(2, '0')}/{String(LABS.length).padStart(2, '0')} · Local runtime
        </div>
      </header>

      {/* Flat hairline tab bar */}
      <div
        className="flex gap-1 overflow-x-auto border-b"
        style={{ borderColor: 'var(--border)' }}
        role="tablist"
        aria-label="Interactive labs"
      >
        {LABS.map((lab) => {
          const isActive = active === lab.id;
          return (
            <button
              key={lab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => setActive(lab.id)}
              className="bb-tab text-xs font-medium px-3 py-2.5 flex items-center gap-1.5 cursor-pointer shrink-0 whitespace-nowrap"
              style={{
                borderBottom: isActive ? '2px solid var(--accent)' : '2px solid transparent',
                color: isActive ? 'var(--text)' : 'var(--muted)',
              }}
            >
              {lab.icon}
              <span>{lab.label}</span>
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
          <span
            className="font-mono font-semibold tabular-nums shrink-0"
            style={{ color: 'var(--text)' }}
          >
            LAB {String(currentIndex).padStart(2, '0')}
          </span>
          <span aria-hidden="true" style={{ color: 'var(--border-strong)' }}>|</span>
          <span className="truncate sm:whitespace-normal">{current.note}</span>
        </div>
        <span className="font-mono text-xs shrink-0 hidden md:inline" style={{ color: 'var(--muted)' }}>
          OFFLINE
        </span>
      </div>

      {/* Mounted lab panels (preserved state across switches) */}
      <div hidden={active !== 'ml'}><MlPlayground /></div>
      <div hidden={active !== 'transformer'}><TransformerInspector /></div>
      <div hidden={active !== 'rag'}><RagPlayground /></div>
      <div hidden={active !== 'agent'}><AgentFailureLab /></div>
      <div hidden={active !== 'ablation'}><AblationLab /></div>
      <div hidden={active !== 'stats'}><StatsLab /></div>
      <div hidden={active !== 'robustness'}><RobustnessLab /></div>
    </div>
  );
};
