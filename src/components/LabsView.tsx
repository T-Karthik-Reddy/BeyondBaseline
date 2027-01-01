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
  { id: 'ml', label: 'ML Playground', icon: <SlidersHorizontal size={14} />, note: 'Real 2-layer MLP trained in-browser with live Canvas decision boundary' },
  { id: 'transformer', label: 'Transformer Inspector', icon: <Sparkles size={14} />, note: 'Tiny deterministic 8-dim model illustrating exact attention, masking & KV-cache math' },
  { id: 'rag', label: 'RAG Playground', icon: <Search size={14} />, note: 'Client-side chunking, metadata filtering, BM25, TF-IDF cosine & Hybrid RRF' },
  { id: 'agent', label: 'Agent Failure Lab', icon: <Bot size={14} />, note: 'Scripted tool-calling state machine with fault injection & loop-guard toggles' },
  { id: 'ablation', label: 'Research & Ablations', icon: <FlaskConical size={14} />, note: 'Multi-seed controlled ablation runner with Markdown report export' },
  { id: 'stats', label: 'Statistics & Rigor', icon: <BarChart3 size={14} />, note: 'Bootstrap 95% CIs, paired McNemar test, p-hacking simulator, calibration reliability diagrams & A/B power analysis' },
  { id: 'robustness', label: 'Error, XAI & Fairness', icon: <ShieldCheck size={14} />, note: 'Confusion-matrix error slicer, permutation feature importance, perturbation flip rate & slice fairness audit' },
];

export const LabsView: React.FC = () => {
  const [active, setActive] = useState<LabId>('ml');
  const current = LABS.find((l) => l.id === active)!;

  return (
    <div className="max-w-7xl mx-auto px-4 py-6 space-y-5">
      <div className="space-y-1">
        <h1 className="text-xl font-bold flex items-center gap-2">
          <FlaskConical size={20} style={{ color: 'var(--accent)' }} /> Interactive Labs
        </h1>
        <p className="text-sm" style={{ color: 'var(--muted)' }}>
          Seven self-contained, zero-cost, offline-ready sandboxes. All math runs locally in your browser—no external API keys or hidden servers.
        </p>
      </div>

      <div className="flex gap-1.5 overflow-x-auto border-b pb-0" style={{ borderColor: 'var(--border)' }} role="tablist" aria-label="Interactive labs">
        {LABS.map((lab) => (
          <button
            key={lab.id}
            type="button"
            role="tab"
            aria-selected={active === lab.id}
            onClick={() => setActive(lab.id)}
            className="bb-tab text-xs font-medium px-3 py-2.5 flex items-center gap-1.5 cursor-pointer"
          >
            {lab.icon} {lab.label}
          </button>
        ))}
      </div>

      <p className="text-xs px-3 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--muted)' }}>
        {current.note}
      </p>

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
