import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Cloud,
  Code2,
  Compass,
  FlaskConical,
  LayoutDashboard,
  Medal,
  Moon,
  Search,
  Shuffle,
  Sun,
  Terminal,
  Trophy,
} from 'lucide-react';
import type { ProblemSummary } from '../types';
import { TRACKS } from './Ui';

export type PaletteRoute =
  | 'dashboard'
  | 'problems'
  | 'curriculum'
  | 'arena'
  | 'competitions'
  | 'labs'
  | 'practice';

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  problems: ProblemSummary[];
  isDark: boolean;
  onSelectProblem: (slug: string) => void;
  onNavigate: (route: PaletteRoute) => void;
  onRandomProblem: () => void;
  onToggleTheme: () => void;
  onOpenSync: () => void;
}

interface PaletteItem {
  id: string;
  group: 'Actions' | 'Routes' | 'Problems';
  title: string;
  subtitle: string;
  meta?: string;
  metaClass?: string;
  icon: React.ReactNode;
  run: () => void;
}

const ROUTE_ITEMS: { route: PaletteRoute; label: string; subtitle: string; icon: React.ReactNode }[] = [
  { route: 'dashboard', label: 'Dashboard', subtitle: 'Overview, progress ring & activity heatmap', icon: <LayoutDashboard size={15} /> },
  { route: 'problems', label: 'Problems', subtitle: 'Dense filterable problem catalog', icon: <Code2 size={15} /> },
  { route: 'curriculum', label: 'Curriculum', subtitle: 'Structured domain dependency map', icon: <Compass size={15} /> },
  { route: 'arena', label: 'Arena', subtitle: 'Multi-objective Pareto optimization contests', icon: <Trophy size={15} /> },
  { route: 'competitions', label: 'Competitions', subtitle: 'Weekly local rotation & honour-system board', icon: <Medal size={15} /> },
  { route: 'labs', label: 'Labs', subtitle: 'Interactive browser ML visualizers', icon: <FlaskConical size={15} /> },
  { route: 'practice', label: 'Practice', subtitle: 'Python & SQL drills and reference sheets', icon: <Terminal size={15} /> },
];

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  problems,
  isDark,
  onSelectProblem,
  onNavigate,
  onRandomProblem,
  onToggleTheme,
  onOpenSync,
}) => {
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      setQuery('');
      setActiveIndex(0);
      if (!dialog.open) {
        dialog.showModal();
      }
      requestAnimationFrame(() => inputRef.current?.focus());
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const items = useMemo<PaletteItem[]>(() => {
    const q = query.trim().toLowerCase();
    const out: PaletteItem[] = [];

    const actions: PaletteItem[] = [
      {
        id: 'action-random',
        group: 'Actions',
        title: 'Random problem',
        subtitle: 'Jump straight into a random workspace',
        meta: 'Action',
        icon: <Shuffle size={15} />,
        run: () => {
          onClose();
          onRandomProblem();
        },
      },
      {
        id: 'action-theme',
        group: 'Actions',
        title: isDark ? 'Switch to light theme' : 'Switch to dark theme',
        subtitle: isDark ? 'Warm archival paper (#FAFAF7)' : 'Deep carbon ink (#0B0F14)',
        meta: 'Theme',
        icon: isDark ? <Sun size={15} /> : <Moon size={15} />,
        run: () => {
          onToggleTheme();
          onClose();
        },
      },
      {
        id: 'action-sync',
        group: 'Actions',
        title: 'Open GitHub Sync',
        subtitle: 'Configure BYO-GitHub backup, export & settings',
        meta: 'Sync',
        icon: <Cloud size={15} />,
        run: () => {
          onClose();
          onOpenSync();
        },
      },
    ];

    const routes: PaletteItem[] = ROUTE_ITEMS.map((r) => ({
      id: `route-${r.route}`,
      group: 'Routes',
      title: r.label,
      subtitle: r.subtitle,
      meta: 'Route',
      icon: r.icon,
      run: () => {
        onNavigate(r.route);
        onClose();
      },
    }));

    const matchesQuery = (hay: string) => !q || hay.toLowerCase().includes(q);

    for (const r of routes) {
      if (matchesQuery(`${r.title} ${r.subtitle} route navigate`)) out.push(r);
    }

    for (const a of actions) {
      if (matchesQuery(`${a.title} ${a.subtitle} action`)) out.push(a);
    }

    const matchedProblems = problems
      .filter((p) =>
        matchesQuery(
          `${p.title} ${p.slug} ${p.track} ${TRACKS[p.track].label} ${p.domain} ${p.difficulty} ${p.tags.join(' ')}`
        )
      )
      .slice(0, q ? 40 : 12);

    for (const p of matchedProblems) {
      out.push({
        id: `prob-${p.slug}`,
        group: 'Problems',
        title: p.title,
        subtitle: `${TRACKS[p.track].label} · ${p.domain}`,
        meta: p.difficulty,
        metaClass: `bb-diff-${p.difficulty}`,
        icon: <BookOpen size={15} />,
        run: () => {
          onSelectProblem(p.slug);
          onClose();
        },
      });
    }

    return out;
  }, [query, problems, isDark, onClose, onNavigate, onOpenSync, onRandomProblem, onSelectProblem, onToggleTheme]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    const el = listRef.current?.querySelector<HTMLButtonElement>(`[data-idx="${activeIndex}"]`);
    el?.scrollIntoView({ block: 'nearest' });
  }, [activeIndex]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIndex((prev) => (items.length === 0 ? 0 : (prev + 1) % items.length));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIndex((prev) => (items.length === 0 ? 0 : (prev - 1 + items.length) % items.length));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const target = items[activeIndex];
      if (target) target.run();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    }
  };

  let lastGroup = '';

  return (
    <dialog
      ref={dialogRef}
      aria-label="Command palette"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
      onKeyDown={handleKeyDown}
      className="max-w-[640px] w-full p-0"
      style={{
        display: open ? 'flex' : undefined,
        flexDirection: 'column',
        maxHeight: 'min(80vh, 560px)',
        background: 'var(--surface)',
        border: '1px solid var(--border-strong)',
        borderRadius: '6px',
        color: 'var(--text)',
      }}
    >
      <div
        className="flex items-center gap-2.5 px-3.5 h-12 border-b shrink-0"
        style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
      >
        <Search size={16} style={{ color: 'var(--muted)' }} className="shrink-0" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search problems, slugs, tracks, domains, or actions..."
          aria-label="Search commands and problems"
          className="flex-1 bg-transparent outline-none text-[14px]"
          style={{ color: 'var(--text)' }}
        />
        <kbd
          className="font-mono text-xs px-1.5 py-0.5 border rounded-[4px] shrink-0"
          style={{ borderColor: 'var(--border)', color: 'var(--muted)', background: 'var(--surface-2)' }}
        >
          Esc
        </kbd>
      </div>

      <div ref={listRef} className="flex-1 min-h-0 overflow-y-auto py-1.5" role="listbox" aria-label="Results">
        {items.length === 0 ? (
          <div className="px-4 py-8 text-center text-xs" style={{ color: 'var(--muted)' }}>
            No matching problems, routes, or actions for &ldquo;{query}&rdquo;.
          </div>
        ) : (
          items.map((item, idx) => {
            const showHeader = item.group !== lastGroup;
            lastGroup = item.group;
            const active = idx === activeIndex;
            return (
              <React.Fragment key={item.id}>
                {showHeader && (
                  <div
                    className="px-3.5 pt-2.5 pb-1 text-xs font-medium uppercase tracking-wider"
                    style={{ color: 'var(--muted)' }}
                  >
                    {item.group}
                  </div>
                )}
                <button
                  type="button"
                  data-idx={idx}
                  role="option"
                  aria-selected={active}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={item.run}
                  className="w-full flex items-center gap-3 px-3.5 py-2 text-left cursor-pointer border-l-2"
                  style={{
                    background: active ? 'var(--surface-2)' : 'transparent',
                    borderLeftColor: active ? 'var(--accent)' : 'transparent',
                    color: 'var(--text)',
                  }}
                >
                  <span style={{ color: active ? 'var(--accent)' : 'var(--muted)' }} className="shrink-0">
                    {item.icon}
                  </span>
                  <span className="flex-1 min-w-0">
                    <span className="block text-[13px] font-medium truncate">{item.title}</span>
                    <span className="block text-xs truncate" style={{ color: 'var(--muted)' }}>
                      {item.subtitle}
                    </span>
                  </span>
                  {item.meta && (
                    <span
                      className={`font-mono text-xs shrink-0 ${item.metaClass || ''}`}
                      style={item.metaClass ? undefined : { color: 'var(--muted)' }}
                    >
                      {item.meta}
                    </span>
                  )}
                  <ArrowRight
                    size={13}
                    className="shrink-0"
                    style={{ color: active ? 'var(--accent)' : 'var(--border-strong)' }}
                  />
                </button>
              </React.Fragment>
            );
          })
        )}
      </div>

      <div
        className="flex items-center justify-between gap-3 px-3.5 h-9 border-t text-xs shrink-0"
        style={{ borderColor: 'var(--border)', background: 'var(--surface-2)', color: 'var(--muted)' }}
      >
        <div className="flex items-center gap-3">
          <span>
            <kbd className="font-mono">↑↓</kbd> navigate
          </span>
          <span>
            <kbd className="font-mono">↵</kbd> open
          </span>
          <span>
            <kbd className="font-mono">Esc</kbd> close
          </span>
        </div>
        <span className="font-mono tabular-nums">{items.length} shown</span>
      </div>
    </dialog>
  );
};
