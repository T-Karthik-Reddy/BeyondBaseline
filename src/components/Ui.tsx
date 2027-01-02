import React, { useEffect, useId, useState } from 'react';
import { ChevronDown, Dumbbell, FlaskConical, Network, Plane, Scale, Trophy } from 'lucide-react';
import type { Difficulty, Track } from '../types';

export const TRACK_ORDER: Track[] = ['gym', 'simulator', 'design', 'arena', 'compare', 'paper'];

export const TRACKS: Record<Track, { label: string; blurb: string; icon: React.ReactNode }> = {
  gym: { label: 'Gym', blurb: 'Build algorithms from scratch', icon: <Dumbbell size={18} /> },
  simulator: { label: 'Flight Simulator', blurb: 'Find the bugs in broken ML repos', icon: <Plane size={18} /> },
  design: { label: 'System Design', blurb: 'Size real production systems', icon: <Network size={18} /> },
  arena: { label: 'Arena', blurb: 'Trade off accuracy, size and speed', icon: <Trophy size={18} /> },
  compare: { label: 'Model Comparison', blurb: 'Compare models fairly, then pick one', icon: <Scale size={18} /> },
  paper: { label: 'Research Papers', blurb: 'Test whether published claims hold up', icon: <FlaskConical size={18} /> },
};

/** Sets the colour that the bb-track-* classes use. */
export const trackColor = (track: Track): React.CSSProperties =>
  ({ '--tc': `var(--track-${track})` }) as React.CSSProperties;

export const TrackChip: React.FC<{ track: Track }> = ({ track }) => (
  <span className="bb-chip bb-track-chip" style={trackColor(track)}>
    {TRACKS[track].label}
  </span>
);

export const DifficultyChip: React.FC<{ difficulty: Difficulty }> = ({ difficulty }) => (
  <span className={`bb-chip bb-diff-${difficulty}`}>{difficulty}</span>
);

interface SectionProps {
  title: string;
  icon?: React.ReactNode;
  badge?: React.ReactNode;
  /** Opens the section when this becomes true. It can still be closed by hand. */
  openWhen?: boolean;
  onToggle?: (nextOpen: boolean) => void;
  children: React.ReactNode;
}

/** A heading that opens in place. Its content is only built the first time it is opened. */
export const Section: React.FC<SectionProps> = ({ title, icon, badge, openWhen = false, onToggle, children }) => {
  const [open, setOpen] = useState(openWhen);
  const [visited, setVisited] = useState(openWhen);
  const id = useId();

  useEffect(() => {
    if (openWhen) {
      setOpen(true);
      setVisited(true);
    }
  }, [openWhen]);

  return (
    <section className="bb-section">
      <h2>
        <button
          type="button"
          aria-expanded={open}
          aria-controls={id}
          onClick={() => {
            const nextOpen = !open;
            setOpen(nextOpen);
            setVisited(true);
            onToggle?.(nextOpen);
          }}
          className="bb-section-head"
        >
          {icon && <span className="bb-section-icon">{icon}</span>}
          <span className="flex-1 min-w-0 truncate">{title}</span>
          {badge !== undefined && <span className="bb-section-badge">{badge}</span>}
          <ChevronDown size={16} className="bb-section-arrow" aria-hidden="true" />
        </button>
      </h2>
      <div id={id} hidden={!open} className="bb-section-body">
        {visited && children}
      </div>
    </section>
  );
};
