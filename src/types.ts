export type Track = 'gym' | 'simulator' | 'design' | 'arena' | 'compare' | 'paper';
export type Difficulty = 'easy' | 'medium' | 'hard' | 'expert';
export type AiPolicy = 'closed-book' | 'hybrid' | 'ai-allowed';
export type ThemePref = 'system' | 'light' | 'dark';

export interface DiagnosisItem {
  id: string;
  label: string;
  file: string;
  distractor?: boolean;
}

export interface ConstraintShiftSpec {
  trigger: 'after_base_pass';
  title: string;
  description: string;
  max_cache_size?: number;
}

export interface DesignAssumption {
  label: string;
  value: string;
}

export interface DesignField {
  id: string;
  label: string;
  unit: string;
  expected: number;
  tolerance_pct: number;
  formula: string;
}

export interface DesignTradeoff {
  id: string;
  prompt: string;
  options: { id: string; label: string }[];
  correct_option: string;
  explanation: string;
  wrong_hint?: string;
}

export interface ParetoReferencePoint {
  id: string;
  label: string;
  x: number;
  y: number;
  latencyRatio: number;
  tier: 'baseline' | 'reference';
}

export interface ParetoConfig {
  xKey: string;
  xLabel: string;
  yKey: string;
  yLabel: string;
  xMin: number;
  xMax: number;
  xLog?: boolean;
  yMin: number;
  yMax: number;
  goldXMax: number;
  goldYMin: number;
  references: ParetoReferencePoint[];
}

export type VisualizerKind =
  | 'gradient-flow'
  | 'bias-variance'
  | 'loss-landscape'
  | 'pr-threshold'
  | 'token-boundaries';

export interface ConceptVisualizerProps {
  kind: VisualizerKind;
  compact?: boolean;
}

export interface DataPreviewResult {
  ok: boolean;
  columns: string[];
  dtypes: Record<string, string>;
  rows: Record<string, unknown>[];
  shape: [number, number];
  missingPct: Record<string, number>;
  classBalance?: Record<string, number>;
  note?: string;
  error?: string;
}

export interface DesignSpec {
  assumptions: DesignAssumption[];
  fields: DesignField[];
  tradeoff_question: DesignTradeoff;
}

export interface Problem {
  slug: string;
  title: string;
  track: Track;
  domain: string;
  difficulty: Difficulty;
  ai_policy: AiPolicy;
  hardware: 'cpu' | 'gpu-optional';
  packages: string[];
  seed: number;
  time_limit_ms: number;
  estimated_minutes: number;
  tags: string[];
  entry_file: string;
  diagnosis_file?: string;
  diagnosis_items?: DiagnosisItem[];
  constraint_shift?: ConstraintShiftSpec;
  pareto_config?: ParetoConfig;
  visualizer?: VisualizerKind;
  dataset_preview?: { columns: string[]; sample_code?: string; description: string };
  summary: string;
  statement: string;
  hints: string;
  editorial: string;
  workspace: Record<string, string>;
  extractCode: string | null;
  gradeCode: string | null;
  referenceFiles: Record<string, string>;
  mutants: Record<string, Record<string, string>>;
  designSpec: DesignSpec | null;
}

/** What the lists need. Everything else is loaded when a problem is opened. */
export type ProblemSummary = Pick<
  Problem,
  'slug' | 'title' | 'track' | 'domain' | 'difficulty' | 'ai_policy' | 'estimated_minutes' | 'tags' | 'summary'
>;

export interface CheckResult {
  id: string;
  name: string;
  passed: boolean;
  message: string;
}

export interface DiagnosisResult {
  refPassed: boolean;
  refError?: string;
  killedCount: number;
  totalMutants: number;
  killRate: number;
  mutants: { id: string; killed: boolean; detail: string }[];
  checklistScore?: number;
  checklistTotal?: number;
}

export interface ComparisonColumn {
  key: string;
  label: string;
  /** An interval column names the keys that hold its ends. */
  kind: 'bar' | 'number' | 'interval' | 'text';
  low?: string;
  high?: string;
  digits?: number;
  limit?: number;
  /** The value that fills a bar. Set the same one on bars that should be compared. */
  max?: number;
}

/** A results table that Model Comparison and Research Papers graders return with the result. */
export interface ComparisonTable {
  /** Heading of the first column. */
  row_label?: string;
  /** Shown above the table in place of the chosen model. */
  note?: string;
  columns: ComparisonColumn[];
  rows: { name: string; values: Record<string, number | string | null> }[];
  chosen: string | null;
}

/** A write-up of your own solution, kept with your progress. */
export interface PostedSolution {
  id: string;
  title: string;
  /** Markdown. */
  body: string;
  files: Record<string, string>;
  score: number;
  postedAt: string;
}

export interface GradeResult {
  passed: boolean;
  score: number;
  summary: string;
  checks: CheckResult[];
  metrics: Record<string, number | string | boolean>;
  stdout?: string;
  stderr?: string;
  elapsedMs?: number;
  refElapsedMs?: number;
  relativeSpeed?: number;
  heapMb?: number;
  timedOut?: boolean;
  cancelled?: boolean;
  base_passed?: boolean;
  constraint_shift_triggered?: boolean;
  diagnosis?: DiagnosisResult;
  comparison?: ComparisonTable;
  source?: 'pyodide' | 'design-calc' | 'colab-kaggle';
  attemptSeed?: number;
}

export interface ReproducibilityMetadata {
  seed: number;
  artifactHash: string;
  runtimeLabel: string;
  packages: string[];
  pythonVersion?: string;
}

export interface SubmissionRecord {
  id: string;
  problemSlug: string;
  timestamp: string;
  status: 'passed' | 'failed';
  score: number;
  summary: string;
  elapsedMs?: number;
  relativeSpeed?: number;
  diagnosisKillRate?: number;
  metrics?: Record<string, number | string | boolean>;
  source: 'pyodide' | 'design-calc' | 'colab-kaggle';
  assisted?: boolean;
  reproducibility?: ReproducibilityMetadata;
}

export interface ProblemProgress {
  slug: string;
  status: 'unstarted' | 'attempted' | 'solved';
  bestScore: number;
  attempts: number;
  bookmarked: boolean;
  notes: string;
  updatedAt?: string;
  lastAttemptAt?: string;
  solvedAt?: string;
  nextReviewAt?: string;
  bestMetrics?: Record<string, number | string | boolean>;
  diagnosisChecked?: string[];
  hintsRevealed?: number;
  assisted?: boolean;
  solutions?: PostedSolution[];
  /** Ids of deleted posts, so a sync with another device does not bring them back. */
  deletedSolutions?: string[];
}

export interface GitHubSyncConfig {
  mode: 'repo' | 'gist';
  token: string;
  owner: string;
  repo: string;
  branch: string;
  filePath: string;
  gistId: string;
  autoSync: boolean;
  lastSyncedAt?: string;
  lastStatus?: string;
}

export interface AppSettings {
  theme: ThemePref;
  pyodideIndexUrl: string;
  timeoutMultiplier: number;
  github: GitHubSyncConfig;
}

export interface EloEntry {
  id: string;
  timestamp: string;
  problemSlug: string;
  track: Track;
  ratingBefore: number;
  ratingAfter: number;
  delta: number;
  tier: 'Bronze' | 'Silver' | 'Gold' | 'Platinum';
  score: number;
}

export interface ExperimentRecord {
  id: string;
  labType: 'ml-playground' | 'ablation' | 'statistics' | 'rag' | 'agent' | 'transformer';
  title: string;
  timestamp: string;
  seed: number;
  config: Record<string, unknown>;
  metrics: Record<string, number | string | boolean>;
  notes?: string;
}

export interface FlashcardProgress {
  cardId: string;
  intervalDays: number;
  easeFactor: number;
  repetitions: number;
  dueAt: string;
  lastReviewedAt: string;
}

export interface ProjectWorkspace {
  id: string;
  title: string;
  description: string;
  updatedAt: string;
  files: Record<string, string>;
  entryFile: string;
  packages: string[];
  lastOutput?: {
    stdout: string;
    stderr: string;
    elapsedMs: number;
    seed: number;
    artifactHash: string;
  };
}

export interface InterviewSession {
  id: string;
  timestamp: string;
  mode: AiPolicy;
  durationSec: number;
  elapsedSec: number;
  items: {
    kind: 'triage' | 'problem' | 'drill';
    id: string;
    title: string;
    score: number;
    maxScore: number;
  }[];
  totalScore: number;
}

export type DrillKind = 'sql-ml' | 'python-ml';

export interface DrillItem {
  slug: string;
  title: string;
  kind: DrillKind;
  difficulty: Difficulty;
  domain: string;
  packages: string[];
  seed: number;
  time_limit_ms: number;
  summary: string;
  promptMarkdown: string;
  schemaPreview?: {
    table: string;
    columns: { name: string; type: string }[];
    sampleRows: Record<string, unknown>[];
  }[];
  starterCode: string;
  referenceCode: string;
  extractCode: string;
  gradeCode: string;
  editorialMarkdown: string;
}

export interface ExportBundle {
  schemaVersion: 1 | 2;
  exportedAt: string;
  progress: Record<string, ProblemProgress>;
  workspaces: Record<string, Record<string, string>>;
  submissions: SubmissionRecord[];
  experiments?: ExperimentRecord[];
  flashcards?: Record<string, FlashcardProgress>;
  projects?: ProjectWorkspace[];
  interviews?: InterviewSession[];
  eloHistory?: EloEntry[];
  drillProgress?: Record<string, ProblemProgress>;
}
