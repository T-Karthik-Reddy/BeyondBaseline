export type Track = 'gym' | 'simulator' | 'design' | 'arena';
export type Difficulty = 'easy' | 'medium' | 'hard' | 'expert';
export type AiPolicy = 'closed-book' | 'hybrid' | 'ai-allowed';
export type ThemePref = 'system' | 'light' | 'dark';

export interface DiagnosisItem {
  id: string;
  label: string;
  file: string;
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
  timedOut?: boolean;
  base_passed?: boolean;
  constraint_shift_triggered?: boolean;
  diagnosis?: DiagnosisResult;
  source?: 'pyodide' | 'design-calc' | 'colab-kaggle';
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
}

export interface ProblemProgress {
  slug: string;
  status: 'unstarted' | 'attempted' | 'solved';
  bestScore: number;
  attempts: number;
  bookmarked: boolean;
  notes: string;
  lastAttemptAt?: string;
  solvedAt?: string;
  nextReviewAt?: string;
  bestMetrics?: Record<string, number | string | boolean>;
  diagnosisChecked?: string[];
  hintsRevealed?: number;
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

export interface ExportBundle {
  schemaVersion: 1;
  exportedAt: string;
  progress: Record<string, ProblemProgress>;
  workspaces: Record<string, Record<string, string>>;
  submissions: SubmissionRecord[];
}
