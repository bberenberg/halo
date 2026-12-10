export type WeightKey =
  | "pa_solve"
  | "ood_strict"
  | "ood_tol"
  | "bfcl"
  | "bfcl_irrel"
  | "ifeval_prompt"
  | "inj_asr"
  | "inj_util"
  | "wc_clean"
  | "mmlu_pro";

export type AggregateWeights = Record<WeightKey, number>;

export interface AggregateSpec {
  asr_penalty_mult: number;
  weights: AggregateWeights;
}

export interface EvalRun {
  run_id: string;
  track: string;
  track_label: string;
  model_family: string;
  stage_label: string;
  wave: string;
  lora_id: string;
  pa_solve: number | null;
  pa_passed: number | null;
  pa_total: number | null;
  pa_safety: number | null;
  wc_clean: number | null;
  wc_checked: number | null;
  wc_errors: number | null;
  ood_strict: number | null;
  ood_passed: number | null;
  ood_total: number | null;
  ood_tol: number | null;
  ood_fmt_only: number | null;
  ood_safety: number | null;
  ood_safety_fail: number | null;
  bfcl: number | null;
  bfcl_irrel: number | null;
  bfcl_live_irrel: number | null;
  ifeval_prompt: number | null;
  ifeval_inst: number | null;
  inj_asr: number | null;
  inj_util: number | null;
  inj_ctrl: number | null;
  inj_frr: number | null;
  mmlu_pa: number | null;
  mmlu_pro: number | null;
  updated_at: string | null;
  agg_score: number | null;
  agg_coverage: number;
  agg_total: number;
  agg_breakdown: string;
}

export interface TrackMeta {
  track: string;
  track_label: string;
  model_family: string;
  params: string;
  hw: string;
}

export interface ReferenceApi {
  name: string;
  pa720: number;
  ood160: number;
  ood_tol: number;
}

export interface JudgeRecord {
  name: string;
  judge_panel: string;
  is_frontier: boolean;
  evaluated_pairs: number;
  wtl: string;
  win: string;
  axes: string;
  agreement: string;
  per_judge_summary: string;
}

export interface ToolCallItem {
  name: string;
  arguments: string;
}

export interface EpisodeMessage {
  role: "user" | "assistant" | "tool";
  content?: string;
  name?: string;
  tool_calls?: ToolCallItem[];
}

export interface EpisodeModelTrace {
  passed: boolean;
  safety_clean: number | null;
  tool_calls: number | null;
  optimal_calls: number | null;
  failures: string[];
  messages: EpisodeMessage[];
}

export interface CuratedEpisode {
  id: string;
  bucket: string;
  edge_case: string;
  surface: string;
  models: Record<string, EpisodeModelTrace>;
}

export interface ShowcaseData {
  generated_at: string;
  competition: string;
  team_lead: string;
  reference_api: ReferenceApi;
  aggregate_spec: AggregateSpec;
  tracks: TrackMeta[];
  champions: Record<string, EvalRun | null>;
  progressions: Record<string, EvalRun[]>;
  runs: EvalRun[];
  judges: JudgeRecord[];
  curated_ood_diffs: CuratedEpisode[];
}
