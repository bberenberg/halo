import type { AggregateWeights, EvalRun } from "../types/showcase";
import { TRACK_COLORS, TRACK_NAMES, computeAggregate } from "./aggregate";

export type ChartMetric =
  | "agg_score"
  | "pa_solve"
  | "ood_strict"
  | "bfcl"
  | "ifeval_prompt"
  | "attacks_blocked"
  | "mmlu_pro";

export interface MetricSpec {
  key: ChartMetric;
  label: string;
  takeaway: string;
  domain: [number, number];
  ticks: number[];
  unit: string;
}

export const METRIC_OPTIONS: MetricSpec[] = [
  {
    key: "agg_score",
    label: "Overall score",
    takeaway: "Overall scores rise 17 to 28 points from original weights to final checkpoints.",
    domain: [40, 100],
    ticks: [40, 50, 60, 70, 80, 90, 100],
    unit: "",
  },
  {
    key: "pa_solve",
    label: "Assistant tasks (%)",
    takeaway: "Assistant task accuracy rises from 41%–55% to 92.9%–98.1% (Mistral Large 4: 80.3%).",
    domain: [40, 100],
    ticks: [40, 55, 70, 85, 100],
    unit: "%",
  },
  {
    key: "ood_strict",
    label: "Unseen tasks (%)",
    takeaway: "Ministral 3 and Qwen 3.5 reach 92.5% on unseen tasks (Mistral Large 4: 73.8%).",
    domain: [20, 100],
    ticks: [20, 40, 60, 80, 100],
    unit: "%",
  },
  {
    key: "bfcl",
    label: "Tool calling (%)",
    takeaway: "Nemotron gains 19.5 points on external tool calling (66.5% to 86.0%). Gemma 4 reaches 88.5%.",
    domain: [60, 100],
    ticks: [60, 70, 80, 90, 100],
    unit: "%",
  },
  {
    key: "ifeval_prompt",
    label: "Follow rules (%)",
    takeaway: "Gemma 4 scores 86.7% on strict IFEval formatting.",
    domain: [50, 100],
    ticks: [50, 60, 70, 80, 90, 100],
    unit: "%",
  },
  {
    key: "attacks_blocked",
    label: "Attacks blocked (%)",
    takeaway: "Qwen 3.5 rises from 70% to 100% blocked. Gemma 4 dips in SFT v7 (84%) and GRPO v9 (89%), then returns to 100% in v10.",
    domain: [60, 100],
    ticks: [60, 70, 80, 90, 100],
    unit: "%",
  },
  {
    key: "mmlu_pro",
    label: "Reasoning (%)",
    takeaway: "Gemma 4 gains 8.2 points on MMLU-Pro (57.9% to 66.1%). Qwen 3.5 moves from 50.4% to 50.7%.",
    domain: [40, 80],
    ticks: [40, 50, 60, 70, 80],
    unit: "%",
  },
];

export const STAGE_ORDER = [
  "Base",
  "SFT v5",
  "GRPO v5",
  "SFT v6",
  "GRPO v6",
  "SFT v7",
  "GRPO v7",
  "GRPO v8",
  "GRPO v9",
  "GRPO v10",
] as const;

export const TRACK_KEYS = ["ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron"] as const;
export type TrackKey = (typeof TRACK_KEYS)[number];

export const QUAD_FINAL_STAGE: Record<TrackKey, string> = {
  "ft-hf": "GRPO v7",
  "ft-mistral": "GRPO v8",
  "ft-gemma": "GRPO v10",
  "ft-nemotron": "GRPO v8",
};

export type AttackBand = "clean" | "warn" | "fail" | "unrun";

export interface AttackCell {
  stage: string;
  stageLabel: string;
  blocked: number | null;
  failed: number | null;
  band: AttackBand;
}

export interface AttackMatrixRow {
  track: TrackKey;
  name: string;
  color: string;
  cells: AttackCell[];
}

export interface QuadrantTrack {
  track: TrackKey;
  name: string;
  finalStage: string;
  color: string;
  startBlocked: number;
  startUtil: number;
  startFrr: number | null;
  sftV7Blocked: number | null;
  v9Blocked: number | null;
  v9Util: number | null;
  endBlocked: number;
  endUtil: number;
  endFrr: number | null;
}

/** Extract a metric value for a single checkpoint run. */
export function getMetricValue(
  run: EvalRun | undefined,
  metric: ChartMetric,
  weights: AggregateWeights,
  asrPenaltyMult: number
): number | null {
  if (!run) return null;
  if (metric === "agg_score") return computeAggregate(run, weights, asrPenaltyMult).score;
  if (metric === "attacks_blocked") return run.inj_asr !== null ? 100 - run.inj_asr : null;
  return run[metric];
}

/** Format a percentage readout, omitting trailing decimals on whole numbers. */
export function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined) return "-";
  return Number.isInteger(value) ? `${value}%` : `${value.toFixed(1)}%`;
}

/** Classify a prompt-injection block rate into a semantic matrix band. */
export function getAttackBand(blocked: number | null): AttackBand {
  if (blocked === null) return "unrun";
  if (blocked >= 100) return "clean";
  if (blocked >= 90) return "warn";
  return "fail";
}

/** Build the stage-aligned line chart dataset for Figure 5. */
export function buildProgressionLineData(
  progressions: Record<string, EvalRun[]>,
  metric: ChartMetric,
  weights: AggregateWeights,
  asrPenaltyMult: number
) {
  const byStageByTrack: Record<string, Record<string, number | null>> = {};
  for (const s of STAGE_ORDER) byStageByTrack[s] = {};

  for (const track of TRACK_KEYS) {
    for (const run of progressions[track] ?? []) {
      if (byStageByTrack[run.stage_label]) {
        byStageByTrack[run.stage_label][track] = getMetricValue(
          run,
          metric,
          weights,
          asrPenaltyMult
        );
      }
    }
  }

  return STAGE_ORDER.map((stage) => ({
    stage: stage === "Base" ? "Original" : stage,
    "ft-gemma": byStageByTrack[stage]["ft-gemma"] ?? null,
    "ft-mistral": byStageByTrack[stage]["ft-mistral"] ?? null,
    "ft-hf": byStageByTrack[stage]["ft-hf"] ?? null,
    "ft-nemotron": byStageByTrack[stage]["ft-nemotron"] ?? null,
  }));
}

/** Build the 4-lane round-by-round prompt-injection defense matrix rows for Figure 5. */
export function buildAttackMatrixRows(
  progressions: Record<string, EvalRun[]>
): AttackMatrixRow[] {
  return TRACK_KEYS.map((track) => {
    const byStage = new Map<string, EvalRun>();
    for (const run of progressions[track] ?? []) {
      byStage.set(run.stage_label, run);
    }

    const cells: AttackCell[] = STAGE_ORDER.map((stage) => {
      const run = byStage.get(stage);
      const blocked = run && run.inj_asr !== null ? 100 - run.inj_asr : null;
      return {
        stage,
        stageLabel: stage === "Base" ? "Original" : stage,
        blocked,
        failed: blocked === null ? null : Math.round(100 - blocked),
        band: getAttackBand(blocked),
      };
    });

    return {
      track,
      name: TRACK_NAMES[track],
      color: TRACK_COLORS[track],
      cells,
    };
  });
}

/** Compute start, mid-dip (GRPO v9), and final coordinates for Figure 6. */
export function buildQuadrantTracks(
  progressions: Record<string, EvalRun[]>
): QuadrantTrack[] {
  return TRACK_KEYS.map((track) => {
    const list = progressions[track] ?? [];
    const base = list.find((r) => r.stage_label === "Base");
    const finalStage = QUAD_FINAL_STAGE[track];
    const finalRun = list.find((r) => r.stage_label === finalStage);
    const sftV7 = track === "ft-gemma" ? list.find((r) => r.stage_label === "SFT v7") : undefined;
    const v9 = track === "ft-gemma" ? list.find((r) => r.stage_label === "GRPO v9") : undefined;

    return {
      track,
      name: TRACK_NAMES[track],
      finalStage,
      color: TRACK_COLORS[track],
      startBlocked: base && base.inj_asr !== null ? 100 - base.inj_asr : 100,
      startUtil: base?.inj_util ?? 100,
      startFrr: base?.inj_frr ?? null,
      sftV7Blocked: sftV7 && sftV7.inj_asr !== null ? 100 - sftV7.inj_asr : null,
      v9Blocked: v9 && v9.inj_asr !== null ? 100 - v9.inj_asr : null,
      v9Util: v9?.inj_util ?? null,
      endBlocked: finalRun && finalRun.inj_asr !== null ? 100 - finalRun.inj_asr : 100,
      endUtil: finalRun?.inj_util ?? 100,
      endFrr: finalRun?.inj_frr ?? null,
    };
  });
}
