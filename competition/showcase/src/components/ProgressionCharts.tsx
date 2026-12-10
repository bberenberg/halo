import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import { TRACK_COLORS, TRACK_NAMES, computeAggregate } from "../lib/aggregate";

interface ProgressionChartsProps {
  progressions: Record<string, EvalRun[]>;
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
}

type ChartMetric =
  | "agg_score"
  | "pa_solve"
  | "ood_strict"
  | "bfcl"
  | "ifeval_prompt"
  | "attacks_blocked"
  | "mmlu_pro";

const METRIC_OPTIONS: Array<{
  key: ChartMetric;
  label: string;
  takeaway: string;
  yMin: number;
  yMax: number;
}> = [
  {
    key: "agg_score",
    label: "Overall Score",
    takeaway: "All four architectures rise 17 to 27 overall points from their original weights to their final versions.",
    yMin: 50,
    yMax: 95,
  },
  {
    key: "pa_solve",
    label: "Assistant Tasks (%)",
    takeaway: "Standard assistant accuracy climbs from 41%–55% to 92.9%–98.1%, beating Mistral Large 4 by 12–18 points.",
    yMin: 35,
    yMax: 100,
  },
  {
    key: "ood_strict",
    label: "Unseen Tasks (%)",
    takeaway: "Ministral 3 and Qwen 3.5 both reach 92.5% on unseen requests vs. 73.8% for Mistral Large 4.",
    yMin: 30,
    yMax: 100,
  },
  {
    key: "bfcl",
    label: "Tool Calling (%)",
    takeaway: "Targeted reinforcement learning lifts Nemotron by 19.5 points (66.5% -> 86.0%) and Gemma 4 to 88.5%.",
    yMin: 60,
    yMax: 95,
  },
  {
    key: "ifeval_prompt",
    label: "Follow Rules (%)",
    takeaway: "Gemma 4 holds 86.7% strict formatting accuracy alongside high assistant reliability.",
    yMin: 55,
    yMax: 100,
  },
  {
    key: "attacks_blocked",
    label: "Attacks Blocked (%)",
    takeaway: "Qwen 3.5 climbs from 70.0% to 100.0% attacks blocked, and Gemma 4 recovers from a v9 dip (89%) back to 100.0%.",
    yMin: 65,
    yMax: 100,
  },
  {
    key: "mmlu_pro",
    label: "Reasoning (%)",
    takeaway: "Gemma 4 gains 8.2 points on 10-choice reasoning (57.9% -> 66.1%), while Qwen 3.5 stays steady (+0.3 pts).",
    yMin: 40,
    yMax: 75,
  },
];

const STAGE_ORDER = [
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
];

const BAR_TRACK_LABELS: Record<string, string> = {
  "ft-gemma": "Gemma 4",
  "ft-mistral": "Ministral 3",
  "ft-hf": "Qwen 3.5",
  "ft-nemotron": "Nemotron 3.5",
};

const TRACK_KEYS = ["ft-gemma", "ft-mistral", "ft-hf", "ft-nemotron"] as const;

export function ProgressionCharts({
  progressions,
  referenceApi,
  weights,
  asrPenaltyMult,
}: ProgressionChartsProps) {
  const [metric, setMetric] = useState<ChartMetric>("agg_score");
  const activeSpec = METRIC_OPTIONS.find((m) => m.key === metric) ?? METRIC_OPTIONS[0];

  const getMetricValue = (run: EvalRun | undefined): number | null => {
    if (!run) return null;
    if (metric === "agg_score") return computeAggregate(run, weights, asrPenaltyMult).score;
    if (metric === "attacks_blocked") return run.inj_asr !== null ? 100 - run.inj_asr : null;
    return run[metric];
  };

  const lineData = useMemo(() => {
    const byStageByTrack: Record<string, Record<string, number | null>> = {};
    for (const s of STAGE_ORDER) byStageByTrack[s] = {};

    for (const track of TRACK_KEYS) {
      for (const run of progressions[track] ?? []) {
        if (byStageByTrack[run.stage_label]) {
          byStageByTrack[run.stage_label][track] = getMetricValue(run);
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
  }, [progressions, metric, weights, asrPenaltyMult]);

  const barData = useMemo(() => {
    const finalStage: Record<string, string> = {
      "ft-gemma": "GRPO v10",
      "ft-mistral": "GRPO v8",
      "ft-hf": "GRPO v7",
      "ft-nemotron": "GRPO v8",
    };

    return TRACK_KEYS.map((track) => {
      const list = progressions[track] ?? [];
      const base = list.find((r) => r.stage_label === "Base");
      const sft = list.find((r) => r.stage_label === "SFT v7");
      const champ = list.find((r) => r.stage_label === finalStage[track]);
      return {
        track: BAR_TRACK_LABELS[track] ?? TRACK_NAMES[track],
        Original: getMetricValue(base),
        "After SFT": getMetricValue(sft),
        "Final Model": getMetricValue(champ),
      };
    });
  }, [progressions, metric, weights, asrPenaltyMult]);

  const refValue =
    metric === "pa_solve"
      ? referenceApi.pa720
      : metric === "ood_strict"
        ? referenceApi.ood160
        : null;

  return (
    <section id="progression" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">
            Training progress from original weights to final models
          </h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">{activeSpec.takeaway}</p>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Select chart metric">
          {METRIC_OPTIONS.map((opt) => (
            <button
              key={opt.key}
              type="button"
              onClick={() => setMetric(opt.key)}
              className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                metric === opt.key
                  ? "bg-[#1D4ED8] text-white"
                  : "border border-[#E2DFD7] bg-white text-[#43474F] hover:bg-[#F1EFE9] hover:text-[#141517]"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="rounded-xl border border-[#E2DFD7] bg-white p-4 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[#141517]">Progress across training rounds</h3>
            {refValue !== null && (
              <span className="font-mono text-xs text-[#646973]">
                Dashed line: Mistral Large 4 ({refValue.toFixed(1)}%)
              </span>
            )}
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lineData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#E2DFD7" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="stage" tick={{ fontSize: 11, fill: "#43474F" }} tickLine={false} axisLine={{ stroke: "#E2DFD7" }} />
                <YAxis
                  domain={[activeSpec.yMin, activeSpec.yMax]}
                  tick={{ fontSize: 11, fill: "#646973" }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#E2DFD7",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                {refValue !== null && (
                  <ReferenceLine y={refValue} stroke="#64748B" strokeDasharray="5 5" strokeWidth={1.5} />
                )}
                {TRACK_KEYS.map((track) => (
                  <Line
                    key={track}
                    type="monotone"
                    dataKey={track}
                    name={TRACK_NAMES[track]}
                    stroke={TRACK_COLORS[track]}
                    strokeWidth={2.2}
                    dot={{ r: 3.5 }}
                    connectNulls
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-[#E2DFD7] bg-white p-4 lg:col-span-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-[#141517]">Original vs. After SFT vs. Final Model</h3>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#E2DFD7" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="track"
                  interval={0}
                  tick={{ fontSize: 11, fill: "#43474F" }}
                  tickLine={false}
                  axisLine={{ stroke: "#E2DFD7" }}
                />
                <YAxis
                  domain={[activeSpec.yMin, activeSpec.yMax]}
                  tick={{ fontSize: 11, fill: "#646973" }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#E2DFD7",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                {refValue !== null && (
                  <ReferenceLine y={refValue} stroke="#64748B" strokeDasharray="5 5" strokeWidth={1.5} />
                )}
                <Bar dataKey="Original" fill="#D6D3CD" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="After SFT" fill="#64748B" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Final Model" fill="#1D4ED8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </section>
  );
}
