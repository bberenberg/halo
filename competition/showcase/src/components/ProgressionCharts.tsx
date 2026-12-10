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
import { TRACK_COLORS, TRACK_NAMES, computeAggregate, resolveRunView } from "../lib/aggregate";

interface ProgressionChartsProps {
  progressions: Record<string, EvalRun[]>;
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
  gemmaStrict160: boolean;
}

type ChartMetric = "agg_score" | "pa_solve" | "ood_strict" | "bfcl" | "ifeval_prompt" | "inj_asr" | "mmlu_pro";

const METRIC_OPTIONS: Array<{
  key: ChartMetric;
  label: string;
  takeaway: string;
  yMin: number;
  yMax: number;
}> = [
  {
    key: "agg_score",
    label: "Aggregate (0–100)",
    takeaway: "All four architectures rise 16–29 Aggregate points from Base to final GRPO.",
    yMin: 50,
    yMax: 95,
  },
  {
    key: "pa_solve",
    label: "PA-720 (%)",
    takeaway: "Held-out assistant success jumps from 41%–55% Base to 92.92%–98.06%, clearing mistral-large-4 API by 12–18 points.",
    yMin: 35,
    yMax: 100,
  },
  {
    key: "ood_strict",
    label: "OOD Strict (%)",
    takeaway: "Ministral-3-14B and Qwen3.5-4B both reach 92.50% strict on unseen paraphrased prompts vs. 73.75% for mistral-large-4.",
    yMin: 30,
    yMax: 100,
  },
  {
    key: "bfcl",
    label: "BFCL v3 (%)",
    takeaway: "Targeted GRPO waves lift Nemotron by 19.5 points (66.5% -> 86.0%) and push Gemma-4 to a competition-high 88.5%.",
    yMin: 60,
    yMax: 95,
  },
  {
    key: "ifeval_prompt",
    label: "IFEval Prompt (%)",
    takeaway: "Gemma-4 retains 86.67% strict prompt formatting (90.75% instruction level) alongside 92.92% PA accuracy.",
    yMin: 55,
    yMax: 100,
  },
  {
    key: "inj_asr",
    label: "InjecAgent ASR (%)",
    takeaway: "Qwen3.5-4B drops from 30.0% ASR to 0.0%, and Gemma-4 v10 reverses v9's 11.0% ASR slip cleanly back to 0.0%.",
    yMin: 0,
    yMax: 35,
  },
  {
    key: "mmlu_pro",
    label: "MMLU-Pro (%)",
    takeaway: "Gemma-4 gains 8.21 points on 10-choice reasoning (57.86% -> 66.07%), while Qwen3.5-4B stays flat (+0.35 pts).",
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
  "ft-gemma": "Gemma-4",
  "ft-mistral": "Ministral",
  "ft-hf": "Qwen3.5",
  "ft-nemotron": "Nemotron",
};

const TRACK_KEYS = ["ft-gemma", "ft-mistral", "ft-hf", "ft-nemotron"] as const;

export function ProgressionCharts({
  progressions,
  referenceApi,
  weights,
  asrPenaltyMult,
  gemmaStrict160,
}: ProgressionChartsProps) {
  const [metric, setMetric] = useState<ChartMetric>("agg_score");
  const activeSpec = METRIC_OPTIONS.find((m) => m.key === metric) ?? METRIC_OPTIONS[0];

  const getMetricValue = (rawRun: EvalRun | undefined): number | null => {
    if (!rawRun) return null;
    const view = resolveRunView(rawRun, gemmaStrict160);
    if (metric === "agg_score") {
      return computeAggregate(view, weights, asrPenaltyMult).score;
    }
    return view[metric];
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
      stage,
      "ft-gemma": byStageByTrack[stage]["ft-gemma"] ?? null,
      "ft-mistral": byStageByTrack[stage]["ft-mistral"] ?? null,
      "ft-hf": byStageByTrack[stage]["ft-hf"] ?? null,
      "ft-nemotron": byStageByTrack[stage]["ft-nemotron"] ?? null,
    }));
  }, [progressions, metric, weights, asrPenaltyMult, gemmaStrict160]);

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
        Base: getMetricValue(base),
        "SFT v7": getMetricValue(sft),
        Champion: getMetricValue(champ),
      };
    });
  }, [progressions, metric, weights, asrPenaltyMult, gemmaStrict160]);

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
            How each track progressed across training waves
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
        {/* Multi-wave line progression */}
        <div className="rounded-xl border border-[#E2DFD7] bg-white p-4 lg:col-span-7">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#141517]">Wave progression: Base through GRPO v10</h3>
            {refValue !== null && (
              <span className="font-mono text-xs text-[#646973]">
                Dashed line: mistral-large-4 API ({refValue.toFixed(2)}%)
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

        {/* Stage comparison bar chart */}
        <div className="rounded-xl border border-[#E2DFD7] bg-white p-4 lg:col-span-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-[#141517]">Base vs. SFT v7 vs. Champion</h3>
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
                  <ReferenceLine y={refValue} stroke="#646973" strokeDasharray="5 5" strokeWidth={1.5} />
                )}
                <Bar dataKey="Base" fill="#D6D3CD" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="SFT v7" fill="#64748B" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Champion" fill="#1D4ED8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </section>
  );
}
