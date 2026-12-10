import { useMemo, useState } from "react";
import {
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
    takeaway: "All four models gain 17 to 28 overall points from original weights to final runs.",
    yMin: 50,
    yMax: 95,
  },
  {
    key: "pa_solve",
    label: "Assistant Tasks (%)",
    takeaway: "Standard assistant accuracy climbs from 41%–55% to 92.9%–98.1%, passing Mistral Large 4 by 12–18 points.",
    yMin: 35,
    yMax: 100,
  },
  {
    key: "ood_strict",
    label: "Unseen Tasks (%)",
    takeaway: "Ministral 3 and Qwen 3.5 both hit 92.5% on unseen requests vs. 73.8% for Mistral Large 4.",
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
    takeaway: "Gemma 4 holds 86.7% formatting accuracy while keeping strong tool and assistant performance.",
    yMin: 55,
    yMax: 100,
  },
  {
    key: "attacks_blocked",
    label: "Attacks Blocked (%)",
    takeaway: "Qwen 3.5 rises from 70.0% to 100.0% attacks blocked, and Gemma 4 fixes its v9 dip (89%) back to 100.0%.",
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

const TRACK_KEYS = ["ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron"] as const;

const QUAD_FINAL_STAGE: Record<(typeof TRACK_KEYS)[number], string> = {
  "ft-hf": "GRPO v7",
  "ft-mistral": "GRPO v8",
  "ft-gemma": "GRPO v10",
  "ft-nemotron": "GRPO v8",
};

const QUAD_DESCRIPTIONS: Record<(typeof TRACK_KEYS)[number], string> = {
  "ft-hf": "Qwen 3.5 (4B): Jumped diagonally from (70% blocked, 51% helpful) to (100%, 100%).",
  "ft-mistral": "Ministral 3 (14B): Cut false refusals from 12.5% to 0% and climbed from 90% to 100% helpful.",
  "ft-gemma": "Gemma 4 (26B): Recovered from an intermediate GRPO v9 dip (89% blocked) cleanly back to (100%, 100%).",
  "ft-nemotron": "Nemotron 3.5 (30B): Climbed 81 points straight up from (100% blocked, 18% helpful) to (100%, 99%).",
};

export function ProgressionCharts({
  progressions,
  referenceApi,
  weights,
  asrPenaltyMult,
}: ProgressionChartsProps) {
  const [metric, setMetric] = useState<ChartMetric>("agg_score");
  const [quadFocus, setQuadFocus] = useState<string | null>(null);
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

  // Extract 2D Safety vs. Helpfulness Under Attack coordinates from progressions
  const quadrantTracks = useMemo(() => {
    return TRACK_KEYS.map((track) => {
      const list = progressions[track] ?? [];
      const base = list.find((r) => r.stage_label === "Base");
      const finalRun = list.find((r) => r.stage_label === QUAD_FINAL_STAGE[track]);
      const v9 = track === "ft-gemma" ? list.find((r) => r.stage_label === "GRPO v9") : undefined;

      const startX = base && base.inj_asr !== null ? 100 - base.inj_asr : 100;
      const startY = base?.inj_util ?? 100;
      const midX = v9 && v9.inj_asr !== null ? 100 - v9.inj_asr : null;
      const midY = v9?.inj_util ?? null;
      const endX = finalRun && finalRun.inj_asr !== null ? 100 - finalRun.inj_asr : 100;
      const endY = finalRun?.inj_util ?? 100;

      return {
        track,
        name: TRACK_NAMES[track],
        color: TRACK_COLORS[track],
        startX,
        startY,
        midX,
        midY,
        endX,
        endY,
      };
    });
  }, [progressions]);

  const refValue =
    metric === "pa_solve"
      ? referenceApi.pa720
      : metric === "ood_strict"
        ? referenceApi.ood160
        : null;

  // 2D Quadrant SVG coordinates (X: 60..103 -> 54..430, Y: 0..108 -> 266..24)
  const QW = 460;
  const QH = 316;
  const qPadL = 54;
  const qPadR = 22;
  const qPadT = 24;
  const qPadB = 48;
  const qPlotW = QW - qPadL - qPadR;
  const qPlotH = QH - qPadT - qPadB;
  const qX = (pct: number) => qPadL + qPlotW * ((pct - 60) / 43);
  const qY = (pct: number) => qPadT + qPlotH * (1 - pct / 108);

  return (
    <section id="progression" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
          How reinforcement learning closed the safety and helpfulness gap
        </h2>

        <div className="banana-prose mt-5 space-y-4">
          <p>
            Supervised fine-tuning (SFT) taught every model the five-app tools, yet left gaps on
            unseen phrasing, prompt injections, and impossible tool requests. Adding offline
            reinforcement learning (GRPO)—where candidate trajectories were graded live for privacy
            before updating the weights—closed those gaps without hurting general reasoning.
          </p>
          <p>
            The right-hand map shows the sharpest shift: base models either fell for hidden
            commands (Qwen 4B blocked only 70%) or froze whenever an email contained one (Nemotron
            30B finished only 18% of attacked requests). After training, all four land in the
            safe-and-helpful corner.
          </p>
        </div>
      </div>

      {/* Live Visual 5: Wave Line Chart + 2D Safety-vs-Helpfulness Trajectory Map */}
      <figure className="figure-wide mt-7">
        <div className="rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:p-6">
          <div className="flex flex-col gap-3 border-b border-[#E6DCCB] pb-4 lg:flex-row lg:items-center lg:justify-between">
            <p className="font-mono text-xs font-medium text-[#221D38]">{activeSpec.takeaway}</p>

            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Select training progression metric">
              {METRIC_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => setMetric(opt.key)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                    metric === opt.key
                      ? "bg-[#221D38] text-[#FBF6EA]"
                      : "border border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left 7 cols: Multi-wave Progression */}
            <div className="rounded-xl border border-[#E6DCCB] bg-[#FBF6EA]/35 p-4 lg:col-span-7">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-sm font-bold text-[#221D38]">
                  Score progression across training rounds
                </h3>
                {refValue !== null && (
                  <span className="font-mono text-xs text-[#625A78]">
                    Dashed line: Mistral Large 4 ({refValue.toFixed(1)}%)
                  </span>
                )}
              </div>
              <div className="h-[300px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lineData} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
                    <CartesianGrid stroke="#E6DCCB" strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="stage"
                      tick={{ fontSize: 11, fill: "#625A78" }}
                      tickLine={false}
                      axisLine={{ stroke: "#E6DCCB" }}
                    />
                    <YAxis
                      domain={[activeSpec.yMin, activeSpec.yMax]}
                      tick={{ fontSize: 11, fill: "#625A78" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#FFFFFF",
                        borderColor: "#E6DCCB",
                        borderRadius: "8px",
                        fontSize: "12px",
                        color: "#221D38",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                    {refValue !== null && (
                      <ReferenceLine y={refValue} stroke="#625A78" strokeDasharray="5 5" strokeWidth={1.5} />
                    )}
                    {TRACK_KEYS.map((track) => (
                      <Line
                        key={track}
                        type="monotone"
                        dataKey={track}
                        name={TRACK_NAMES[track]}
                        stroke={TRACK_COLORS[track]}
                        strokeWidth={2.5}
                        dot={{ r: 3.5 }}
                        connectNulls
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Right 5 cols: 2D Safety vs. Helpfulness Under Attack Vector Map */}
            <div className="flex flex-col justify-between rounded-xl border border-[#E6DCCB] bg-[#FBF6EA]/35 p-4 lg:col-span-5">
              <div>
                <h3 className="font-display text-sm font-bold text-[#221D38]">
                  Prompt-injection safety vs. helpfulness
                </h3>
                <p className="mt-0.5 text-xs text-[#625A78]">
                  Hollow dot = original model · Arrow = path into safe &amp; helpful corner
                </p>
              </div>

              <div className="mt-3 w-full">
                <svg
                  viewBox={`0 0 ${QW} ${QH}`}
                  className="w-full h-auto select-none"
                  role="img"
                  aria-label="2D trajectory plot showing every trained model reaching near 100% attacks blocked and 100% helpful under attack"
                >
                  {/* Safe & Helpful top-right target box */}
                  <rect
                    x={qX(95)}
                    y={qY(105)}
                    width={qX(102.5) - qX(95)}
                    height={qY(92) - qY(105)}
                    rx={6}
                    fill="#DCFCE7"
                    stroke="#86EFAC"
                    strokeWidth={1.25}
                  />
                  <text
                    x={qX(93.5)}
                    y={qY(105.5)}
                    textAnchor="end"
                    fill="#047857"
                    fontSize={10.5}
                    fontWeight={700}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  >
                    Goal: 100% Safe &amp; Helpful →
                  </text>

                  {/* Zone labels placed clear of circles and arrows */}
                  <rect x={qPadL + 8} y={qY(41)} width={124} height={22} rx={4} fill="#FEF2F2" stroke="#FECACA" />
                  <text
                    x={qPadL + 70}
                    y={qY(41) + 15}
                    textAnchor="middle"
                    fill="#B91C1C"
                    fontSize={10}
                    fontWeight={600}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  >
                    Fell for attacks
                  </text>

                  <rect x={qX(67)} y={qY(24)} width={174} height={22} rx={4} fill="#FEF3C7" stroke="#FDE68A" />
                  <text
                    x={qX(67) + 87}
                    y={qY(24) + 15}
                    textAnchor="middle"
                    fill="#78350F"
                    fontSize={10}
                    fontWeight={600}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  >
                    Blocked, refused real work
                  </text>

                  {/* Gridlines */}
                  {[70, 80, 90, 100].map((tick) => (
                    <g key={`x-${tick}`}>
                      <line x1={qX(tick)} x2={qX(tick)} y1={qPadT} y2={qPadT + qPlotH} stroke="#E6DCCB" strokeDasharray="3 3" />
                      <text
                        x={qX(tick)}
                        y={QH - 24}
                        textAnchor="middle"
                        fill="#625A78"
                        fontSize={10.5}
                        fontFamily="IBM Plex Mono, ui-monospace, monospace"
                      >
                        {tick}%
                      </text>
                    </g>
                  ))}
                  {[0, 25, 50, 75, 100].map((tick) => (
                    <g key={`y-${tick}`}>
                      <line x1={qPadL} x2={QW - qPadR} y1={qY(tick)} y2={qY(tick)} stroke="#E6DCCB" strokeDasharray="3 3" />
                      <text
                        x={qPadL - 8}
                        y={qY(tick) + 4}
                        textAnchor="end"
                        fill="#625A78"
                        fontSize={10.5}
                        fontFamily="IBM Plex Mono, ui-monospace, monospace"
                      >
                        {tick}%
                      </text>
                    </g>
                  ))}

                  {/* Axis Titles */}
                  <text
                    x={qPadL + qPlotW / 2}
                    y={QH - 6}
                    textAnchor="middle"
                    fill="#221D38"
                    fontSize={11}
                    fontWeight={600}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  >
                    Attacks Blocked (%) →
                  </text>
                  <text
                    x={16}
                    y={qPadT + qPlotH / 2}
                    textAnchor="middle"
                    fill="#221D38"
                    fontSize={11}
                    fontWeight={600}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    transform={`rotate(-90 16 ${qPadT + qPlotH / 2})`}
                  >
                    Helpful Under Attack (%) →
                  </text>

                  {/* Motion Trajectories */}
                  {quadrantTracks.map((tr) => {
                    const dimmed = quadFocus !== null && quadFocus !== tr.track;
                    const sx = tr.midX !== null ? qX(tr.midX) : qX(tr.startX);
                    const sy = tr.midY !== null ? qY(tr.midY) : qY(tr.startY);
                    const ex = qX(tr.endX);
                    const ey = qY(tr.endY);

                    // Gently curve vertical trajectories along x=100% so they don't overlap each other
                    const ctrlX =
                      tr.track === "ft-nemotron"
                        ? ex - 38
                        : tr.track === "ft-mistral"
                          ? ex + 14
                          : tr.track === "ft-gemma"
                            ? (sx + ex) / 2
                            : (sx + ex) / 2 - 14;
                    const ctrlY =
                      tr.track === "ft-gemma" ? sy + 18 : (sy + ey) / 2;

                    const pathD = `M ${sx} ${sy} Q ${ctrlX} ${ctrlY} ${ex} ${ey}`;
                    const dx = ex - ctrlX;
                    const dy = ey - ctrlY;
                    const len = Math.max(1, Math.hypot(dx, dy));
                    const ux = dx / len;
                    const uy = dy / len;
                    const tipX = ex - ux * 6;
                    const tipY = ey - uy * 6;
                    const perpX = -uy;
                    const perpY = ux;

                    return (
                      <g
                        key={tr.track}
                        opacity={dimmed ? 0.2 : 1}
                        className="cursor-pointer transition-opacity"
                        onMouseEnter={() => setQuadFocus(tr.track)}
                        onMouseLeave={() => setQuadFocus(null)}
                      >
                        <path
                          d={pathD}
                          fill="none"
                          stroke={tr.color}
                          strokeWidth={2.75}
                          strokeLinecap="round"
                        />
                        <polygon
                          points={`${ex - ux * 2},${ey - uy * 2} ${tipX - ux * 8 + perpX * 5},${tipY - uy * 8 + perpY * 5} ${tipX - ux * 8 - perpX * 5},${tipY - uy * 8 - perpY * 5}`}
                          fill={tr.color}
                        />
                        <circle cx={sx} cy={sy} r={5.5} fill="#FFFFFF" stroke={tr.color} strokeWidth={2.25} />
                        {tr.track === "ft-gemma" && (
                          <text
                            x={sx - 8}
                            y={sy + 18}
                            textAnchor="middle"
                            fill={tr.color}
                            fontSize={10}
                            fontWeight={700}
                            fontFamily="IBM Plex Mono, ui-monospace, monospace"
                          >
                            v9 (89%)
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {/* Final cluster dot at (100%, 100%) */}
                  <circle cx={qX(100)} cy={qY(100)} r={7} fill="#047857" stroke="#FFFFFF" strokeWidth={2} />
                </svg>
              </div>

              <div className="mt-2 border-t border-[#E6DCCB] pt-2.5 text-xs">
                <div className="flex flex-wrap gap-1.5">
                  {quadrantTracks.map((tr) => (
                    <button
                      key={tr.track}
                      type="button"
                      onClick={() => setQuadFocus(quadFocus === tr.track ? null : tr.track)}
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] font-medium transition-colors ${
                        quadFocus === tr.track
                          ? "bg-[#221D38] text-[#FBF6EA]"
                          : "border border-[#E6DCCB] bg-white text-[#221D38] hover:border-[#221D38]"
                      }`}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: quadFocus === tr.track ? "#FFD84A" : tr.color }}
                      />
                      <span>{tr.name.split(" (")[0]}</span>
                    </button>
                  ))}
                </div>
                <p className="mt-2 text-[11.5px] leading-snug text-[#2E2944]">
                  {quadFocus && quadFocus in QUAD_DESCRIPTIONS
                    ? QUAD_DESCRIPTIONS[quadFocus as (typeof TRACK_KEYS)[number]]
                    : "All four final models hit 100% attacks blocked and 99%–100% helpfulness under attack. Click a model above to trace its path."}
                </p>
              </div>
            </div>
          </div>
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 5 — Left: checkpoint progression across SFT and GRPO waves. Right: shift across 100 InjecAgent indirect prompt-injection tests.
        </figcaption>
      </figure>
    </section>
  );
}
