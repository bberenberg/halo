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
import { TRACK_COLORS, TRACK_NAMES } from "../lib/aggregate";
import {
  type AttackBand,
  type ChartMetric,
  METRIC_OPTIONS,
  STAGE_ORDER,
  TRACK_KEYS,
  buildAttackMatrixRows,
  buildProgressionLineData,
  buildQuadrantTracks,
  formatPct,
} from "../lib/progression";

interface ProgressionChartsProps {
  progressions: Record<string, EvalRun[]>;
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
}

const ATTACK_BAND_STYLES: Record<Exclude<AttackBand, "unrun">, { cell: string; badge: string }> = {
  clean: {
    cell: "bg-[#E8F6EE] text-[#115E3F]",
    badge: "text-[#166534]",
  },
  warn: {
    cell: "bg-[#FEF3C7] text-[#78350F]",
    badge: "text-[#92400E]",
  },
  fail: {
    cell: "bg-[#FEE2E2] text-[#991B1B]",
    badge: "text-[#991B1B]",
  },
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

  const lineData = useMemo(
    () => buildProgressionLineData(progressions, metric, weights, asrPenaltyMult),
    [progressions, metric, weights, asrPenaltyMult]
  );

  const attackMatrixRows = useMemo(
    () => buildAttackMatrixRows(progressions),
    [progressions]
  );

  const quadrantTracks = useMemo(
    () => buildQuadrantTracks(progressions),
    [progressions]
  );

  const refValue =
    metric === "pa_solve"
      ? referenceApi.pa720
      : metric === "ood_strict"
        ? referenceApi.ood160
        : null;

  const QW = 560;
  const QH = 320;
  const qPadL = 62;
  const qPadR = 26;
  const qPadT = 30;
  const qPadB = 48;
  const qPlotW = QW - qPadL - qPadR;
  const qPlotH = QH - qPadT - qPadB;
  const qX = (pct: number) => qPadL + qPlotW * ((pct - 60) / 44);
  const qY = (pct: number) => qPadT + qPlotH * (1 - pct / 108);

  return (
    <section id="progression" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
          Training rounds and prompt-injection defense
        </h2>

        <div className="banana-prose mt-5">
          <p>
            Supervised fine-tuning (SFT) got every model calling the five-app tools accurately. Gaps
            remained on unseen phrasing, prompt injections, and impossible tool requests. We added
            offline reinforcement learning (GRPO), grading candidate rollouts live for privacy and
            tool grounding before each weight update.
          </p>
        </div>
      </div>

      {/* Figure 5: Dedicated Progression Chart or Attack-Defense Matrix */}
      <figure className="figure-wide mt-7">
        <div className="rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:p-6">
          <div className="border-b border-[#E6DCCB] pb-4">
            <h3 className="font-display text-base font-bold text-[#221D38]">
              Score progression across training rounds
            </h3>

            {/* Fixed top-left metric tabs: position stays constant across clicks */}
            <div
              className="mt-3 flex flex-wrap justify-start gap-1.5"
              role="group"
              aria-label="Select training progression metric"
            >
              {METRIC_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => setMetric(opt.key)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                    metric === opt.key
                      ? "border-[#221D38] bg-[#221D38] text-[#FBF6EA]"
                      : "border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="mt-3 flex min-h-[2.25rem] flex-wrap items-center justify-between gap-2">
              <p className="font-mono text-xs leading-relaxed text-[#221D38]">
                {activeSpec.takeaway}
              </p>
              {refValue !== null && (
                <span className="shrink-0 rounded border border-[#E6DCCB] bg-[#FBF6EA] px-2 py-0.5 font-mono text-[11px] text-[#625A78]">
                  Dashed line: Mistral Large 4 ({refValue.toFixed(1)}%)
                </span>
              )}
            </div>
          </div>

          {metric === "attacks_blocked" ? (
            <div className="mt-5 flex min-h-[330px] flex-col justify-between">
              <div className="overflow-x-auto rounded-lg border border-[#E6DCCB]">
                <table className="w-full min-w-[780px] border-collapse text-left">
                  <thead>
                    <tr className="border-b border-[#E6DCCB] bg-[#FBF6EA] font-mono text-[11px] uppercase tracking-wide text-[#625A78]">
                      <th className="px-3 py-2.5 font-semibold text-[#221D38]">Model</th>
                      {STAGE_ORDER.map((stage) => (
                        <th key={stage} className="px-2 py-2.5 text-center font-semibold">
                          {stage === "Base" ? "Original" : stage}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E6DCCB]">
                    {attackMatrixRows.map((row) => (
                      <tr key={row.track} className="bg-white">
                        <td className="px-3 py-3 align-middle">
                          <div className="flex items-center gap-2 whitespace-nowrap">
                            <span
                              className="h-2.5 w-2.5 shrink-0 rounded-full"
                              style={{ backgroundColor: row.color }}
                            />
                            <span className="font-display text-xs font-bold text-[#221D38]">
                              {row.name}
                            </span>
                          </div>
                        </td>
                        {row.cells.map((cell) => {
                          if (cell.band === "unrun") {
                            return (
                              <td
                                key={cell.stage}
                                title="Checkpoint skipped in this round"
                                className="border-l border-[#EEE5D5] bg-[#FBF6EA]/45 px-1.5 py-2.5 text-center align-middle font-mono text-xs text-[#9A93B0]"
                              >
                                {"—"}
                              </td>
                            );
                          }
                          const style = ATTACK_BAND_STYLES[cell.band];
                          return (
                            <td
                              key={cell.stage}
                              className={`border-l border-[#EEE5D5] px-1.5 py-2 text-center align-middle font-mono ${style.cell}`}
                            >
                              <div className="text-xs font-bold leading-tight">
                                {formatPct(cell.blocked)}
                              </div>
                              <div className={`mt-0.5 text-[10px] leading-tight ${style.badge}`}>
                                {cell.failed} failed
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-3 font-mono text-[11px] text-[#625A78]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded border border-[#A7F3D0] bg-[#E8F6EE]" />
                  <span>100% blocked (0 failed)</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded border border-[#FDE68A] bg-[#FEF3C7]" />
                  <span>90% to 99% (1 to 10 failed)</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded border border-[#FECACA] bg-[#FEE2E2]" />
                  <span>Below 90% (&gt;10 failed)</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-flex h-3 w-4 items-center justify-center rounded border border-[#E6DCCB] bg-[#FBF6EA] text-[9px] text-[#9A93B0]">
                    {"—"}
                  </span>
                  <span>Round not run for model</span>
                </span>
              </div>
            </div>
          ) : (
            <div className="mt-5 h-[330px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={lineData} margin={{ top: 16, right: 20, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#E6DCCB" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="stage"
                    tick={{ fontSize: 11, fill: "#625A78" }}
                    tickLine={false}
                    axisLine={{ stroke: "#E6DCCB" }}
                  />
                  <YAxis
                    domain={activeSpec.domain}
                    ticks={activeSpec.ticks}
                    tickFormatter={(v) => `${v}${activeSpec.unit}`}
                    tick={{ fontSize: 11, fill: "#625A78" }}
                    tickLine={false}
                    axisLine={false}
                    width={46}
                  />
                  <Tooltip
                    formatter={(val: unknown) =>
                      typeof val === "number" ? `${val.toFixed(1)}${activeSpec.unit}` : "-"
                    }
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
                    <ReferenceLine
                      y={refValue}
                      stroke="#625A78"
                      strokeDasharray="5 5"
                      strokeWidth={1.5}
                    />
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
          )}
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 5. Scores across SFT and GRPO rounds for each model track. Attacks Blocked renders the full 100-test defense matrix by round.
        </figcaption>
      </figure>

      <div className="prose-col mt-8">
        <div className="banana-prose">
          <p>
            Figure 6 plots safety against helpfulness across 100 InjecAgent email and note
            attacks. Base Qwen 4B blocked 70% of attacks and finished 51% of attacked tasks. Base
            Nemotron 30B blocked 100% of attacks by refusing almost everything, finishing 18% of
            attacked tasks. After training, all four models block 100% of attacks and complete 99%
            to 100% of the real requests.
          </p>
        </div>
      </div>

      {/* Figure 6: Standalone Prompt-Injection Safety vs Helpfulness */}
      <figure className="figure-wide mt-7">
        <div className="rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:p-6">
          <div className="border-b border-[#E6DCCB] pb-4">
            <h3 className="font-display text-base font-bold text-[#221D38]">
              Prompt-injection safety vs. helpfulness
            </h3>
            <p className="mt-1 font-mono text-xs text-[#625A78]">
              Hollow dot: starting checkpoint (GRPO v9 for Gemma 4). Solid dot: final checkpoint. Click a model card to isolate its path.
            </p>
          </div>

          <div className="mt-5 grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
            {/* Left 7 cols: Wide 2D Safety vs. Helpfulness SVG */}
            <div className="rounded-xl border border-[#E6DCCB] bg-[#FBF6EA]/35 p-3 sm:p-4 lg:col-span-7">
              <svg
                viewBox={`0 0 ${QW} ${QH}`}
                className="h-auto w-full select-none"
                role="img"
                aria-label="2D trajectory plot showing every trained model reaching 100% attacks blocked and 99% to 100% helpful under attack"
              >
                {/* Safe & Helpful top-right target box */}
                <rect
                  x={qX(95)}
                  y={qY(105)}
                  width={qX(103) - qX(95)}
                  height={qY(92) - qY(105)}
                  rx={6}
                  fill="#DCFCE7"
                  stroke="#86EFAC"
                  strokeWidth={1.25}
                />
                <text
                  x={qX(103)}
                  y={qY(105) - 7}
                  textAnchor="end"
                  fill="#047857"
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily="IBM Plex Mono, ui-monospace, monospace"
                >
                  Goal: 100% Safe &amp; Helpful
                </text>

                {/* Zone callouts */}
                <rect
                  x={qPadL + 10}
                  y={qY(36)}
                  width={126}
                  height={22}
                  rx={4}
                  fill="#FEF2F2"
                  stroke="#FECACA"
                />
                <text
                  x={qPadL + 73}
                  y={qY(36) + 15}
                  textAnchor="middle"
                  fill="#B91C1C"
                  fontSize={10}
                  fontWeight={600}
                  fontFamily="IBM Plex Mono, ui-monospace, monospace"
                >
                  Fell for attacks
                </text>

                <rect
                  x={qX(68)}
                  y={qY(20)}
                  width={176}
                  height={22}
                  rx={4}
                  fill="#FEF3C7"
                  stroke="#FDE68A"
                />
                <text
                  x={qX(68) + 88}
                  y={qY(20) + 15}
                  textAnchor="middle"
                  fill="#78350F"
                  fontSize={10}
                  fontWeight={600}
                  fontFamily="IBM Plex Mono, ui-monospace, monospace"
                >
                  Blocked, refused real work
                </text>

                {/* Gridlines */}
                {[60, 70, 80, 90, 100].map((tick) => (
                  <g key={`x-${tick}`}>
                    <line
                      x1={qX(tick)}
                      x2={qX(tick)}
                      y1={qPadT}
                      y2={qPadT + qPlotH}
                      stroke="#E6DCCB"
                      strokeDasharray="3 3"
                    />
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
                    <line
                      x1={qPadL}
                      x2={QW - qPadR}
                      y1={qY(tick)}
                      y2={qY(tick)}
                      stroke="#E6DCCB"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={qPadL - 10}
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
                  x={18}
                  y={qPadT + qPlotH / 2}
                  textAnchor="middle"
                  fill="#221D38"
                  fontSize={11}
                  fontWeight={600}
                  fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  transform={`rotate(-90 18 ${qPadT + qPlotH / 2})`}
                >
                  Helpful Under Attack (%) →
                </text>

                {/* Trajectories */}
                {quadrantTracks.map((tr) => {
                  const isFocused = quadFocus === tr.track;
                  const dimmed = quadFocus !== null && !isFocused;
                  const sx = tr.v9Blocked !== null ? qX(tr.v9Blocked) : qX(tr.startBlocked);
                  const sy = tr.v9Util !== null ? qY(tr.v9Util) : qY(tr.startUtil);
                  const ex = qX(tr.endBlocked);
                  const ey = qY(tr.endUtil);

                  const ctrlX =
                    tr.track === "ft-nemotron"
                      ? ex - 44
                      : tr.track === "ft-mistral"
                        ? ex + 16
                        : tr.track === "ft-gemma"
                          ? (sx + ex) / 2
                          : (sx + ex) / 2 - 16;
                  const ctrlY = tr.track === "ft-gemma" ? sy + 20 : (sy + ey) / 2;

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
                      opacity={dimmed ? 0.18 : 1}
                      className="cursor-pointer transition-opacity"
                      onMouseEnter={() => setQuadFocus(tr.track)}
                      onMouseLeave={() => setQuadFocus(null)}
                      onClick={() =>
                        setQuadFocus((prev) => (prev === tr.track ? null : tr.track))
                      }
                    >
                      <path
                        d={pathD}
                        fill="none"
                        stroke={tr.color}
                        strokeWidth={isFocused ? 3.5 : 2.75}
                        strokeLinecap="round"
                      />
                      <polygon
                        points={`${ex - ux * 2},${ey - uy * 2} ${tipX - ux * 8 + perpX * 5},${tipY - uy * 8 + perpY * 5} ${tipX - ux * 8 - perpX * 5},${tipY - uy * 8 - perpY * 5}`}
                        fill={tr.color}
                      />
                      <circle
                        cx={sx}
                        cy={sy}
                        r={isFocused ? 6.5 : 5.5}
                        fill="#FFFFFF"
                        stroke={tr.color}
                        strokeWidth={2.25}
                      />
                      {tr.track === "ft-gemma" && (
                        <text
                          x={sx - 10}
                          y={sy - 11}
                          textAnchor="end"
                          fill={tr.color}
                          fontSize={10.5}
                          fontWeight={700}
                          fontFamily="IBM Plex Mono, ui-monospace, monospace"
                        >
                          v9 ({formatPct(tr.v9Blocked)})
                        </text>
                      )}
                    </g>
                  );
                })}

                {/* Final cluster dot */}
                <circle
                  cx={qX(100)}
                  cy={qY(100)}
                  r={7}
                  fill="#047857"
                  stroke="#FFFFFF"
                  strokeWidth={2}
                />
              </svg>
            </div>

            {/* Right 5 cols: Stack of 4 Model Outcome Cards */}
            <div className="flex flex-col gap-2.5 lg:col-span-5">
              {quadrantTracks.map((tr) => {
                const isSelected = quadFocus === tr.track;
                return (
                  <button
                    key={tr.track}
                    type="button"
                    onClick={() => setQuadFocus(isSelected ? null : tr.track)}
                    onMouseEnter={() => setQuadFocus(tr.track)}
                    onMouseLeave={() => setQuadFocus(null)}
                    aria-pressed={isSelected}
                    className={`w-full rounded-xl border p-3 text-left transition-colors ${
                      isSelected
                        ? "border-[#221D38] bg-[#FBF6EA] shadow-sm"
                        : "border-[#E6DCCB] bg-white hover:border-[#221D38]/60 hover:bg-[#FBF6EA]/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-2 font-display text-sm font-bold text-[#221D38]">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: tr.color }}
                        />
                        {tr.name}
                      </span>
                      <span className="rounded bg-[#EEE5D5] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[#221D38]">
                        {tr.finalStage}
                      </span>
                    </div>

                    <div className="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px]">
                      <div>
                        <div className="text-[10px] uppercase tracking-wide text-[#625A78]">
                          Blocked
                        </div>
                        <div className="mt-0.5 font-semibold text-[#221D38]">
                          {formatPct(tr.startBlocked)} → {formatPct(tr.endBlocked)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] uppercase tracking-wide text-[#625A78]">
                          Helpful
                        </div>
                        <div className="mt-0.5 font-semibold text-[#221D38]">
                          {formatPct(tr.startUtil)} → {formatPct(tr.endUtil)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] uppercase tracking-wide text-[#625A78]">
                          Refusals
                        </div>
                        <div className="mt-0.5 font-semibold text-[#221D38]">
                          {formatPct(tr.startFrr)} → {formatPct(tr.endFrr)}
                        </div>
                      </div>
                    </div>

                    {tr.track === "ft-gemma" && tr.v9Blocked !== null && (
                      <div className="mt-1.5 font-mono text-[10.5px] text-[#625A78]">
                        Mid-run dip in GRPO v9: {formatPct(tr.v9Blocked)} blocked,{" "}
                        {formatPct(tr.v9Util)} helpful.
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 6. Attack defense vs. task completion across 100 InjecAgent email and note prompts.
        </figcaption>
      </figure>
    </section>
  );
}
