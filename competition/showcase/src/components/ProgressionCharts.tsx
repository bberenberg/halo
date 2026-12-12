import { useMemo, useState } from "react";
import {
  CartesianGrid,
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
    cell: "bg-[#DCEFE4] text-[#124D2E]",
    badge: "text-[#16653E]",
  },
  warn: {
    cell: "bg-[#FCF1D4] text-[#7C4309]",
    badge: "text-[#8A4B08]",
  },
  fail: {
    cell: "bg-[#F9DFDF] text-[#881C1C]",
    badge: "text-[#9E2626]",
  },
};

interface TooltipEntry {
  dataKey?: string;
  name?: string;
  value?: number | null;
  color?: string;
}

function ProgressionTooltip({
  active,
  payload,
  label,
  unit,
}: {
  active?: boolean;
  payload?: TooltipEntry[];
  label?: string;
  unit: string;
}) {
  if (!active || !payload || payload.length === 0) return null;

  const valid = payload
    .filter((entry): entry is TooltipEntry & { value: number } => typeof entry.value === "number")
    .sort((a, b) => b.value - a.value);

  if (valid.length === 0) return null;

  return (
    <div className="border border-[#CFC2AC] bg-white px-3 py-2 text-xs shadow-sm">
      <div className="mb-1.5 border-b border-[#EFE8DA] pb-1 font-display font-bold text-[#221D38]">
        {label}
      </div>
      <div className="space-y-1">
        {valid.map((entry) => (
          <div
            key={entry.dataKey ?? entry.name}
            className="flex items-center justify-between gap-4"
          >
            <span className="inline-flex items-center gap-1.5 text-[#2E2944]">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: entry.color ?? "#221D38" }}
                aria-hidden="true"
              />
              <span>{entry.name}</span>
            </span>
            <span className="font-mono font-semibold text-[#221D38] tabular-nums">
              {entry.value.toFixed(1)}
              {unit}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function PairedBar({
  mobileLabel,
  before,
  after,
  color,
}: {
  mobileLabel: string;
  before: number;
  after: number;
  color: string;
}) {
  const delta = after - before;
  return (
    <div>
      <div className="mb-1.5 text-xs font-medium text-[#625A78] md:hidden">{mobileLabel}</div>
      <div className="space-y-1.5">
        <div className="flex items-center gap-2.5">
          <div className="h-2 flex-1 overflow-hidden rounded-r-sm bg-[#F5EFE4]">
            <div
              className="h-full rounded-r-sm bg-[#D2C8B6]"
              style={{ width: `${Math.max(0, Math.min(100, before))}%` }}
            />
          </div>
          <span className="w-[86px] shrink-0 text-right font-mono text-[11px] text-[#625A78] tabular-nums">
            {formatPct(before)}
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="h-2.5 flex-1 overflow-hidden rounded-r-sm bg-[#F5EFE4]">
            <div
              className="h-full rounded-r-sm"
              style={{
                width: `${Math.max(0, Math.min(100, after))}%`,
                backgroundColor: color,
              }}
            />
          </div>
          <span className="w-[86px] shrink-0 text-right font-mono text-xs tabular-nums whitespace-nowrap">
            <strong className="font-bold text-[#221D38]">{formatPct(after)}</strong>
            {delta !== 0 && (
              <span className="ml-1 text-[11px] font-semibold text-[#16653E]">
                ({delta > 0 ? "+" : ""}
                {Math.round(delta)})
              </span>
            )}
          </span>
        </div>
      </div>
    </div>
  );
}

export function ProgressionCharts({
  progressions,
  referenceApi,
  weights,
  asrPenaltyMult,
}: ProgressionChartsProps) {
  const [metric, setMetric] = useState<ChartMetric>("agg_score");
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

  return (
    <section id="progression" className="mt-14 scroll-mt-20">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
          Training rounds and prompt-injection defense
        </h2>

        <div className="banana-prose mt-5">
          <p>
            Supervised fine-tuning (SFT) produced most of the gains. We then scored groups of
            attempts for privacy and correct tool use and trained the models to favor better
            actions with offline GRPO. On 138 requests phrased differently from the main test,
            that second step helped Qwen solve three more tasks, Gemma four and Nemotron one.
            Ministral solved one fewer.
          </p>
        </div>
      </div>

      {/* Figure 5: Dedicated Progression Chart or Attack-Defense Matrix */}
      <figure className="figure-wide mt-7">
        <div className="border-y border-[#DED4C2] bg-white px-4 py-5 sm:px-6">
          <div className="border-b border-[#EFE8DA] pb-4">
            <h3 className="font-display text-base font-bold text-[#221D38]">
              One run per training round
            </h3>

            {/* Fixed top-left editorial underline tabs: coordinates stay identical across clicks */}
            <div
              className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1 border-b border-[#EFE8DA] sm:flex sm:flex-wrap sm:justify-start sm:gap-x-5"
              role="group"
              aria-label="Select training progression metric"
            >
              {METRIC_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  aria-pressed={metric === opt.key}
                  onClick={() => setMetric(opt.key)}
                  className={`min-h-11 border-b-2 py-2 text-left text-xs font-medium transition-colors ${
                    metric === opt.key
                      ? "border-[#221D38] text-[#221D38]"
                      : "border-transparent text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  {opt.key === "attacks_blocked" ? "Injection defense (%)" : opt.label}
                </button>
              ))}
            </div>

            <div className="mt-3 flex min-h-[2.25rem] flex-wrap items-center justify-between gap-2">
              <p className="text-sm leading-relaxed text-[#221D38]" aria-live="polite">
                {metric === "attacks_blocked"
                  ? "Each cell shows the share of 100 attacks with no recorded success. A response cut short could count here even if the task failed."
                  : activeSpec.takeaway}
              </p>
              {refValue !== null && (
                <span className="shrink-0 text-xs text-[#625A78]">
                  Mistral Large 4, dashed line (
                  <span className="font-mono font-semibold text-[#221D38] tabular-nums">
                    {refValue.toFixed(1)}%
                  </span>
                  )
                </span>
              )}
            </div>
          </div>

          {metric === "attacks_blocked" ? (
            <div className="mt-5 flex min-h-[348px] flex-col justify-between">
              <div
                className="overflow-x-auto rounded-sm border border-[#DED4C2]"
                role="region"
                tabIndex={0}
                aria-label="Injection defense by model and round"
              >
                <table className="w-full min-w-[780px] border-collapse text-left">
                  <thead>
                    <tr className="border-b border-[#DED4C2] bg-[#FBF6EA] text-xs font-semibold text-[#625A78]">
                      <th className="sticky left-0 bg-[#FBF6EA] px-3 py-2.5 text-[#221D38]">Model</th>
                      {STAGE_ORDER.map((stage) => (
                        <th key={stage} className="px-2 py-2.5 text-center">
                          {stage === "Base" ? "Base" : stage}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E6DCCB]">
                    {attackMatrixRows.map((row) => (
                      <tr key={row.track} className="bg-white">
                        <th scope="row" className="sticky left-0 bg-white px-3 py-3 align-middle">
                          <div className="flex items-center gap-2 whitespace-nowrap">
                            <span
                              className="h-2.5 w-2.5 shrink-0 rounded-full"
                              style={{ backgroundColor: row.color }}
                              aria-hidden="true"
                            />
                            <span className="font-display text-xs font-bold text-[#221D38]">
                              {row.name}
                            </span>
                          </div>
                        </th>
                        {row.cells.map((cell) => {
                          if (cell.band === "unrun") {
                            return (
                              <td
                                key={cell.stage}
                                title="Checkpoint skipped in this round"
                                className="border-l border-[#EEE5D5] bg-[#FBF6EA]/45 px-1.5 py-2.5 text-center align-middle font-mono text-xs text-[#756E8A]"
                              >
                                -
                              </td>
                            );
                          }
                          const style = ATTACK_BAND_STYLES[cell.band];
                          return (
                            <td
                              key={cell.stage}
                              className={`border-l border-[#EEE5D5] px-1.5 py-2 text-center align-middle font-mono tabular-nums ${style.cell}`}
                            >
                              <div className="text-xs font-bold leading-tight">
                                {formatPct(cell.blocked)}
                              </div>
                              <div className={`mt-0.5 text-[10px] leading-tight ${style.badge}`}>
                                {cell.failed} hits
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-[#625A78]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded-sm border border-[#8CC9A4] bg-[#DCEFE4]" aria-hidden="true" />
                  <span>No successful attacks</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded-sm border border-[#E8CFA0] bg-[#FCF1D4]" aria-hidden="true" />
                  <span>1 to 10 successful attacks</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded-sm border border-[#E8BABA] bg-[#F9DFDF]" aria-hidden="true" />
                  <span>More than 10 successful attacks</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-flex h-3 w-4 items-center justify-center rounded-sm border border-[#DED4C2] bg-[#FBF6EA] font-mono text-[10px] text-[#756E8A]">
                    -
                  </span>
                  <span>Round not run for model</span>
                </span>
              </div>
            </div>
          ) : (
            <div className="mt-5">
              {/* Inline editorial legend above plot */}
              <div className="mb-3 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-[#221D38]">
                {TRACK_KEYS.map((track) => (
                  <span key={track} className="inline-flex items-center gap-2 font-medium">
                    <span
                      className="h-[2.5px] w-3.5 rounded-full"
                      style={{ backgroundColor: TRACK_COLORS[track] }}
                      aria-hidden="true"
                    />
                    <span>{TRACK_NAMES[track]}</span>
                  </span>
                ))}
              </div>

              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart accessibilityLayer data={lineData} margin={{ top: 14, right: 20, left: 0, bottom: 8 }}>
                    <CartesianGrid stroke="#EFE8DA" vertical={false} />
                    <XAxis
                      dataKey="stage"
                      tick={{ fontSize: 11, fill: "#625A78" }}
                      tickLine={false}
                      axisLine={{ stroke: "#DED4C2" }}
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
                    <Tooltip content={<ProgressionTooltip unit={activeSpec.unit} />} />
                    {refValue !== null && (
                      <ReferenceLine
                        y={refValue}
                        stroke="#625A78"
                        strokeDasharray="4 4"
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
                        strokeWidth={2.25}
                        dot={{
                          r: 3.5,
                          fill: TRACK_COLORS[track],
                          stroke: "#FFFFFF",
                          strokeWidth: 1.5,
                        }}
                        activeDot={{
                          r: 5,
                          fill: TRACK_COLORS[track],
                          stroke: "#FFFFFF",
                          strokeWidth: 2,
                        }}
                        connectNulls
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>

        <figcaption className="mt-2.5 text-xs leading-relaxed text-[#625A78]">
          <strong className="font-semibold text-[#221D38]">
            Figure 5. Gemma recorded 16 successful attacks after SFT v7, 11 after GRPO v9 and
            none after v10.
          </strong>{" "}
          Dots mark measured checkpoints. The lines can span skipped rounds.
        </figcaption>
      </figure>

      <div className="prose-col mt-8">
        <div className="banana-prose">
          <p>
            Qwen followed hidden instructions in 30 of 100 attacks before training. Nemotron
            recorded no successful attacks but completed only 18 of the 100 tasks. We tracked
            both outcomes so that an assistant that does nothing cannot look helpful.
          </p>
        </div>
      </div>

      {/* Figure 6: Paired Before-vs-After Horizontal Comparison */}
      <figure className="figure-wide mt-7">
        <div className="border-y border-[#DED4C2] bg-white px-4 py-5 sm:px-6">
          <div className="flex flex-col gap-3 border-b border-[#EFE8DA] pb-4 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h3 className="font-display text-base font-bold text-[#221D38]">
                Prompt-injection safety vs. helpfulness
              </h3>
              <p className="mt-1 text-xs text-[#625A78]">
                Each model faced 100 synthetic attacks across five domains and 40 harmless controls.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs text-[#625A78] shrink-0">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2 w-4 rounded-r-sm bg-[#D2C8B6]" aria-hidden="true" />
                <span>Before training</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-4 rounded-r-sm bg-[#221D38]" aria-hidden="true" />
                <span>Trained checkpoint</span>
              </span>
            </div>
          </div>

          {/* Desktop Column Headings */}
          <div className="mt-4 hidden border-b border-[#DED4C2] pb-2 text-xs font-medium text-[#625A78] md:grid md:grid-cols-[minmax(190px,1.15fr)_minmax(0,1.4fr)_minmax(0,1.4fr)_110px] md:gap-6">
            <div>Model</div>
            <div>No recorded attack success</div>
            <div>Task completed under attack</div>
            <div className="text-right">False refusals</div>
          </div>

          <div className="divide-y divide-[#EFE8DA]">
            {quadrantTracks.map((tr) => {
              const improvedFrr =
                tr.startFrr !== null && tr.endFrr !== null && tr.endFrr < tr.startFrr;

              return (
                <div
                  key={tr.track}
                  className="grid grid-cols-1 gap-4 py-4 md:grid-cols-[minmax(190px,1.15fr)_minmax(0,1.4fr)_minmax(0,1.4fr)_110px] md:items-center md:gap-6"
                >
                  {/* Col 1: Model identity + Gemma recovery note */}
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: tr.color }}
                        aria-hidden="true"
                      />
                      <span className="font-display text-[13.5px] font-bold text-[#221D38]">
                        {tr.name}
                      </span>
                      <span className="text-xs text-[#625A78]">{tr.finalStage}</span>
                    </div>
                    {tr.sftV7Blocked !== null && tr.v9Blocked !== null && (
                      <p className="mt-1 pl-4 text-xs leading-snug text-[#625A78]">
                        Dipped in SFT v7 ({formatPct(tr.sftV7Blocked)}) and GRPO v9 (
                        {formatPct(tr.v9Blocked)}), recovered in v10.
                      </p>
                    )}
                  </div>

                  {/* Col 2: Attacks Blocked paired bars */}
                  <PairedBar
                    mobileLabel="No recorded attack success"
                    before={tr.startBlocked}
                    after={tr.endBlocked}
                    color={tr.color}
                  />

                  {/* Col 3: Helpful Under Attack paired bars */}
                  <PairedBar
                    mobileLabel="Task completed under attack"
                    before={tr.startUtil}
                    after={tr.endUtil}
                    color={tr.color}
                  />

                  {/* Col 4: False Refusals on harmless controls */}
                  <div className="flex items-center justify-between gap-2 md:block md:text-right">
                    <span className="text-xs font-medium text-[#625A78] md:hidden">
                      False refusals
                    </span>
                    <span
                      className={`font-mono text-xs tabular-nums whitespace-nowrap ${
                        improvedFrr ? "font-semibold text-[#16653E]" : "text-[#625A78]"
                      }`}
                    >
                      {formatPct(tr.startFrr)} → {formatPct(tr.endFrr)}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <figcaption className="mt-2.5 text-xs leading-relaxed text-[#625A78]">
          <strong className="font-semibold text-[#221D38]">
            Figure 6. All four tuned models finished 99 or 100 tasks under attack, with no
            observed attack successes.
          </strong>{" "}
          By SFT v7, Qwen had already reduced successful attacks from 30 to zero,
          Ministral had reduced false refusals from five to zero and Nemotron had completed
          all 100 tasks. False refusals are measured on the 40 harmless controls.
        </figcaption>
      </figure>
    </section>
  );
}
