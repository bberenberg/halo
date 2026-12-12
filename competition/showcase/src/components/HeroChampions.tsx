import { useState } from "react";
import { ArrowDownRight } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import { TRACK_COLORS, TRACK_NAMES, computeAggregate } from "../lib/aggregate";
import {
  MODEL_FOOTPRINTS,
  type ProportionCI,
  formatWilsonBracket,
  wilsonInterval,
} from "../lib/stats";

interface HeroChampionsProps {
  champions: EvalRun[];
  runs: EvalRun[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
  onSelectTrackForTable: (track: string) => void;
}

type LeapMetric = "ood_strict" | "pa_solve" | "agg_score";
type ViewMode = "range" | "frontier";

const TRACK_SIZE_ORDER = ["ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron"] as const;
type TrackOrderKey = (typeof TRACK_SIZE_ORDER)[number];

const MODEL_HARDWARE_NOTES: Record<TrackOrderKey, string> = {
  "ft-hf": "2.39 GB MLX · 8-16 GB Mac",
  "ft-mistral": "7.62 GB MLX · 16-24 GB Mac",
  "ft-gemma": "14.23 GB MLX · 32 GB+ Mac",
  "ft-nemotron": "3B active · 32 GB+ Mac",
};

const SHORT_PLOT_NAMES: Record<TrackOrderKey, string> = {
  "ft-hf": "Qwen 4B",
  "ft-mistral": "Ministral 14B",
  "ft-gemma": "Gemma 26B",
  "ft-nemotron": "Nemotron 30B",
};

const LABEL_OFFSETS: Record<
  TrackOrderKey,
  { dx: number; dy: number; anchor: "start" | "middle" | "end" }
> = {
  "ft-hf": { dx: -6, dy: -16, anchor: "start" },
  "ft-mistral": { dx: 10, dy: -16, anchor: "start" },
  "ft-gemma": { dx: -10, dy: 18, anchor: "end" },
  "ft-nemotron": { dx: 12, dy: 4, anchor: "start" },
};

const AXIS_MIN = 20;
const AXIS_MAX = 106;
const AXIS_TICKS = [20, 40, 60, 80, 100];

const RAM_MIN = 2.5;
const RAM_MAX = 20.5;
const RAM_TICKS = [4, 8, 12, 16, 20];

const toTrackPct = (val: number) =>
  Math.max(0, Math.min(100, ((val - AXIS_MIN) / (AXIS_MAX - AXIS_MIN)) * 100));

function metricCount(run: EvalRun, metric: LeapMetric): { k: number; n: number } | null {
  if (metric === "ood_strict" && run.ood_passed !== null && run.ood_total !== null) {
    return { k: run.ood_passed, n: run.ood_total };
  }
  if (metric === "pa_solve" && run.pa_passed !== null && run.pa_total !== null) {
    return { k: run.pa_passed, n: run.pa_total };
  }
  return null;
}

export function HeroChampions({
  champions,
  runs,
  referenceApi,
  weights,
  asrPenaltyMult,
  onSelectTrackForTable,
}: HeroChampionsProps) {
  const [metric, setMetric] = useState<LeapMetric>("ood_strict");
  const [viewMode, setViewMode] = useState<ViewMode>("range");
  const [focusedTrack, setFocusedTrack] = useState<TrackOrderKey | null>(null);

  const bySize = TRACK_SIZE_ORDER.map((track) => {
    const raw = champions.find((c) => c.track === track);
    const baseRun = runs.find((r) => r.track === track && r.wave === "base") ?? null;
    if (!raw || !baseRun) return null;
    const agg = computeAggregate(raw, weights, asrPenaltyMult);
    const baseAgg = computeAggregate(baseRun, weights, asrPenaltyMult);
    const footprint = MODEL_FOOTPRINTS[track];
    return { track, raw, baseRun, agg, baseAgg, footprint };
  }).filter((item): item is NonNullable<typeof item> => item !== null);

  const getPairValues = (item: (typeof bySize)[number]) => {
    if (metric === "ood_strict") {
      const baseCnt = metricCount(item.baseRun, "ood_strict");
      const finalCnt = metricCount(item.raw, "ood_strict");
      return {
        base: item.baseRun.ood_strict ?? 0,
        final: item.raw.ood_strict ?? 0,
        unit: "%",
        baseCnt,
        finalCnt,
        finalCi: finalCnt ? wilsonInterval(finalCnt.k, finalCnt.n) : null,
      };
    }
    if (metric === "pa_solve") {
      const baseCnt = metricCount(item.baseRun, "pa_solve");
      const finalCnt = metricCount(item.raw, "pa_solve");
      return {
        base: item.baseRun.pa_solve ?? 0,
        final: item.raw.pa_solve ?? 0,
        unit: "%",
        baseCnt,
        finalCnt,
        finalCi: finalCnt ? wilsonInterval(finalCnt.k, finalCnt.n) : null,
      };
    }
    return {
      base: item.baseAgg.score ?? 0,
      final: item.agg.score ?? 0,
      unit: "",
      baseCnt: null,
      finalCnt: null,
      finalCi: null as ProportionCI | null,
    };
  };

  const refVal =
    metric === "ood_strict"
      ? referenceApi.ood160
      : metric === "pa_solve"
        ? referenceApi.pa720
        : null;

  const refPct = refVal !== null ? toTrackPct(refVal) : null;
  const activeFocus = focusedTrack ? bySize.find((b) => b.track === focusedTrack) ?? null : null;

  const svgW = 840;
  const svgH = 336;
  const padL = 56;
  const padR = 160;
  const padT = 28;
  const padB = 48;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const yMin = metric === "agg_score" ? 50 : 25;
  const yMax = metric === "agg_score" ? 96 : 104;
  const yTicks = metric === "agg_score" ? [55, 65, 75, 85, 95] : [40, 60, 80, 100];
  const xPos = (ramGb: number) => padL + ((ramGb - RAM_MIN) / (RAM_MAX - RAM_MIN)) * plotW;
  const yPos = (val: number) => padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;

  return (
    <section id="overview" className="scroll-mt-20 pt-8 sm:pt-12">
      <div className="prose-col">
        <h1 className="font-display text-[1.9rem] sm:text-[2.6rem] font-bold leading-[1.1] tracking-[-0.015em] text-[#221D38]">
          Post-training four local models for Banana
        </h1>

        <p className="mt-4 text-[13px] text-[#625A78]">
          Team lead:{" "}
          <a
            href="https://github.com/bberenberg"
            target="_blank"
            rel="noreferrer"
            className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
          >
            @bberenberg
          </a>{" "}
          (Boris Berenberg) · Local AI for{" "}
          <a
            href="https://bananatheapp.com/"
            target="_blank"
            rel="noreferrer"
            className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
          >
            Banana
          </a>{" "}
          ·{" "}
          <a
            href="./paper/"
            className="font-medium text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
          >
            Technical paper
          </a>
        </p>

        <div className="banana-prose mt-7 space-y-4">
          <p>
            <a href="https://bananatheapp.com/" target="_blank" rel="noreferrer">
              Banana
            </a>{" "}
            is an{" "}
            <a href="https://github.com/AbregaInc/banana" target="_blank" rel="noreferrer">
              open-source
            </a>{" "}
            planner for iPhone, iPad, and Mac. Its assistant runs on your Mac so your calendars,
            mail, reminders, and notes stay on the machine.
          </p>

          <p className="font-semibold text-[#221D38]">
            We fine-tuned four open models sized to different Macs, from 4B to 30B parameters. All
            four outscored Mistral Large 4 in the original 160-case evaluation and again on 138
            cases after checking the prompts and actions. The models won 65% to 72.5% of 40 blind
            comparisons against it.
          </p>

          <p>
            In{" "}
            <a
              href="https://bananatheapp.com/blog/building-my-own-agent-harness/"
              target="_blank"
              rel="noreferrer"
            >
              an earlier post on Banana&apos;s email agent
            </a>
            , moving to Pi Durable and adding an{" "}
            <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ask_owner</code> tool
            dropped unsafe drafts from 33 to 1 across 237 real threads. The base models still caused
            trouble on multi-app tasks. Off the shelf, they leaked private calendar titles in
            outgoing replies and followed instructions hidden inside incoming emails. To fix that
            behavior across smaller Macs too, we trained the weights.
          </p>
        </div>

        <div className="mt-6 flex flex-wrap items-center gap-4">
          <a href="./playground/" className="banana-btn px-4 py-2 text-[13px]">
            <span>Try the live playground</span>
            <ArrowDownRight className="h-4 w-4" aria-hidden="true" />
          </a>
          <a
            href="./paper/"
            className="text-[13px] font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
          >
            Read the technical paper
          </a>
          <a
            href="#trajectories"
            className="text-[13px] font-medium text-[#625A78] underline decoration-[#DED4C2] underline-offset-4 hover:text-[#221D38]"
          >
            Jump to transcripts
          </a>
        </div>
      </div>

      {/* Figure 1: Horizontal Range Dot-Plot OR Memory Frontier Scatter */}
      <figure className="figure-wide mt-10">
        <div className="border-y border-[#DED4C2] bg-white px-4 py-6 sm:px-6">
          <div className="flex flex-col gap-4 border-b border-[#EFE8DA] pb-4">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <h2 className="font-display text-base font-bold text-[#221D38]">
                  Scores before and after training
                </h2>
                <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#625A78]">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="h-2.5 w-2.5 rounded-full border-2 border-[#756E8A] bg-white"
                      aria-hidden="true"
                    />
                    <span>Original weights</span>
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-full bg-[#221D38]" aria-hidden="true" />
                    <span>Trained model</span>
                  </span>
                  <span>
                    {viewMode === "frontier"
                      ? "X-axis: estimated 4-bit resident Mac RAM"
                      : "Ordered by model size"}
                  </span>
                </div>
              </div>

              <div
                className="flex flex-wrap items-center gap-2"
                role="group"
                aria-label="Select chart layout"
              >
                {(
                  [
                    { id: "range", label: "Before vs. after" },
                    { id: "frontier", label: "Memory frontier" },
                  ] as const
                ).map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => setViewMode(mode.id)}
                    className={`rounded-sm border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                      viewMode === mode.id
                        ? "border-[#221D38] bg-[#221D38] text-[#FBF6EA]"
                        : "border-[#DED4C2] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap gap-5" role="group" aria-label="Select dot plot benchmark">
              {(
                [
                  { id: "ood_strict", label: "OOD tasks (160)" },
                  { id: "pa_solve", label: "Standard tasks (720)" },
                  { id: "agg_score", label: "Overall score (0-100)" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setMetric(opt.id)}
                  className={`border-b-2 pb-1 text-xs font-medium transition-colors whitespace-nowrap ${
                    metric === opt.id
                      ? "border-[#221D38] text-[#221D38]"
                      : "border-transparent text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {viewMode === "range" ? (
            <>
              <div className="mt-4 hidden sm:flex items-end gap-4 px-2">
                <div className="w-[220px] shrink-0 text-xs font-medium text-[#625A78]">Model</div>
                <div className="relative h-9 flex-1">
                  {refVal !== null && refPct !== null && (
                    <div
                      className="absolute top-0 whitespace-nowrap text-[11px] font-medium text-[#16653E]"
                      style={{ left: `${refPct}%`, transform: "translateX(-50%)" }}
                    >
                      Mistral Large 4 ({refVal.toFixed(1)}%)
                    </div>
                  )}
                  {AXIS_TICKS.map((t) => (
                    <div
                      key={t}
                      className="absolute bottom-0 font-mono text-[11px] text-[#756E8A] tabular-nums"
                      style={{
                        left: `${toTrackPct(t)}%`,
                        transform: t === AXIS_MIN ? "none" : "translateX(-50%)",
                      }}
                    >
                      {metric === "agg_score" ? t : `${t}%`}
                    </div>
                  ))}
                </div>
                <div className="w-[144px] shrink-0 text-right text-xs font-medium text-[#625A78]">
                  Gain &amp; 95% CI
                </div>
              </div>

              {refVal !== null && (
                <div className="mt-3 flex items-center justify-between text-xs text-[#625A78] sm:hidden">
                  <span>Dashed line: Mistral Large 4</span>
                  <span className="font-mono font-semibold text-[#16653E] tabular-nums">
                    {refVal.toFixed(1)}%
                  </span>
                </div>
              )}

              <div className="relative mt-2 border-t border-[#EFE8DA]">
                <div className="pointer-events-none absolute inset-0 hidden sm:flex gap-4 px-2">
                  <div className="w-[220px] shrink-0" />
                  <div className="relative flex-1">
                    {refPct !== null && (
                      <>
                        <div
                          className="absolute top-0 bottom-0 right-0 bg-[#EDF7F0]/60"
                          style={{ left: `${refPct}%` }}
                        />
                        <div
                          className="absolute top-0 bottom-0 border-l border-dashed border-[#16653E]/70"
                          style={{ left: `${refPct}%` }}
                        />
                      </>
                    )}
                    {AXIS_TICKS.map((t) => (
                      <div
                        key={t}
                        className="absolute top-0 bottom-0 border-l border-[#EFE8DA]"
                        style={{ left: `${toTrackPct(t)}%` }}
                      />
                    ))}
                  </div>
                  <div className="w-[144px] shrink-0" />
                </div>

                <div className="divide-y divide-[#EFE8DA]">
                  {bySize.map((item) => {
                    const pair = getPairValues(item);
                    const leftPct = toTrackPct(Math.min(pair.base, pair.final));
                    const rightPct = toTrackPct(Math.max(pair.base, pair.final));
                    const basePct = toTrackPct(pair.base);
                    const finalPct = toTrackPct(pair.final);
                    const delta = pair.final - pair.base;
                    const color = TRACK_COLORS[item.track] ?? "#2460CC";
                    const dimmed = focusedTrack !== null && focusedTrack !== item.track;

                    return (
                      <button
                        key={item.track}
                        type="button"
                        onMouseEnter={() => setFocusedTrack(item.track)}
                        onMouseLeave={() => setFocusedTrack(null)}
                        onClick={() => onSelectTrackForTable(item.track)}
                        style={{ opacity: dimmed ? 0.35 : 1 }}
                        className="relative z-10 flex w-full flex-col gap-2 px-2 py-4 text-left transition-colors hover:bg-[#FBF6EA]/70 sm:flex-row sm:items-center sm:gap-4"
                      >
                        <div className="flex items-baseline justify-between gap-2 sm:block sm:w-[220px] sm:shrink-0">
                          <div>
                            <div className="flex items-center gap-2">
                              <span
                                className="h-2.5 w-2.5 shrink-0 rounded-full"
                                style={{ backgroundColor: color }}
                                aria-hidden="true"
                              />
                              <span className="font-display text-[13.5px] font-bold text-[#221D38]">
                                {TRACK_NAMES[item.track] ?? item.raw.model_family}
                              </span>
                            </div>
                            <div className="mt-0.5 pl-4 text-xs text-[#625A78]">
                              {MODEL_HARDWARE_NOTES[item.track]}
                            </div>
                          </div>

                          <div className="shrink-0 font-mono text-xs tabular-nums sm:hidden">
                            <span className="text-[#625A78]">
                              {pair.base.toFixed(1)}
                              {pair.unit}
                            </span>
                            <span className="mx-1 text-[#756E8A]">-&gt;</span>
                            <span className="font-bold text-[#221D38]">
                              {pair.final.toFixed(1)}
                              {pair.unit}
                            </span>
                            <span className="ml-1.5 font-semibold text-[#16653E]">
                              ({delta >= 0 ? "+" : ""}
                              {delta.toFixed(1)})
                            </span>
                          </div>
                        </div>

                        <div className="relative flex h-8 flex-1 items-center">
                          <div className="h-[1px] w-full bg-[#DED4C2]" />

                          {refPct !== null && (
                            <div
                              className="sm:hidden absolute top-1 bottom-1 border-l border-dashed border-[#16653E]/70"
                              style={{ left: `${refPct}%` }}
                            />
                          )}

                          <div
                            className="absolute h-[4px] rounded-full"
                            style={{
                              left: `${leftPct}%`,
                              width: `${Math.max(1, rightPct - leftPct)}%`,
                              backgroundColor: color,
                            }}
                          />

                          <span
                            className="hidden sm:block absolute whitespace-nowrap pr-2.5 font-mono text-[11px] font-medium text-[#625A78] tabular-nums"
                            style={{ right: `${100 - basePct}%` }}
                          >
                            {pair.base.toFixed(1)}
                            {pair.unit}
                          </span>

                          <span
                            className="absolute h-3 w-3 -translate-x-1/2 rounded-full border-2 border-[#756E8A] bg-white"
                            style={{ left: `${basePct}%` }}
                            aria-hidden="true"
                          />

                          <span
                            className="absolute h-3.5 w-3.5 -translate-x-1/2 rounded-full border-2 border-white"
                            style={{ left: `${finalPct}%`, backgroundColor: color }}
                            aria-hidden="true"
                          />

                          <span
                            className="hidden sm:block absolute whitespace-nowrap pl-3 font-mono text-xs font-bold text-[#221D38] tabular-nums"
                            style={{ left: `${finalPct}%` }}
                          >
                            {pair.final.toFixed(1)}
                            {pair.unit}
                          </span>
                        </div>

                        <div className="hidden sm:block w-[144px] shrink-0 text-right font-mono tabular-nums">
                          <div className="text-sm font-bold text-[#16653E]">
                            {delta >= 0 ? "+" : ""}
                            {delta.toFixed(1)}
                          </div>
                          {pair.finalCnt && pair.finalCi ? (
                            <div className="text-[10.5px] text-[#625A78] whitespace-nowrap">
                              {pair.finalCnt.k}/{pair.finalCnt.n} {formatWilsonBracket(pair.finalCi)}
                            </div>
                          ) : (
                            <div className="text-[10.5px] text-[#625A78]">10-metric agg</div>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            <div className="mt-4">
              <div className="overflow-x-auto">
                <svg
                  viewBox={`0 0 ${svgW} ${svgH}`}
                  className="h-auto min-w-[620px] w-full select-none"
                  role="img"
                  aria-label="Scatter plot comparing estimated 4-bit Mac resident memory against task accuracy before and after post-training"
                >
                  {refVal !== null && (
                    <g>
                      <rect
                        x={padL}
                        y={padT}
                        width={plotW}
                        height={Math.max(0, yPos(refVal) - padT)}
                        fill="#EDF7F0"
                        opacity="0.7"
                      />
                      <line
                        x1={padL}
                        x2={padL + plotW}
                        y1={yPos(refVal)}
                        y2={yPos(refVal)}
                        stroke="#16653E"
                        strokeDasharray="5 4"
                        strokeWidth="1.5"
                      />
                      <text
                        x={padL + plotW - 6}
                        y={yPos(refVal) + 14}
                        textAnchor="end"
                        fill="#16653E"
                        fontSize="11"
                        fontWeight="600"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        Mistral Large 4 cloud API ({refVal.toFixed(1)}%)
                      </text>
                    </g>
                  )}

                  {yTicks.map((tick) => {
                    const y = yPos(tick);
                    return (
                      <g key={tick}>
                        <line x1={padL} x2={padL + plotW} y1={y} y2={y} stroke="#EFE8DA" />
                        <text
                          x={padL - 8}
                          y={y + 4}
                          textAnchor="end"
                          fill="#625A78"
                          fontSize="11"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {metric === "agg_score" ? tick : `${tick}%`}
                        </text>
                      </g>
                    );
                  })}

                  {RAM_TICKS.map((gb) => {
                    const x = xPos(gb);
                    return (
                      <g key={gb}>
                        <line x1={x} x2={x} y1={padT} y2={padT + plotH} stroke="#EFE8DA" />
                        <text
                          x={x}
                          y={padT + plotH + 18}
                          textAnchor="middle"
                          fill="#625A78"
                          fontSize="11"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {gb} GB
                        </text>
                      </g>
                    );
                  })}

                  <line
                    x1={padL}
                    x2={padL + plotW}
                    y1={padT + plotH}
                    y2={padT + plotH}
                    stroke="#DED4C2"
                  />
                  <line x1={padL} x2={padL} y1={padT} y2={padT + plotH} stroke="#DED4C2" />

                  <text
                    x={padL + plotW / 2}
                    y={svgH - 8}
                    textAnchor="middle"
                    fill="#625A78"
                    fontSize="11"
                  >
                    Estimated 4-bit resident Mac RAM (GB)
                  </text>

                  <polyline
                    fill="none"
                    stroke="#221D38"
                    strokeWidth="1.25"
                    strokeDasharray="3 3"
                    opacity="0.35"
                    points={bySize
                      .map((item) => {
                        const pair = getPairValues(item);
                        return `${xPos(item.footprint.residentRamGb).toFixed(1)},${yPos(pair.final).toFixed(1)}`;
                      })
                      .join(" ")}
                  />

                  {bySize.map((item) => {
                    const pair = getPairValues(item);
                    const cx = xPos(item.footprint.residentRamGb);
                    const yBase = yPos(pair.base);
                    const yFinal = yPos(pair.final);
                    const color = TRACK_COLORS[item.track] ?? "#2460CC";
                    const dimmed = focusedTrack !== null && focusedTrack !== item.track;
                    const offset = LABEL_OFFSETS[item.track];

                    return (
                      <g
                        key={item.track}
                        style={{ opacity: dimmed ? 0.3 : 1, cursor: "pointer" }}
                        onMouseEnter={() => setFocusedTrack(item.track)}
                        onMouseLeave={() => setFocusedTrack(null)}
                        onClick={() => onSelectTrackForTable(item.track)}
                      >
                        <line
                          x1={cx}
                          x2={cx}
                          y1={yBase}
                          y2={yFinal}
                          stroke={color}
                          strokeWidth="2"
                          opacity="0.55"
                        />

                        {pair.finalCi && (
                          <g stroke={color} strokeWidth="1.6" opacity="0.85">
                            <line
                              x1={cx}
                              x2={cx}
                              y1={yPos(pair.finalCi.upper)}
                              y2={yPos(pair.finalCi.lower)}
                            />
                            <line
                              x1={cx - 4}
                              x2={cx + 4}
                              y1={yPos(pair.finalCi.upper)}
                              y2={yPos(pair.finalCi.upper)}
                            />
                            <line
                              x1={cx - 4}
                              x2={cx + 4}
                              y1={yPos(pair.finalCi.lower)}
                              y2={yPos(pair.finalCi.lower)}
                            />
                          </g>
                        )}

                        <circle
                          cx={cx}
                          cy={yBase}
                          r={4.5}
                          fill="#FFFFFF"
                          stroke="#756E8A"
                          strokeWidth="2"
                        />
                        <circle
                          cx={cx}
                          cy={yFinal}
                          r={6}
                          fill={color}
                          stroke="#FFFFFF"
                          strokeWidth="2"
                        />

                        <text
                          x={cx + offset.dx}
                          y={yFinal + offset.dy}
                          textAnchor={offset.anchor}
                          fill="#221D38"
                          fontSize="11.5"
                          fontWeight="700"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {SHORT_PLOT_NAMES[item.track]} · {pair.final.toFixed(1)}
                          {pair.unit}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#EFE8DA] pt-3 text-xs text-[#625A78]">
                {activeFocus ? (
                  (() => {
                    const pair = getPairValues(activeFocus);
                    return (
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#221D38]">
                        <span className="font-display font-bold">
                          {TRACK_NAMES[activeFocus.track]}
                        </span>
                        <span className="text-[#625A78]">{activeFocus.footprint.mlxNote}</span>
                        <span className="font-mono tabular-nums">
                          {pair.base.toFixed(1)}
                          {pair.unit} -&gt; <strong>{pair.final.toFixed(1)}{pair.unit}</strong>{" "}
                          {pair.finalCnt && pair.finalCi
                            ? `(${pair.finalCnt.k}/${pair.finalCnt.n}, 95% CI ${pair.finalCi.lower.toFixed(1)}-${pair.finalCi.upper.toFixed(1)}%)`
                            : ""}
                        </span>
                      </div>
                    );
                  })()
                ) : (
                  <span>
                    Hover a point for exact counts and 95% Wilson CIs, or click to filter the scoreboard.
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        <figcaption className="mt-2.5 text-xs leading-relaxed text-[#625A78]">
          <strong className="font-semibold text-[#221D38]">
            Figure 1. The four tuned checkpoints scored above Mistral Large 4 on the second test set.
          </strong>{" "}
          Bars and vertical whiskers show OOD tasks (n = 160) and standard tasks (n = 720) with
          two-sided 95% Wilson intervals. Mistral Large 4 API scores {referenceApi.ood160.toFixed(1)}%
          on OOD and {referenceApi.pa720.toFixed(1)}% standard. Click any row or point to filter the
          scoreboard.
        </figcaption>
      </figure>
    </section>
  );
}
