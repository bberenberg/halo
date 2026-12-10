import { useState } from "react";
import { SlidersHorizontal, ArrowDownRight } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import {
  DEFAULT_WEIGHTS,
  TRACK_COLORS,
  TRACK_NAMES,
  computeAggregate,
} from "../lib/aggregate";

interface HeroChampionsProps {
  champions: EvalRun[];
  runs: EvalRun[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
  onSelectTrackForTable: (track: string) => void;
  onOpenWeightExplorer: () => void;
}

type LeapMetric = "ood_strict" | "pa_solve" | "agg_score";

const TRACK_SIZE_ORDER = ["ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron"] as const;

const TRACK_TIER_BADGES: Record<string, { chip: string; bg: string }> = {
  "ft-hf": { chip: "8–16 GB Mac · 2.4 GB MLX", bg: "#CBE4F6" },
  "ft-mistral": { chip: "16–24 GB Mac · 7.6 GB MLX", bg: "#FDF0C4" },
  "ft-gemma": { chip: "32 GB+ Mac · 4B active", bg: "#D3F0E2" },
  "ft-nemotron": { chip: "32 GB+ Mac · 3B active", bg: "#E4DBF6" },
};

const LEAP_SHORT_LABELS: Record<string, { name: string; sub: string }> = {
  "ft-hf": { name: "Qwen 3.5 (4B)", sub: "2.4 GB · 8–16 GB Mac" },
  "ft-mistral": { name: "Ministral 3 (14B)", sub: "7.6 GB · 16–24 GB Mac" },
  "ft-gemma": { name: "Gemma 4 (26B)", sub: "4B active · 32 GB+ Mac" },
  "ft-nemotron": { name: "Nemotron 3.5 (30B)", sub: "3B active · 32 GB+ Mac" },
};

export function HeroChampions({
  champions,
  runs,
  referenceApi,
  weights,
  asrPenaltyMult,
  onSelectTrackForTable,
  onOpenWeightExplorer,
}: HeroChampionsProps) {
  const [metric, setMetric] = useState<LeapMetric>("ood_strict");
  const [focusedTrack, setFocusedTrack] = useState<string | null>(null);

  const isCustomWeights = Object.keys(DEFAULT_WEIGHTS).some(
    (k) => weights[k as keyof AggregateWeights] !== DEFAULT_WEIGHTS[k as keyof AggregateWeights],
  );

  const bySize = TRACK_SIZE_ORDER.map((track) => {
    const raw = champions.find((c) => c.track === track);
    const baseRun = runs.find((r) => r.track === track && r.wave === "base") ?? null;
    if (!raw || !baseRun) return null;
    const agg = computeAggregate(raw, weights, asrPenaltyMult);
    const baseAgg = computeAggregate(baseRun, weights, asrPenaltyMult);
    return { track, raw, baseRun, agg, baseAgg };
  }).filter((item): item is NonNullable<typeof item> => item !== null);

  const rankByTrack: Record<string, number> = {};
  [...bySize]
    .sort((a, b) => (b.agg.score ?? -1) - (a.agg.score ?? -1))
    .forEach((item, idx) => {
      rankByTrack[item.track] = idx + 1;
    });

  const getPairValues = (item: (typeof bySize)[number]) => {
    if (metric === "ood_strict") {
      return { base: item.baseRun.ood_strict ?? 0, final: item.raw.ood_strict ?? 0, unit: "%" };
    }
    if (metric === "pa_solve") {
      return { base: item.baseRun.pa_solve ?? 0, final: item.raw.pa_solve ?? 0, unit: "%" };
    }
    return { base: item.baseAgg.score ?? 0, final: item.agg.score ?? 0, unit: "" };
  };

  const refVal =
    metric === "ood_strict"
      ? referenceApi.ood160
      : metric === "pa_solve"
        ? referenceApi.pa720
        : null;

  const allValues = bySize.flatMap((item) => {
    const p = getPairValues(item);
    return [p.base, p.final];
  });
  if (refVal !== null) allValues.push(refVal);

  const rawMin = allValues.length ? Math.min(...allValues) : 30;
  const rawMax = allValues.length ? Math.max(...allValues) : 100;
  const yMin = Math.max(0, Math.floor((rawMin - 8) / 10) * 10);
  const yMax = Math.min(100, Math.ceil((rawMax + 5) / 5) * 5);

  // Desktop vertical arrow plot geometry
  const W = 920;
  const H = 356;
  const padL = 62;
  const padR = 28;
  const padT = 56;
  const padB = 64;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const mapY = (v: number) => padT + plotH * (1 - (v - yMin) / Math.max(1, yMax - yMin));

  // Mobile horizontal arrow plot geometry
  const MW = 340;
  const MH = 250;
  const mPadL = 16;
  const mPadR = 16;
  const mPadT = 28;
  const mPadB = 22;
  const mPlotW = MW - mPadL - mPadR;
  const mapMX = (v: number) => mPadL + mPlotW * ((v - yMin) / Math.max(1, yMax - yMin));

  const ticks: number[] = [];
  for (let t = Math.ceil(yMin / 10) * 10; t <= yMax; t += 10) {
    ticks.push(t);
  }

  return (
    <section id="overview" className="scroll-mt-20 pt-8 sm:pt-12">
      <div className="prose-col">
        <p className="font-mono text-[13px] font-medium text-[#625A78]">
          Banana / Engineering · Local AI
        </p>

        <h1 className="mt-3 font-display text-[1.9rem] sm:text-[2.6rem] font-bold leading-[1.08] tracking-[-0.035em] text-[#221D38]">
          We trained four local models for Banana. Every size beat Mistral Large 4.
        </h1>

        <p className="mt-4 font-mono text-[13px] text-[#625A78]">
          By{" "}
          <a
            href="https://github.com/bberenberg"
            target="_blank"
            rel="noreferrer"
            className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
          >
            Boris Berenberg
          </a>{" "}
          · Local models for{" "}
          <a
            href="https://bananatheapp.com/"
            target="_blank"
            rel="noreferrer"
            className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
          >
            Banana
          </a>{" "}
          · Four open checkpoints (4B to 30B)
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
            daily planner for iPhone, iPad, and Mac. Its assistant runs on your Mac so calendars,
            email threads, reminders, and notes never leave your hardware.
          </p>

          <p className="font-semibold text-[#221D38]">
            We trained four open models—one for each Mac memory size, from 4B to 30B—inside a
            five-app sandbox. Every model beats Mistral Large 4 on unseen tasks, wins 65% to 73% of
            blind judge matchups, and blocks 100% of prompt-injection attacks.
          </p>

          <p>
            In{" "}
            <a
              href="https://bananatheapp.com/blog/building-my-own-agent-harness/"
              target="_blank"
              rel="noreferrer"
            >
              earlier work on Banana&apos;s email agent
            </a>
            , switching to Pi Durable (a crash-safe tool loop) and better tools cut unsafe drafts
            from 33 to 1 across 237 real threads. Good tools took us far, yet off-the-shelf open
            models still leaked private calendar titles, invented confirmations, and obeyed
            hidden commands buried inside emails. Fixing those habits meant training the weights.
          </p>
        </div>

        <div className="mt-6 flex flex-wrap items-center gap-3">
          <a href="#trajectories" className="banana-btn px-4 py-2 text-[13px]">
            <span>Read real transcripts</span>
            <ArrowDownRight className="h-4 w-4" aria-hidden="true" />
          </a>

          <button
            type="button"
            onClick={onOpenWeightExplorer}
            className="inline-flex min-h-[40px] items-center gap-2 rounded-md border-2 border-[#CFC2AC] bg-white px-3.5 py-2 font-mono text-[13px] font-medium text-[#221D38] transition-colors hover:border-[#221D38] hover:bg-[#FBF6EA]"
          >
            <SlidersHorizontal className="h-4 w-4 text-[#625A78]" aria-hidden="true" />
            <span>{isCustomWeights ? "Custom ranking weights active" : "Adjust ranking weights"}</span>
          </button>
        </div>
      </div>

      {/* Live Visual 1: Interactive Size-vs-Accuracy Leap Vector Chart */}
      <figure className="figure-wide mt-9">
        <div className="rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:p-6">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <h2 className="font-display text-[15px] font-bold text-[#221D38]">
                Before and after training, across every model size
              </h2>
              <p className="mt-0.5 text-xs text-[#625A78]">
                Hollow circle = original weights · Filled circle = trained model · Models ordered smallest to largest
              </p>
            </div>

            <div className="flex shrink-0 flex-wrap gap-1.5" role="group" aria-label="Select leap chart benchmark">
              {(
                [
                  { id: "ood_strict", label: "Unseen Tasks (160)" },
                  { id: "pa_solve", label: "Standard Tasks (720)" },
                  { id: "agg_score", label: "Overall Score (0–100)" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setMetric(opt.id)}
                  className={`rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap ${
                    metric === opt.id
                      ? "bg-[#221D38] text-[#FBF6EA]"
                      : "border border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Desktop vertical arrow SVG */}
          <div className="mt-4 hidden sm:block">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Arrow plot showing before and after scores for Qwen 3.5 4B, Ministral 3 14B, Gemma 4 26B, and Nemotron 3.5 30B"
            >
              {/* Shaded band above Mistral Large 4 + collision-free pill ABOVE padT */}
              {refVal !== null && (
                <g>
                  <rect
                    x={padL}
                    y={padT}
                    width={plotW}
                    height={Math.max(0, mapY(refVal) - padT)}
                    fill="#ECFDF5"
                    fillOpacity={0.75}
                  />
                  <rect
                    x={W - padR - 302}
                    y={10}
                    width={302}
                    height={24}
                    rx={5}
                    fill="#ECFDF5"
                    stroke="#A7F3D0"
                    strokeWidth={1}
                  />
                  <text
                    x={W - padR - 12}
                    y={26}
                    textAnchor="end"
                    fill="#047857"
                    fontSize={11.5}
                    fontWeight={600}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  >
                    Green zone beats Mistral Large 4 ({refVal.toFixed(1)}%)
                  </text>
                </g>
              )}

              {/* Horizontal gridlines */}
              {ticks.map((t) => {
                const y = mapY(t);
                return (
                  <g key={t}>
                    <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#E6DCCB" strokeWidth={1} />
                    <text
                      x={padL - 10}
                      y={y + 4}
                      textAnchor="end"
                      fill="#625A78"
                      fontSize={12}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {metric === "agg_score" ? t : `${t}%`}
                    </text>
                  </g>
                );
              })}

              {/* Baseline API dashed line */}
              {refVal !== null && (
                <line
                  x1={padL}
                  x2={W - padR}
                  y1={mapY(refVal)}
                  y2={mapY(refVal)}
                  stroke="#625A78"
                  strokeWidth={1.75}
                  strokeDasharray="6 4"
                />
              )}

              {/* Vertical columns for the four models */}
              {bySize.map((item, i) => {
                const cx = padL + (plotW / bySize.length) * (i + 0.5);
                const pair = getPairValues(item);
                const yBase = mapY(pair.base);
                const yFinal = mapY(pair.final);
                const yMid = (yBase + yFinal) / 2;
                const delta = pair.final - pair.base;
                const color = TRACK_COLORS[item.track] ?? "#2460CC";
                const labels = LEAP_SHORT_LABELS[item.track];
                const dimmed = focusedTrack !== null && focusedTrack !== item.track;

                return (
                  <g
                    key={item.track}
                    opacity={dimmed ? 0.28 : 1}
                    className="cursor-pointer transition-opacity"
                    onMouseEnter={() => setFocusedTrack(item.track)}
                    onMouseLeave={() => setFocusedTrack(null)}
                    onClick={() => onSelectTrackForTable(item.track)}
                  >
                    <line
                      x1={cx}
                      x2={cx}
                      y1={padT}
                      y2={padT + plotH}
                      stroke="#F2EAD8"
                      strokeWidth={1}
                      strokeDasharray="2 4"
                    />

                    <line
                      x1={cx}
                      x2={cx}
                      y1={yBase - 8}
                      y2={yFinal + 11}
                      stroke={color}
                      strokeWidth={4}
                      strokeLinecap="round"
                    />
                    <polygon
                      points={`${cx},${yFinal + 5} ${cx - 7},${yFinal + 17} ${cx + 7},${yFinal + 17}`}
                      fill={color}
                    />

                    <rect
                      x={cx + 12}
                      y={yMid - 12}
                      width={62}
                      height={22}
                      rx={5}
                      fill="#FFF2BC"
                      stroke={color}
                      strokeWidth={1.5}
                    />
                    <text
                      x={cx + 43}
                      y={yMid + 3}
                      textAnchor="middle"
                      fill="#221D38"
                      fontSize={12}
                      fontWeight={700}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {delta >= 0 ? "+" : ""}
                      {delta.toFixed(1)}
                    </text>

                    <circle
                      cx={cx}
                      cy={yBase}
                      r={7}
                      fill="#FFFFFF"
                      stroke="#625A78"
                      strokeWidth={2.5}
                    />
                    <text
                      x={cx}
                      y={yBase + 22}
                      textAnchor="middle"
                      fill="#625A78"
                      fontSize={12.5}
                      fontWeight={600}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {pair.base.toFixed(1)}
                      {pair.unit}
                    </text>

                    <circle
                      cx={cx}
                      cy={yFinal}
                      r={8.5}
                      fill={color}
                      stroke="#FFFFFF"
                      strokeWidth={2}
                    />
                    <text
                      x={cx}
                      y={Math.max(46, yFinal - 14)}
                      textAnchor="middle"
                      fill="#221D38"
                      fontSize={14}
                      fontWeight={700}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {pair.final.toFixed(1)}
                      {pair.unit}
                    </text>

                    <text
                      x={cx}
                      y={H - 30}
                      textAnchor="middle"
                      fill="#221D38"
                      fontSize={13.5}
                      fontWeight={700}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {labels.name}
                    </text>
                    <text
                      x={cx}
                      y={H - 12}
                      textAnchor="middle"
                      fill="#625A78"
                      fontSize={11.5}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {labels.sub}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Mobile horizontal dumbbell SVG — zero overflow, fits 100% of 390px screens */}
          <div className="mt-4 sm:hidden">
            <svg
              viewBox={`0 0 ${MW} ${MH}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Mobile chart showing before and after scores across all four model sizes"
            >
              {refVal !== null && (
                <g>
                  <rect
                    x={mapMX(refVal)}
                    y={mPadT}
                    width={Math.max(0, MW - mPadR - mapMX(refVal))}
                    height={MH - mPadT - mPadB}
                    fill="#ECFDF5"
                  />
                  <line
                    x1={mapMX(refVal)}
                    x2={mapMX(refVal)}
                    y1={mPadT}
                    y2={MH - mPadB}
                    stroke="#625A78"
                    strokeWidth={1.5}
                    strokeDasharray="4 3"
                  />
                  <text
                    x={mapMX(refVal)}
                    y={16}
                    textAnchor="middle"
                    fill="#047857"
                    fontSize={10}
                    fontWeight={700}
                    fontFamily="IBM Plex Mono, ui-monospace, monospace"
                  >
                    Mistral Large 4 ({refVal.toFixed(1)}%)
                  </text>
                </g>
              )}

              {bySize.map((item, idx) => {
                const pair = getPairValues(item);
                const color = TRACK_COLORS[item.track] ?? "#2460CC";
                const yRow = mPadT + 14 + idx * 52;
                const yLine = yRow + 20;
                const x1 = mapMX(pair.base);
                const x2 = mapMX(pair.final);
                const delta = pair.final - pair.base;

                return (
                  <g key={item.track}>
                    <text
                      x={mPadL}
                      y={yRow}
                      fill="#221D38"
                      fontSize={11.5}
                      fontWeight={700}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                    >
                      {LEAP_SHORT_LABELS[item.track].name}
                    </text>
                    <text
                      x={MW - mPadR}
                      y={yRow}
                      textAnchor="end"
                      fill="#047857"
                      fontSize={11}
                      fontWeight={700}
                      fontFamily="IBM Plex Mono, ui-monospace, monospace"
                      stroke="#FFFFFF"
                      strokeWidth={3.5}
                      paintOrder="stroke"
                    >
                      {pair.base.toFixed(1)} → {pair.final.toFixed(1)}
                      {pair.unit} ({delta >= 0 ? "+" : ""}
                      {delta.toFixed(1)})
                    </text>

                    <line
                      x1={mPadL}
                      x2={MW - mPadR}
                      y1={yLine}
                      y2={yLine}
                      stroke="#E6DCCB"
                      strokeWidth={1}
                    />
                    <line
                      x1={x1}
                      x2={x2 - 5}
                      y1={yLine}
                      y2={yLine}
                      stroke={color}
                      strokeWidth={3.5}
                      strokeLinecap="round"
                    />
                    <circle cx={x1} cy={yLine} r={4.5} fill="#FFFFFF" stroke="#625A78" strokeWidth={2} />
                    <circle cx={x2} cy={yLine} r={5.5} fill={color} stroke="#FFFFFF" strokeWidth={1.5} />
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Interactive 4-Model Selector Strip Below SVG */}
          <div className="mt-4 grid grid-cols-1 gap-3 border-t border-[#E6DCCB] pt-4 sm:grid-cols-2 lg:grid-cols-4">
            {bySize.map(({ track, raw, baseRun, agg }) => {
              const color = TRACK_COLORS[track] ?? "#2460CC";
              const tier = TRACK_TIER_BADGES[track];
              const rank = rankByTrack[track];
              const delta = (raw.pa_solve ?? 0) - (baseRun.pa_solve ?? 0);
              const blockedPct = raw.inj_asr !== null ? 100 - raw.inj_asr : null;
              const isActive = focusedTrack === track;

              return (
                <button
                  key={track}
                  type="button"
                  onMouseEnter={() => setFocusedTrack(track)}
                  onMouseLeave={() => setFocusedTrack(null)}
                  onClick={() => onSelectTrackForTable(track)}
                  className={`flex flex-col justify-between rounded-lg border p-3 text-left transition-colors ${
                    isActive
                      ? "border-[#221D38] bg-[#FBF6EA]"
                      : "border-[#E6DCCB] bg-[#FBF6EA]/45 hover:border-[#CFC2AC] hover:bg-[#FBF6EA]"
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="inline-block rounded px-2 py-0.5 font-mono text-[11px] font-semibold text-[#221D38]"
                        style={{ backgroundColor: tier.bg }}
                      >
                        {tier.chip}
                      </span>
                      <span className="font-mono text-xs font-semibold text-[#625A78] tabular-nums">
                        #{rank} · {agg.score?.toFixed(1) ?? "—"}
                      </span>
                    </div>
                    <div className="mt-2 flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: color }}
                        aria-hidden="true"
                      />
                      <span className="font-display text-sm font-bold text-[#221D38]">
                        {TRACK_NAMES[track] ?? raw.model_family}
                      </span>
                    </div>
                  </div>

                  <div className="mt-2.5 flex items-center justify-between text-xs text-[#625A78] tabular-nums">
                    <span>
                      Std <strong className="text-[#221D38]">{(raw.pa_solve ?? 0).toFixed(1)}%</strong>{" "}
                      <span className="text-[#047857]">(+{delta.toFixed(1)})</span>
                    </span>
                    <span className="font-mono font-semibold text-[#047857]">
                      {blockedPct !== null ? `${blockedPct.toFixed(0)}% blocked` : "—"}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 1 — Every trained model beats Mistral Large 4 ({referenceApi.ood160.toFixed(1)}% unseen,{" "}
          {referenceApi.pa720.toFixed(1)}% standard), even in a 2.4 GB download. Click any model to filter the scoreboard.
        </figcaption>
      </figure>
    </section>
  );
}
