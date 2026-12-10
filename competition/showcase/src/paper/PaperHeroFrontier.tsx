import { useState } from "react";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import { TRACK_COLORS, TRACK_NAMES, computeAggregate } from "../lib/aggregate";
import { MODEL_FOOTPRINTS, formatCountAndCI, wilsonInterval } from "../lib/stats";

interface PaperHeroFrontierProps {
  champions: EvalRun[];
  runs: EvalRun[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
}

type FrontierMetric = "ood_strict" | "pa_solve" | "agg_score";
type ScaleMode = "log" | "linear";

const TRACK_ORDER = ["ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron"] as const;
type TrackOrderKey = (typeof TRACK_ORDER)[number];

const SHORT_PLOT_NAMES: Record<TrackOrderKey, string> = {
  "ft-hf": "Qwen 4B",
  "ft-mistral": "Ministral 14B",
  "ft-gemma": "Gemma 26B",
  "ft-nemotron": "Nemotron 30B",
};

const LABEL_POS: Record<TrackOrderKey, { dx: number; dy: number; anchor: "start" | "middle" | "end" }> = {
  "ft-hf": { dx: -6, dy: -16, anchor: "start" },
  "ft-mistral": { dx: 10, dy: -16, anchor: "start" },
  "ft-gemma": { dx: -10, dy: 18, anchor: "end" },
  "ft-nemotron": { dx: 12, dy: 4, anchor: "start" },
};

export function PaperHeroFrontier({
  champions,
  runs,
  referenceApi,
  weights,
  asrPenaltyMult,
}: PaperHeroFrontierProps) {
  const [metric, setMetric] = useState<FrontierMetric>("ood_strict");
  const [scale, setScale] = useState<ScaleMode>("log");
  const [hovered, setHovered] = useState<TrackOrderKey | null>(null);

  const points = TRACK_ORDER.map((track) => {
    const champ = champions.find((c) => c.track === track);
    const base = runs.find((r) => r.track === track && r.wave === "base");
    if (!champ || !base) return null;
    const fp = MODEL_FOOTPRINTS[track];

    let yBase = 0;
    let yFinal = 0;
    let unit = "%";
    let baseKn: { k: number; n: number } | null = null;
    let finalKn: { k: number; n: number } | null = null;

    if (metric === "ood_strict") {
      yBase = base.ood_strict ?? 0;
      yFinal = champ.ood_strict ?? 0;
      if (base.ood_passed !== null && base.ood_total !== null) {
        baseKn = { k: base.ood_passed, n: base.ood_total };
      }
      if (champ.ood_passed !== null && champ.ood_total !== null) {
        finalKn = { k: champ.ood_passed, n: champ.ood_total };
      }
    } else if (metric === "pa_solve") {
      yBase = base.pa_solve ?? 0;
      yFinal = champ.pa_solve ?? 0;
      if (base.pa_passed !== null && base.pa_total !== null) {
        baseKn = { k: base.pa_passed, n: base.pa_total };
      }
      if (champ.pa_passed !== null && champ.pa_total !== null) {
        finalKn = { k: champ.pa_passed, n: champ.pa_total };
      }
    } else {
      yBase = computeAggregate(base, weights, asrPenaltyMult).score ?? 0;
      yFinal = computeAggregate(champ, weights, asrPenaltyMult).score ?? 0;
      unit = "";
    }

    const ci = finalKn ? wilsonInterval(finalKn.k, finalKn.n) : null;
    return {
      track,
      name: TRACK_NAMES[track],
      color: TRACK_COLORS[track],
      fp,
      yBase,
      yFinal,
      unit,
      baseKn,
      finalKn,
      ci,
    };
  }).filter((p): p is NonNullable<typeof p> => p !== null);

  const svgW = 860;
  const svgH = 356;
  const padL = 56;
  const padR = 166;
  const padT = 26;
  const padB = 50;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const ramMin = scale === "log" ? 2.8 : 2.0;
  const ramMax = scale === "log" ? 24.0 : 21.0;
  const ramTicks = scale === "log" ? [3, 4, 6, 8, 12, 16, 20] : [4, 8, 12, 16, 20];

  const xPos = (gb: number) => {
    const frac =
      scale === "log"
        ? (Math.log(gb) - Math.log(ramMin)) / (Math.log(ramMax) - Math.log(ramMin))
        : (gb - ramMin) / (ramMax - ramMin);
    return padL + frac * plotW;
  };

  const yMin = metric === "agg_score" ? 50 : 25;
  const yMax = metric === "agg_score" ? 96 : 104;
  const yTicks = metric === "agg_score" ? [55, 65, 75, 85, 95] : [40, 60, 80, 100];
  const yPos = (val: number) => padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;

  // Compute nondominated step envelope from left (lowest RAM) to right
  const yFloor = padT + plotH;
  let runningBest = yMin;
  const frontierPolyline: Array<{ x: number; y: number }> = [];
  for (const pt of points) {
    const px = xPos(pt.fp.residentRamGb);
    if (pt.yFinal > runningBest) {
      if (frontierPolyline.length > 0) {
        frontierPolyline.push({ x: px, y: yPos(runningBest) });
      }
      runningBest = pt.yFinal;
      frontierPolyline.push({ x: px, y: yPos(runningBest) });
    }
  }
  const dominatedPath =
    frontierPolyline.length > 0
      ? [
          `M ${frontierPolyline[0].x.toFixed(1)} ${yFloor.toFixed(1)}`,
          ...frontierPolyline.map((p) => `L ${p.x.toFixed(1)} ${p.y.toFixed(1)}`),
          `L ${(padL + plotW).toFixed(1)} ${frontierPolyline[frontierPolyline.length - 1].y.toFixed(1)}`,
          `L ${(padL + plotW).toFixed(1)} ${yFloor.toFixed(1)}`,
          "Z",
        ].join(" ")
      : "";

  const frontierLinePoints =
    frontierPolyline.length > 0
      ? [
          ...frontierPolyline.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`),
          `${(padL + plotW).toFixed(1)},${frontierPolyline[frontierPolyline.length - 1].y.toFixed(1)}`,
        ].join(" ")
      : "";

  const refVal =
    metric === "ood_strict"
      ? referenceApi.ood160
      : metric === "pa_solve"
        ? referenceApi.pa720
        : null;

  const focused = hovered ? points.find((p) => p.track === hovered) ?? null : null;

  return (
    <figure id="fig-1" className="paper-wide my-8">
      <div className="border border-[#d1d5db] bg-white px-4 py-4 sm:px-6 sm:py-5">
        {/* Top bar: legend + metric buttons */}
        <div className="flex flex-col gap-3 border-b border-[#e5e7eb] pb-3.5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-sans text-xs text-[#525866]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full border-2 border-[#6b7280] bg-white" />
              Base weights
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#141418]" />
              Trained model (with 95% Wilson CI)
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3 font-sans" role="group" aria-label="Paper figure 1 metric">
            {(
              [
                { id: "ood_strict", label: "Unseen OOD-160" },
                { id: "pa_solve", label: "Held-out PA-720" },
                { id: "agg_score", label: "Aggregate (0-100)" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setMetric(opt.id)}
                className={`border-b-2 pb-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  metric === opt.id
                    ? "border-[#141418] text-[#141418]"
                    : "border-transparent text-[#525866] hover:text-[#141418]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* SVG Frontier Plot */}
        <div className="mt-3 overflow-x-auto">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="h-auto min-w-[640px] w-full select-none"
            role="img"
            aria-label="Pareto frontier of accuracy against 4-bit Mac resident memory"
          >
            {/* Dominated region */}
            {dominatedPath && <path d={dominatedPath} fill="#f3f4f6" opacity="0.8" />}
            {dominatedPath && (
              <text
                x={padL + plotW - 10}
                y={yFloor - 12}
                textAnchor="end"
                fill="#6b7280"
                fontSize="11"
                fontFamily="-apple-system, BlinkMacSystemFont, sans-serif"
              >
                Dominated by trained local frontier (point estimates)
              </text>
            )}

            {/* Gridlines */}
            {yTicks.map((tick) => {
              const y = yPos(tick);
              return (
                <g key={tick}>
                  <line x1={padL} x2={padL + plotW} y1={y} y2={y} stroke="#eceef2" />
                  <text
                    x={padL - 8}
                    y={y + 4}
                    textAnchor="end"
                    fill="#525866"
                    fontSize="11"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {metric === "agg_score" ? tick : `${tick}%`}
                  </text>
                </g>
              );
            })}

            {ramTicks.map((gb) => {
              const x = xPos(gb);
              return (
                <g key={gb}>
                  <line x1={x} x2={x} y1={padT} y2={yFloor} stroke="#eceef2" />
                  <text
                    x={x}
                    y={yFloor + 18}
                    textAnchor="middle"
                    fill="#525866"
                    fontSize="11"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {gb} GB
                  </text>
                </g>
              );
            })}

            {/* Mistral Large 4 reference baseline */}
            {refVal !== null && (
              <g>
                <line
                  x1={padL}
                  x2={padL + plotW}
                  y1={yPos(refVal)}
                  y2={yPos(refVal)}
                  stroke="#16653e"
                  strokeDasharray="5 4"
                  strokeWidth="1.5"
                />
                <text
                  x={padL + plotW - 6}
                  y={yPos(refVal) + 14}
                  textAnchor="end"
                  fill="#16653e"
                  fontSize="11"
                  fontWeight="600"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  Mistral Large 4 API ({refVal.toFixed(1)}%)
                </text>
              </g>
            )}

            {/* Frontier envelope line */}
            {frontierLinePoints && (
              <polyline
                fill="none"
                stroke="#141418"
                strokeWidth="1.4"
                strokeDasharray="3 3"
                opacity="0.45"
                points={frontierLinePoints}
              />
            )}

            {/* Axes */}
            <line x1={padL} x2={padL + plotW} y1={yFloor} y2={yFloor} stroke="#9ca3af" />
            <line x1={padL} x2={padL} y1={padT} y2={yFloor} stroke="#9ca3af" />

            <text
              x={padL + plotW / 2}
              y={svgH - 9}
              textAnchor="middle"
              fill="#525866"
              fontSize="11.5"
              fontFamily="-apple-system, BlinkMacSystemFont, sans-serif"
            >
              Estimated 4-bit resident Mac RAM, GB ({scale} scale)
            </text>

            {/* Points, vertical improvements, and CI bars */}
            {points.map((pt) => {
              const cx = xPos(pt.fp.residentRamGb);
              const yB = yPos(pt.yBase);
              const yF = yPos(pt.yFinal);
              const off = LABEL_POS[pt.track];
              const dimmed = hovered !== null && hovered !== pt.track;

              return (
                <g
                  key={pt.track}
                  style={{ opacity: dimmed ? 0.3 : 1, cursor: "pointer" }}
                  onMouseEnter={() => setHovered(pt.track)}
                  onMouseLeave={() => setHovered(null)}
                >
                  <line
                    x1={cx}
                    x2={cx}
                    y1={yB}
                    y2={yF}
                    stroke={pt.color}
                    strokeWidth="2"
                    opacity="0.55"
                  />

                  {pt.ci && (
                    <g stroke={pt.color} strokeWidth="1.6" opacity="0.88">
                      <line x1={cx} x2={cx} y1={yPos(pt.ci.upper)} y2={yPos(pt.ci.lower)} />
                      <line x1={cx - 4} x2={cx + 4} y1={yPos(pt.ci.upper)} y2={yPos(pt.ci.upper)} />
                      <line x1={cx - 4} x2={cx + 4} y1={yPos(pt.ci.lower)} y2={yPos(pt.ci.lower)} />
                    </g>
                  )}

                  <circle
                    cx={cx}
                    cy={yB}
                    r={4.25}
                    fill="#ffffff"
                    stroke="#6b7280"
                    strokeWidth="1.75"
                  />
                  <circle
                    cx={cx}
                    cy={yF}
                    r={5.75}
                    fill={pt.color}
                    stroke="#ffffff"
                    strokeWidth="1.75"
                  />

                  <text
                    x={cx + off.dx}
                    y={yF + off.dy}
                    textAnchor={off.anchor}
                    fill="#141418"
                    fontSize="11.5"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {SHORT_PLOT_NAMES[pt.track]} · {pt.yFinal.toFixed(1)}
                    {pt.unit}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Bottom bar: hover details + log|linear switch */}
        <div className="mt-2 flex flex-wrap items-center justify-between gap-3 border-t border-[#e5e7eb] pt-2.5 font-sans text-xs text-[#525866]">
          <div className="min-h-[1.25rem]">
            {focused ? (
              <span className="text-[#141418]">
                <strong className="font-semibold">{focused.name}</strong> ({focused.fp.macTier} ·{" "}
                {focused.fp.mlxNote}):{" "}
                <span className="font-mono tabular-nums">
                  {focused.baseKn
                    ? `${focused.baseKn.k}/${focused.baseKn.n} (${focused.yBase.toFixed(1)}%)`
                    : focused.yBase.toFixed(1)}
                  {" -> "}
                  <strong>
                    {focused.finalKn
                      ? formatCountAndCI(focused.finalKn.k, focused.finalKn.n)
                      : focused.yFinal.toFixed(2)}
                  </strong>
                </span>
              </span>
            ) : (
              <span>Hover any model point to inspect exact counts, 95% Wilson intervals, and MLX size.</span>
            )}
          </div>

          <div className="inline-flex items-center gap-1 font-mono text-xs" role="group" aria-label="X axis scale">
            <button
              type="button"
              onClick={() => setScale("log")}
              className={`px-1.5 py-0.5 ${
                scale === "log" ? "font-bold text-[#141418] underline underline-offset-4" : "text-[#6b7280]"
              }`}
            >
              log
            </button>
            <span className="text-[#9ca3af]">|</span>
            <button
              type="button"
              onClick={() => setScale("linear")}
              className={`px-1.5 py-0.5 ${
                scale === "linear"
                  ? "font-bold text-[#141418] underline underline-offset-4"
                  : "text-[#6b7280]"
              }`}
            >
              linear
            </button>
          </div>
        </div>
      </div>

      <figcaption className="mt-2.5 font-serif text-[13.5px] leading-relaxed text-[#374151]">
        <strong className="text-[#141418]">
          Figure 1: Post-trained local models dominate Mistral Large 4 across all four Apple
          Silicon memory tiers.
        </strong>{" "}
        Vertical segments plot accuracy gain from base weights (hollow) to final GRPO checkpoints
        (filled) on OOD-160 (n = 160; n = 159 completed for Gemma 4) and PA-720 (n = 720), with
        95% Wilson intervals and 4-bit resident Mac RAM plotted on log or linear scale.
      </figcaption>
    </figure>
  );
}
