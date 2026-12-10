import { useState } from "react";
import { ArrowDownRight } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import { TRACK_COLORS, TRACK_NAMES, computeAggregate } from "../lib/aggregate";

interface HeroChampionsProps {
  champions: EvalRun[];
  runs: EvalRun[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
  onSelectTrackForTable: (track: string) => void;
}

type LeapMetric = "ood_strict" | "pa_solve" | "agg_score";

const TRACK_SIZE_ORDER = ["ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron"] as const;

const MODEL_HARDWARE_NOTES: Record<string, string> = {
  "ft-hf": "2.4 GB MLX · 8-16 GB Mac",
  "ft-mistral": "7.6 GB MLX · 16-24 GB Mac",
  "ft-gemma": "4B active · 32 GB+ Mac",
  "ft-nemotron": "3B active · 32 GB+ Mac",
};

const AXIS_MIN = 20;
const AXIS_MAX = 106;
const AXIS_TICKS = [20, 40, 60, 80, 100];

const toTrackPct = (val: number) =>
  Math.max(0, Math.min(100, ((val - AXIS_MIN) / (AXIS_MAX - AXIS_MIN)) * 100));

export function HeroChampions({
  champions,
  runs,
  referenceApi,
  weights,
  asrPenaltyMult,
  onSelectTrackForTable,
}: HeroChampionsProps) {
  const [metric, setMetric] = useState<LeapMetric>("ood_strict");
  const [focusedTrack, setFocusedTrack] = useState<string | null>(null);

  const bySize = TRACK_SIZE_ORDER.map((track) => {
    const raw = champions.find((c) => c.track === track);
    const baseRun = runs.find((r) => r.track === track && r.wave === "base") ?? null;
    if (!raw || !baseRun) return null;
    const agg = computeAggregate(raw, weights, asrPenaltyMult);
    const baseAgg = computeAggregate(baseRun, weights, asrPenaltyMult);
    return { track, raw, baseRun, agg, baseAgg };
  }).filter((item): item is NonNullable<typeof item> => item !== null);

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

  const refPct = refVal !== null ? toTrackPct(refVal) : null;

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
            four beat Mistral Large 4 on 160 unseen tasks, win 65% to 73% of blind three-judge
            comparisons against it, and block 100% of our prompt-injection tests.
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

        <div className="mt-6">
          <a href="#trajectories" className="banana-btn px-4 py-2 text-[13px]">
            <span>Read the transcripts</span>
            <ArrowDownRight className="h-4 w-4" aria-hidden="true" />
          </a>
        </div>
      </div>

      {/* Figure 1: Horizontal Range Dot-Plot (Original vs. Trained) */}
      <figure className="figure-wide mt-10">
        <div className="border-y border-[#DED4C2] bg-white px-4 py-6 sm:px-6">
          <div className="flex flex-col gap-4 border-b border-[#EFE8DA] pb-4 lg:flex-row lg:items-end lg:justify-between">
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
                <span>Ordered by model size</span>
              </div>
            </div>

            <div className="flex flex-wrap gap-5" role="group" aria-label="Select dot plot benchmark">
              {(
                [
                  { id: "ood_strict", label: "Unseen tasks (160)" },
                  { id: "pa_solve", label: "Standard tasks (720)" },
                  { id: "agg_score", label: "Overall score (0-100)" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setMetric(opt.id)}
                  className={`border-b-2 pb-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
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

          {/* Desktop X-axis header */}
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
            <div className="w-[82px] shrink-0 text-right text-xs font-medium text-[#625A78]">
              Gain
            </div>
          </div>

          {/* Mobile compact reference note */}
          {refVal !== null && (
            <div className="mt-3 flex items-center justify-between text-xs text-[#625A78] sm:hidden">
              <span>Dashed line: Mistral Large 4</span>
              <span className="font-mono font-semibold text-[#16653E] tabular-nums">
                {refVal.toFixed(1)}%
              </span>
            </div>
          )}

          {/* Plot rows with background gridlines & beat-baseline tint */}
          <div className="relative mt-2 border-t border-[#EFE8DA]">
            {/* Vertical gridlines & beat-baseline shading aligned to track column */}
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
              <div className="w-[82px] shrink-0" />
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
                    {/* Model identity + mobile headline values */}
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

                    {/* Horizontal Range Track */}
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

                    {/* Desktop Gain Column */}
                    <div className="hidden sm:block w-[82px] shrink-0 text-right font-mono text-sm font-bold text-[#16653E] tabular-nums">
                      {delta >= 0 ? "+" : ""}
                      {delta.toFixed(1)}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <figcaption className="mt-2.5 text-xs text-[#625A78]">
          Figure 1. Unseen and standard task scores before and after training. Mistral Large 4
          scores {referenceApi.ood160.toFixed(1)}% unseen and {referenceApi.pa720.toFixed(1)}%
          standard. Click a model row to filter the scoreboard.
        </figcaption>
      </figure>
    </section>
  );
}
