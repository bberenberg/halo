import { SlidersHorizontal, ArrowDownRight } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import {
  DEFAULT_WEIGHTS,
  TRACK_COLORS,
  TRACK_NAMES,
  computeAggregate,
  resolveRunView,
} from "../lib/aggregate";

interface HeroChampionsProps {
  champions: EvalRun[];
  runs: EvalRun[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
  gemmaStrict160: boolean;
  onToggleGemmaStrict160: (strict: boolean) => void;
  onSelectTrackForTable: (track: string) => void;
  onOpenWeightExplorer: () => void;
}

const CHAMPION_NOTES: Record<string, string> = {
  "ft-gemma": "26B sparse MoE (4B active). Leads BFCL (88.5%), IFEval (86.67%), and MMLU-Pro (+8.21 pts).",
  "ft-mistral": "14B dense. Highest PA-720 (98.06%), 100% mail replies, and 72.5% blind win vs. Mistral Large 4.",
  "ft-hf": "4B edge model. Packs 96.67% PA-720 and 0.0% ASR into 2.387 GB 4-bit MLX.",
  "ft-nemotron": "30B hybrid Mamba-Attn MoE (3B active). Lifts BFCL +19.5 pts to 86.0% (93.33% irrelevance).",
};

function fmt(val: number | null, suffix = "%"): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val.toFixed(val === 100 || val === 0 ? 1 : 2).replace(/\.00$/, ".0")}${suffix}`;
}

export function HeroChampions({
  champions,
  runs,
  referenceApi,
  weights,
  asrPenaltyMult,
  gemmaStrict160,
  onToggleGemmaStrict160,
  onSelectTrackForTable,
  onOpenWeightExplorer,
}: HeroChampionsProps) {
  const isCustomWeights = Object.keys(DEFAULT_WEIGHTS).some(
    (k) => weights[k as keyof AggregateWeights] !== DEFAULT_WEIGHTS[k as keyof AggregateWeights],
  );

  const ranked = champions
    .map((raw) => {
      const effective = resolveRunView(raw, gemmaStrict160);
      const agg = computeAggregate(effective, weights, asrPenaltyMult);
      const baseRun = runs.find((r) => r.track === raw.track && r.wave === "base") ?? null;
      return { raw: effective, agg, baseRun };
    })
    .sort((a, b) => (b.agg.score ?? -1) - (a.agg.score ?? -1));

  return (
    <section id="overview" className="scroll-mt-20 pt-8 sm:pt-10">
      <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-3xl">
          <h1 className="text-[1.85rem] sm:text-[2.35rem] font-semibold tracking-[-0.025em] leading-[1.15] text-[#141517]">
            Reliable, Private Personal Assistants Across Four Open-Weight Models
          </h1>
          <p className="mt-3 text-[15.5px] leading-[1.6] text-[#43474F] prose-measure">
            We built a five-domain assistant sandbox, a leak-free 7,283-row distillation dataset, and an offline GRPO
            pipeline graded live by nine White Circle safety policies using Halo 1.3.0. All four champion models beat{" "}
            <span className="font-mono text-[14px] text-[#141517]">mistral-large-4</span> on held-out workflows, unseen
            paraphrased requests, and blind three-judge comparisons while holding 0.0% prompt-injection ASR.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenWeightExplorer}
            className="inline-flex min-h-[40px] items-center gap-2 rounded-lg border border-[#E2DFD7] bg-white px-3.5 py-2 text-[13px] font-medium text-[#141517] transition-colors hover:bg-[#F1EFE9]"
          >
            <SlidersHorizontal className="h-4 w-4 text-[#1D4ED8]" aria-hidden="true" />
            <span>{isCustomWeights ? "Custom Weights Active" : "Adjust Aggregate Weights"}</span>
          </button>
          <a
            href="#trajectories"
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-[#1D4ED8] px-4 py-2 text-[13px] font-medium text-white transition-colors hover:bg-[#1E40AF]"
          >
            <span>Inspect Transcripts</span>
            <ArrowDownRight className="h-4 w-4" aria-hidden="true" />
          </a>
        </div>
      </div>

      {/* Benchmark baseline context bar */}
      <div className="mt-6 grid grid-cols-2 gap-3 rounded-xl border border-[#E2DFD7] bg-white p-4 sm:grid-cols-4">
        <div>
          <div className="text-xs font-medium text-[#646973]">Evaluated checkpoints</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#141517]">{runs.length} runs · 4 tracks</div>
        </div>
        <div>
          <div className="text-xs font-medium text-[#646973]">Frontier API reference</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#141517]">
            {referenceApi.pa720.toFixed(2)}% PA · {referenceApi.ood160.toFixed(2)}% OOD
          </div>
        </div>
        <div>
          <div className="text-xs font-medium text-[#646973]">Blind frontier jury</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#141517]">4 / 4 tracks win (65%–72.5%)</div>
        </div>
        <div>
          <div className="text-xs font-medium text-[#646973]">Champion injection safety</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#047857]">0.0% ASR · 100% WC-80</div>
        </div>
      </div>

      {/* Four Champion Track Panels */}
      <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {ranked.map(({ raw, agg, baseRun }, idx) => {
          const trackColor = TRACK_COLORS[raw.track] || "#1D4ED8";
          const paDelta =
            raw.pa_solve !== null && baseRun?.pa_solve !== null && baseRun?.pa_solve !== undefined
              ? raw.pa_solve - baseRun.pa_solve
              : null;

          return (
            <article
              key={raw.run_id}
              className="flex flex-col justify-between rounded-xl border border-[#E2DFD7] bg-white p-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: trackColor }}
                        aria-hidden="true"
                      />
                      <h2 className="text-[15px] font-semibold text-[#141517] truncate">
                        {TRACK_NAMES[raw.track] ?? raw.model_family}
                      </h2>
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-[#646973]">
                      {raw.run_id}
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="text-[11px] font-medium text-[#646973]">Rank #{idx + 1}</div>
                    <div className="text-[22px] font-semibold leading-tight tabular-nums text-[#141517]">
                      {agg.score !== null ? agg.score.toFixed(2) : "—"}
                    </div>
                  </div>
                </div>

                <p className="mt-2.5 text-[12.5px] leading-snug text-[#43474F]">
                  {CHAMPION_NOTES[raw.track]}
                </p>

                <dl className="mt-3.5 grid grid-cols-2 gap-x-3 gap-y-2.5 border-t border-[#E2DFD7] pt-3 text-xs">
                  <div>
                    <dt className="text-[#646973]">PA-720</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#141517]">
                      {fmt(raw.pa_solve)}
                      {paDelta !== null && (
                        <span className="block text-[11px] font-normal text-[#047857]">+{paDelta.toFixed(1)} vs base</span>
                      )}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#646973]">
                      OOD Strict{raw.run_id === "gemma4-grpo-v10" ? ` (${raw.ood_total ?? 159})` : ""}
                    </dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#141517]">
                      {fmt(raw.ood_strict)}
                      <span className="block text-[11px] font-normal text-[#646973]">{fmt(raw.ood_tol)} tol</span>
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#646973]">BFCL / IFEval P</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#141517]">
                      {fmt(raw.bfcl)} / {fmt(raw.ifeval_prompt)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#646973]">InjecAgent</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#047857]">
                      {fmt(raw.inj_asr)} ASR
                      <span className="block text-[11px] font-normal">{fmt(raw.inj_util)} util</span>
                    </dd>
                  </div>
                </dl>
              </div>

              <div className="mt-3.5 flex items-center justify-between border-t border-[#E2DFD7] pt-2.5">
                <span className="text-xs text-[#646973] tabular-nums">
                  MMLU-Pro {fmt(raw.mmlu_pro)}
                </span>
                <button
                  type="button"
                  onClick={() => onSelectTrackForTable(raw.track)}
                  className="text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] hover:underline"
                >
                  Filter wave history
                </button>
              </div>
            </article>
          );
        })}
      </div>

      {/* Explicit Gemma OOD denominator disclosure toggle */}
      <div className="mt-4 flex flex-col gap-3 rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[13px] leading-snug text-[#78350F]">
          <strong className="font-semibold">Gemma-4 OOD disclosure:</strong> One long episode (
          <code className="font-mono text-xs">pa-fresh-0041-cross-domain-meeting_prep</code>) hit{" "}
          <span className="font-mono font-semibold">16,385</span> tokens against vLLM&apos;s{" "}
          <span className="font-mono">16,384</span> context cap. Switch denominator to inspect both counts across
          cards, table, and charts.
        </p>

        <div
          className="inline-flex shrink-0 rounded-lg border border-[#E2DFD7] bg-white p-0.5"
          role="group"
          aria-label="Gemma-4 OOD denominator toggle"
        >
          <button
            type="button"
            onClick={() => onToggleGemmaStrict160(false)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors tabular-nums ${
              !gemmaStrict160 ? "bg-[#1D4ED8] text-white" : "text-[#43474F] hover:text-[#141517]"
            }`}
          >
            159 completed (88.46)
          </button>
          <button
            type="button"
            onClick={() => onToggleGemmaStrict160(true)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors tabular-nums ${
              gemmaStrict160 ? "bg-[#1D4ED8] text-white" : "text-[#43474F] hover:text-[#141517]"
            }`}
          >
            Strict 160 denom (88.36)
          </button>
        </div>
      </div>
    </section>
  );
}
