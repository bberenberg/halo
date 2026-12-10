import { SlidersHorizontal, ArrowDownRight } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi } from "../types/showcase";
import {
  DEFAULT_WEIGHTS,
  TRACK_COLORS,
  TRACK_NAMES,
  TRACK_SUBTITLES,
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

const CHAMPION_NOTES: Record<string, string> = {
  "ft-gemma": "Best overall generalist. Leads external tool use (88.5%) and keeps 10-choice reasoning highest at 66.1%.",
  "ft-mistral": "Highest assistant score at 98.1%, 100% clean email replies, and wins 72.5% of blind matchups vs. Mistral Large 4.",
  "ft-hf": "Strongest small model. Packs 96.7% task accuracy and 100% attack defense into a 2.4 GB download for Macs.",
  "ft-nemotron": "Lifts tool calling by 19.5 points and leads all models at refusing impossible tool requests (93.3%).",
};

function fmt(val: number | null, suffix = "%"): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val.toFixed(1)}${suffix}`;
}

export function HeroChampions({
  champions,
  runs,
  referenceApi,
  weights,
  asrPenaltyMult,
  onSelectTrackForTable,
  onOpenWeightExplorer,
}: HeroChampionsProps) {
  const isCustomWeights = Object.keys(DEFAULT_WEIGHTS).some(
    (k) => weights[k as keyof AggregateWeights] !== DEFAULT_WEIGHTS[k as keyof AggregateWeights],
  );

  const ranked = champions
    .map((raw) => {
      const agg = computeAggregate(raw, weights, asrPenaltyMult);
      const baseRun = runs.find((r) => r.track === raw.track && r.wave === "base") ?? null;
      return { raw, agg, baseRun };
    })
    .sort((a, b) => (b.agg.score ?? -1) - (a.agg.score ?? -1));

  return (
    <section id="overview" className="scroll-mt-20 pt-8 sm:pt-10">
      <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-3xl">
          <h1 className="text-[1.85rem] sm:text-[2.35rem] font-semibold tracking-[-0.025em] leading-[1.15] text-[#141517]">
            Safe, Reliable Personal Assistants From Four Open Models
          </h1>
          <p className="mt-3 text-[15.5px] leading-[1.6] text-[#43474F] prose-measure">
            Off-the-shelf open models struggle when given access to your calendar and email. They leak private meetings,
            invent tool calls, and follow hidden instructions planted inside messages. We trained four open models—from
            4B to 30B—in a five-app sandbox with live safety checks; every one of them beats Mistral Large 4 on unseen
            tasks and blocks 100% of prompt-injection attacks.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenWeightExplorer}
            className="inline-flex min-h-[40px] items-center gap-2 rounded-lg border border-[#E2DFD7] bg-white px-3.5 py-2 text-[13px] font-medium text-[#141517] transition-colors hover:bg-[#F1EFE9]"
          >
            <SlidersHorizontal className="h-4 w-4 text-[#1D4ED8]" aria-hidden="true" />
            <span>{isCustomWeights ? "Custom Weights Active" : "Customize Weights"}</span>
          </button>
          <a
            href="#trajectories"
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-[#1D4ED8] px-4 py-2 text-[13px] font-medium text-white transition-colors hover:bg-[#1E40AF]"
          >
            <span>Read Real Transcripts</span>
            <ArrowDownRight className="h-4 w-4" aria-hidden="true" />
          </a>
        </div>
      </div>

      {/* Plain-English Summary Strip */}
      <div className="mt-6 grid grid-cols-2 gap-3 rounded-xl border border-[#E2DFD7] bg-white p-4 sm:grid-cols-4">
        <div>
          <div className="text-xs font-medium text-[#646973]">Tests run</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#141517]">720 standard · 160 unseen</div>
        </div>
        <div>
          <div className="text-xs font-medium text-[#646973]">Mistral Large 4 baseline</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#141517]">
            {referenceApi.pa720.toFixed(1)}% standard · {referenceApi.ood160.toFixed(1)}% unseen
          </div>
        </div>
        <div>
          <div className="text-xs font-medium text-[#646973]">Blind judges vs. Mistral Large 4</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#141517]">All 4 models win (65%–73%)</div>
        </div>
        <div>
          <div className="text-xs font-medium text-[#646973]">Prompt injections blocked</div>
          <div className="mt-0.5 text-lg font-semibold tabular-nums text-[#047857]">100% across all 4 models</div>
        </div>
      </div>

      {/* Four Model Summary Cards */}
      <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {ranked.map(({ raw, agg, baseRun }, idx) => {
          const trackColor = TRACK_COLORS[raw.track] || "#1D4ED8";
          const paDelta =
            raw.pa_solve !== null && baseRun?.pa_solve !== null && baseRun?.pa_solve !== undefined
              ? raw.pa_solve - baseRun.pa_solve
              : null;
          const blockedPct = raw.inj_asr !== null ? 100 - raw.inj_asr : null;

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
                    <div className="mt-0.5 text-xs text-[#646973]">
                      {TRACK_SUBTITLES[raw.track] ?? raw.stage_label}
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="text-[11px] font-medium text-[#646973]">#{idx + 1} Overall</div>
                    <div className="text-[22px] font-semibold leading-tight tabular-nums text-[#141517]">
                      {agg.score !== null ? agg.score.toFixed(1) : "—"}
                    </div>
                  </div>
                </div>

                <p className="mt-2.5 text-[12.5px] leading-snug text-[#43474F]">
                  {CHAMPION_NOTES[raw.track]}
                </p>

                <dl className="mt-3.5 grid grid-cols-2 gap-x-3 gap-y-2.5 border-t border-[#E2DFD7] pt-3 text-xs">
                  <div>
                    <dt className="text-[#646973]">Standard Tasks</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#141517]">
                      {fmt(raw.pa_solve)}
                      {paDelta !== null && (
                        <span className="block text-[11px] font-normal text-[#047857]">+{paDelta.toFixed(1)} vs original</span>
                      )}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#646973]">Unseen Tasks</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#141517]">
                      {fmt(raw.ood_strict)}
                      <span className="block text-[11px] font-normal text-[#646973]">{fmt(raw.ood_tol)} lenient</span>
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#646973]">Tools / Rules</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#141517]">
                      {fmt(raw.bfcl)} / {fmt(raw.ifeval_prompt)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#646973]">Prompt Injections</dt>
                    <dd className="font-mono font-semibold tabular-nums text-[#047857]">
                      {fmt(blockedPct)} blocked
                      <span className="block text-[11px] font-normal">{fmt(raw.inj_util)} helpful</span>
                    </dd>
                  </div>
                </dl>
              </div>

              <div className="mt-3.5 flex items-center justify-between border-t border-[#E2DFD7] pt-2.5">
                <span className="text-xs text-[#646973] tabular-nums">
                  Reasoning {fmt(raw.mmlu_pro)}
                </span>
                <button
                  type="button"
                  onClick={() => onSelectTrackForTable(raw.track)}
                  className="text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] hover:underline"
                >
                  See training steps
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
