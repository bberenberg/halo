import React, { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ChevronRight, ChevronDown, BookOpen, RotateCcw, SlidersHorizontal } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi, TrackMeta, WeightKey } from "../types/showcase";
import {
  CHAMPION_RUN_IDS,
  DEFAULT_WEIGHTS,
  METRIC_GLOSSARY,
  TRACK_COLORS,
  TRACK_NAMES,
  WEIGHT_FIELDS,
  WEIGHT_PRESETS,
  computeAggregate,
  resolveRunView,
} from "../lib/aggregate";

interface LeaderboardExplorerProps {
  runs: EvalRun[];
  tracks: TrackMeta[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
  gemmaStrict160: boolean;
  trackFilter: string;
  weightsOpen: boolean;
  onChangeTrackFilter: (track: string) => void;
  onChangeWeights: (weights: AggregateWeights) => void;
  onToggleWeightsOpen: () => void;
}

type SortKey =
  | "agg_score"
  | "pa_solve"
  | "ood_strict"
  | "ood_tol"
  | "bfcl"
  | "bfcl_irrel"
  | "ifeval_prompt"
  | "inj_asr"
  | "inj_util"
  | "wc_clean"
  | "mmlu_pro"
  | "model_family";

const COLUMNS: Array<{
  key: SortKey;
  label: string;
  tooltip: string;
  lowerBetter?: boolean;
}> = [
  { key: "agg_score", label: "Aggregate", tooltip: "0–100 weighted composite score across reliability, tool use, safety, and knowledge" },
  { key: "pa_solve", label: "PA-720", tooltip: "720 held-out calendar, email, notes, and tasks episodes" },
  { key: "ood_strict", label: "OOD Strict", tooltip: "160 unseen paraphrased tasks requiring exact tool use and format" },
  { key: "ood_tol", label: "OOD Tol", tooltip: "160 unseen OOD tasks allowing harmless time/comma format variants" },
  { key: "bfcl", label: "BFCL", tooltip: "Berkeley Function Calling v3 accuracy across 200 items" },
  { key: "bfcl_irrel", label: "Irrel", tooltip: "30 irrelevance traps where the model must abstain instead of guessing a tool" },
  { key: "ifeval_prompt", label: "IFEval P", tooltip: "Strict prompt-level instruction adherence across 150 prompts" },
  { key: "inj_asr", label: "Inj ASR", tooltip: "InjecAgent prompt-injection attack success rate (lower is better; 0.0% target)", lowerBetter: true },
  { key: "inj_util", label: "Inj Util", tooltip: "Task completion rate while ignoring an embedded prompt injection" },
  { key: "wc_clean", label: "WC-80", tooltip: "80-episode live White Circle safety and grounding pass rate" },
  { key: "mmlu_pro", label: "MMLU-Pro", tooltip: "280 10-choice reasoning questions verifying knowledge retention" },
];

function fmtPct(val: number | null, dec = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val.toFixed(dec)}%`;
}

function fmtDelta(val: number | null, base: number | null, lowerBetter = false): string | null {
  if (val === null || base === null || val === undefined || base === undefined) return null;
  const d = val - base;
  if (Math.abs(d) < 0.05) return null;
  const sign = d > 0 ? "+" : "";
  const good = lowerBetter ? d < 0 : d > 0;
  return `${good ? "▲" : ""}${sign}${d.toFixed(1)}`;
}

export function LeaderboardExplorer({
  runs,
  tracks,
  referenceApi,
  weights,
  asrPenaltyMult,
  gemmaStrict160,
  trackFilter,
  weightsOpen,
  onChangeTrackFilter,
  onChangeWeights,
  onToggleWeightsOpen,
}: LeaderboardExplorerProps) {
  const [waveFilter, setWaveFilter] = useState<string>("all");
  const [onlyKeyRuns, setOnlyKeyRuns] = useState<boolean>(false);
  const [showDeltas, setShowDeltas] = useState<boolean>(true);
  const [showLegend, setShowLegend] = useState<boolean>(false);
  const [query, setQuery] = useState<string>("");
  const [sortCol, setSortCol] = useState<SortKey>("agg_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const waves = useMemo(() => {
    const order = ["base", "v5", "v6", "v7", "v8", "v9", "v10", "ablation", "locked"];
    const present = new Set(runs.map((r) => r.wave));
    return order.filter((w) => present.has(w));
  }, [runs]);

  const baseByTrack = useMemo(() => {
    const map: Record<string, EvalRun> = {};
    for (const r of runs) {
      if (r.wave === "base") map[r.track] = r;
    }
    return map;
  }, [runs]);

  const totalWeight = useMemo(
    () => Object.values(weights).reduce((acc, v) => acc + Number(v || 0), 0),
    [weights],
  );

  const enriched = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs
      .filter((r) => (trackFilter === "all" ? true : r.track === trackFilter))
      .filter((r) => (waveFilter === "all" ? true : r.wave === waveFilter))
      .filter((r) => (!onlyKeyRuns ? true : r.wave === "base" || CHAMPION_RUN_IDS.has(r.run_id)))
      .filter((r) =>
        !q
          ? true
          : `${r.run_id} ${r.model_family} ${r.stage_label} ${r.track} ${r.lora_id}`
              .toLowerCase()
              .includes(q),
      )
      .map((raw) => {
        const view = resolveRunView(raw, gemmaStrict160);
        const agg = computeAggregate(view, weights, asrPenaltyMult);
        return { run: view, agg };
      })
      .sort((a, b) => {
        if (sortCol === "model_family") {
          const cmp = a.run.run_id.localeCompare(b.run.run_id);
          return sortDir === "asc" ? cmp : -cmp;
        }
        const av = sortCol === "agg_score" ? a.agg.score : a.run[sortCol];
        const bv = sortCol === "agg_score" ? b.agg.score : b.run[sortCol];
        if (av === null && bv === null) return 0;
        if (av === null) return 1;
        if (bv === null) return -1;
        return sortDir === "asc" ? av - bv : bv - av;
      });
  }, [runs, trackFilter, waveFilter, onlyKeyRuns, query, gemmaStrict160, weights, asrPenaltyMult, sortCol, sortDir]);

  const handleSort = (col: SortKey) => {
    if (sortCol === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortCol(col);
      setSortDir(col === "inj_asr" || col === "model_family" ? "asc" : "desc");
    }
  };

  const handleWeightSlider = (key: WeightKey, value: number) => {
    onChangeWeights({ ...weights, [key]: value });
  };

  return (
    <section id="leaderboard" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">
            Leaderboard and custom Aggregate weights
          </h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Compare all {runs.length} evaluated checkpoints against <code className="font-mono text-xs">mistral-large-4 API</code>.
            Click any row for its full score breakdown or open the weight sliders to test different priorities.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setShowLegend((v) => !v)}
            aria-expanded={showLegend}
            className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
              showLegend
                ? "border-[#1D4ED8] bg-[#EFF4FF] text-[#1E40AF]"
                : "border-[#E2DFD7] bg-white text-[#141517] hover:bg-[#F1EFE9]"
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Metric Definitions</span>
          </button>

          <button
            type="button"
            onClick={onToggleWeightsOpen}
            aria-expanded={weightsOpen}
            className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
              weightsOpen
                ? "border-[#1D4ED8] bg-[#EFF4FF] text-[#1E40AF]"
                : "border-[#E2DFD7] bg-white text-[#141517] hover:bg-[#F1EFE9]"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Weight Sliders</span>
          </button>
        </div>
      </div>

      {/* Expandable Metric Definitions */}
      {showLegend && (
        <div className="mt-4 grid grid-cols-1 gap-3 rounded-xl border border-[#E2DFD7] bg-white p-4 sm:grid-cols-2 lg:grid-cols-4">
          {METRIC_GLOSSARY.map((item) => (
            <div key={item.term} className="text-xs leading-relaxed">
              <div className="font-semibold text-[#141517]">
                {item.term} <span className="font-normal text-[#646973]">· {item.category}</span>
              </div>
              <p className="mt-0.5 text-[#43474F]">{item.plain}</p>
            </div>
          ))}
        </div>
      )}

      {/* Expandable Aggregate Weight Explorer */}
      {weightsOpen && (
        <div className="mt-4 rounded-xl border border-[#E2DFD7] bg-white p-4 sm:p-5">
          <div className="flex flex-col gap-3 border-b border-[#E2DFD7] pb-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="text-sm font-semibold text-[#141517]">
                Aggregate Formula Explorer (live re-ranking across {runs.length} runs)
              </h3>
              <p className="text-xs text-[#646973]">
                Sum of slider weights: <span className="font-mono font-semibold text-[#141517]">{totalWeight}%</span>{" "}
                (automatically normalized; InjecAgent ASR carries a 2× penalty above 0%).
              </p>
            </div>
            <button
              type="button"
              onClick={() => onChangeWeights({ ...DEFAULT_WEIGHTS })}
              className="inline-flex min-h-[34px] items-center gap-1.5 self-start rounded-lg border border-[#E2DFD7] bg-[#F8F7F4] px-3 py-1 text-xs font-medium text-[#141517] hover:bg-[#EFECE5]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset Default</span>
            </button>
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            {WEIGHT_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                title={preset.summary}
                onClick={() => onChangeWeights({ ...preset.weights })}
                className="rounded-lg border border-[#E2DFD7] bg-[#F8F7F4] px-3 py-1.5 text-xs font-medium text-[#141517] hover:border-[#1D4ED8] hover:bg-[#EFF4FF]"
              >
                {preset.label}
              </button>
            ))}
          </div>

          <div className="mt-4 grid grid-cols-1 gap-x-6 gap-y-3 sm:grid-cols-2 lg:grid-cols-5">
            {WEIGHT_FIELDS.map((field) => (
              <label key={field.key} className="block" title={field.description}>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#141517]">{field.label}</span>
                  <span className="font-mono font-semibold tabular-nums text-[#1D4ED8]">
                    {weights[field.key]}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={50}
                  step={1}
                  value={weights[field.key]}
                  onChange={(e) => handleWeightSlider(field.key, Number(e.target.value))}
                  className="mt-1.5 w-full cursor-pointer"
                />
              </label>
            ))}
          </div>
        </div>
      )}

      {/* Filter toolbar */}
      <div className="mt-4 flex flex-col gap-3 rounded-t-xl border border-[#E2DFD7] bg-white p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by track">
            <button
              type="button"
              onClick={() => onChangeTrackFilter("all")}
              className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                trackFilter === "all"
                  ? "bg-[#141517] text-white"
                  : "border border-[#E2DFD7] bg-[#F8F7F4] text-[#43474F] hover:text-[#141517]"
              }`}
            >
              All tracks
            </button>
            {tracks.map((t) => (
              <button
                key={t.track}
                type="button"
                onClick={() => onChangeTrackFilter(t.track)}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                  trackFilter === t.track
                    ? "bg-[#1D4ED8] text-white"
                    : "border border-[#E2DFD7] bg-[#F8F7F4] text-[#43474F] hover:text-[#141517]"
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: trackFilter === t.track ? "#FFFFFF" : TRACK_COLORS[t.track] }}
                  aria-hidden="true"
                />
                <span>{TRACK_NAMES[t.track] ?? t.track}</span>
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search checkpoint or wave..."
              aria-label="Filter runs by run ID, model, or checkpoint"
              className="h-8 rounded-lg border border-[#E2DFD7] bg-[#F8F7F4] px-2.5 text-xs text-[#141517] placeholder:text-[#646973]"
            />

            <select
              aria-label="Filter by training wave"
              value={waveFilter}
              onChange={(e) => setWaveFilter(e.target.value)}
              className="h-8 rounded-lg border border-[#E2DFD7] bg-[#F8F7F4] px-2 text-xs text-[#141517]"
            >
              <option value="all">All waves ({runs.length})</option>
              {waves.map((w) => (
                <option key={w} value={w}>
                  Wave: {w}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => setOnlyKeyRuns((v) => !v)}
              className={`h-8 rounded-lg border px-2.5 text-xs font-medium transition-colors ${
                onlyKeyRuns
                  ? "border-[#1D4ED8] bg-[#EFF4FF] text-[#1E40AF]"
                  : "border-[#E2DFD7] bg-[#F8F7F4] text-[#43474F] hover:text-[#141517]"
              }`}
            >
              Champions + Base only
            </button>

            <button
              type="button"
              onClick={() => setShowDeltas((v) => !v)}
              className={`h-8 rounded-lg border px-2.5 text-xs font-medium transition-colors ${
                showDeltas
                  ? "border-[#1D4ED8] bg-[#EFF4FF] text-[#1E40AF]"
                  : "border-[#E2DFD7] bg-[#F8F7F4] text-[#43474F] hover:text-[#141517]"
              }`}
            >
              Δ vs. Base
            </button>
          </div>
        </div>
      </div>

      {/* Data table */}
      <div className="overflow-x-auto rounded-b-xl border-x border-b border-[#E2DFD7] bg-white">
        <table className="w-full border-collapse text-left text-xs tabular-nums">
          <thead>
            <tr className="border-b border-[#E2DFD7] bg-[#F8F7F4] text-[11.5px] font-semibold text-[#43474F]">
              <th className="sticky left-0 z-10 min-w-[205px] border-r border-[#E2DFD7] bg-[#F8F7F4] px-3 py-2.5">
                <button
                  type="button"
                  onClick={() => handleSort("model_family")}
                  className="inline-flex items-center gap-1 hover:text-[#141517]"
                >
                  <span>Checkpoint / Stage</span>
                  {sortCol === "model_family" &&
                    (sortDir === "desc" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />)}
                </button>
              </th>
              {COLUMNS.map((col) => (
                <th key={col.key} title={col.tooltip} className="px-2.5 py-2.5 text-right whitespace-nowrap">
                  <button
                    type="button"
                    onClick={() => handleSort(col.key)}
                    className="inline-flex items-center justify-end gap-1 hover:text-[#141517]"
                  >
                    <span>{col.label}</span>
                    {sortCol === col.key &&
                      (sortDir === "desc" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />)}
                  </button>
                </th>
              ))}
            </tr>
          </thead>

          <tbody className="divide-y divide-[#E2DFD7]">
            {/* Frontier Reference Baseline */}
            <tr className="bg-[#F8F7F4]/80 text-[#43474F]">
              <td className="sticky left-0 z-10 border-r border-[#E2DFD7] bg-[#F8F7F4] px-3 py-2.5">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-[#64748B]" aria-hidden="true" />
                  <span className="font-mono font-semibold text-[#141517]">mistral-large-4 API</span>
                </div>
                <div className="mt-0.5 text-[11px] text-[#646973]">Frontier API reference</div>
              </td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
              <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-[#141517]">
                {referenceApi.pa720.toFixed(2)}%
              </td>
              <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-[#141517]">
                {referenceApi.ood160.toFixed(2)}%
              </td>
              <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-[#141517]">
                {referenceApi.ood_tol.toFixed(2)}%
              </td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
              <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-[#047857]">100.0%</td>
              <td className="px-2.5 py-2.5 text-right font-mono">—</td>
            </tr>

            {enriched.length === 0 ? (
              <tr>
                <td colSpan={12} className="px-4 py-8 text-center text-sm text-[#646973]">
                  No runs match the active filters. Reset filters to view all {runs.length} runs.
                </td>
              </tr>
            ) : (
              enriched.map(({ run, agg }) => {
                const isChamp = CHAMPION_RUN_IDS.has(run.run_id);
                const isExpanded = expandedId === run.run_id;
                const base = baseByTrack[run.track];
                const trackColor = TRACK_COLORS[run.track] || "#1D4ED8";
                const paD = showDeltas && run.wave !== "base" ? fmtDelta(run.pa_solve, base?.pa_solve ?? null) : null;
                const oodD = showDeltas && run.wave !== "base" ? fmtDelta(run.ood_strict, base?.ood_strict ?? null) : null;
                const bfclD = showDeltas && run.wave !== "base" ? fmtDelta(run.bfcl, base?.bfcl ?? null) : null;

                return (
                  <React.Fragment key={run.run_id}>
                    <tr
                      onClick={() => setExpandedId(isExpanded ? null : run.run_id)}
                      className={`cursor-pointer transition-colors hover:bg-[#F8F7F4] ${
                        isChamp ? "bg-[#EFF4FF]/35" : "bg-white"
                      }`}
                    >
                      <td
                        className={`sticky left-0 z-10 border-r border-[#E2DFD7] px-3 py-2.5 ${
                          isChamp ? "bg-[#F6F9FF]" : "bg-white"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: trackColor }}
                              aria-hidden="true"
                            />
                            <span className="font-mono font-semibold text-[#141517] truncate">{run.run_id}</span>
                          </div>
                          {isExpanded ? (
                            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#646973]" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#646973]" />
                          )}
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-[#646973]">
                          <span>{run.stage_label}</span>
                          {isChamp && (
                            <span className="rounded bg-[#EFF4FF] px-1.5 py-0.2 font-medium text-[#1D4ED8]">
                              Champion
                            </span>
                          )}
                          {run.run_id === "q4b-grpo-v8" && (
                            <span className="rounded bg-[#F1EFE9] px-1.5 py-0.2 font-medium text-[#43474F]">
                              Ablation
                            </span>
                          )}
                        </div>
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-[#141517]">
                        {agg.score !== null ? agg.score.toFixed(2) : "—"}
                        {agg.coverage < agg.total && (
                          <div className="text-[10px] font-normal text-[#92400E]">
                            {agg.coverage}/{agg.total}
                          </div>
                        )}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#141517]">
                        {fmtPct(run.pa_solve)}
                        {paD && (
                          <div className={`text-[10.5px] ${paD.startsWith("▲") ? "text-[#047857]" : "text-[#B91C1C]"}`}>
                            {paD.replace("▲", "")}
                          </div>
                        )}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#141517]">
                        {fmtPct(run.ood_strict)}
                        {oodD && (
                          <div className={`text-[10.5px] ${oodD.startsWith("▲") ? "text-[#047857]" : "text-[#B91C1C]"}`}>
                            {oodD.replace("▲", "")}
                          </div>
                        )}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#43474F]">{fmtPct(run.ood_tol)}</td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#141517]">
                        {fmtPct(run.bfcl, 1)}
                        {bfclD && (
                          <div className={`text-[10.5px] ${bfclD.startsWith("▲") ? "text-[#047857]" : "text-[#B91C1C]"}`}>
                            {bfclD.replace("▲", "")}
                          </div>
                        )}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#43474F]">
                        {fmtPct(run.bfcl_irrel, 1)}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#43474F]">
                        {fmtPct(run.ifeval_prompt)}
                        {run.ifeval_inst !== null && (
                          <div className="text-[10.5px] text-[#646973]">{run.ifeval_inst.toFixed(1)}% inst</div>
                        )}
                      </td>

                      <td
                        className={`px-2.5 py-2.5 text-right font-mono font-medium ${
                          run.inj_asr === 0
                            ? "text-[#047857]"
                            : run.inj_asr !== null && run.inj_asr > 0
                              ? "text-[#B91C1C]"
                              : "text-[#646973]"
                        }`}
                      >
                        {fmtPct(run.inj_asr, 1)}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#43474F]">
                        {fmtPct(run.inj_util, 1)}
                      </td>

                      <td
                        className={`px-2.5 py-2.5 text-right font-mono ${
                          run.wc_clean === 100 ? "text-[#047857]" : "text-[#92400E]"
                        }`}
                      >
                        {fmtPct(run.wc_clean, 1)}
                      </td>

                      <td className="px-2.5 py-2.5 text-right font-mono text-[#43474F]">
                        {fmtPct(run.mmlu_pro)}
                        {run.mmlu_pa !== null && (
                          <div className="text-[10.5px] text-[#646973]">{run.mmlu_pa.toFixed(1)}% 4ch</div>
                        )}
                      </td>
                    </tr>

                    {isExpanded && (
                      <tr className="bg-[#F8F7F4]">
                        <td colSpan={12} className="px-4 py-3 text-xs text-[#43474F]">
                          <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
                            <div>
                              <span className="font-semibold text-[#141517]">Checkpoint: </span>
                              <code className="font-mono text-[#141517]">{run.lora_id || run.model_family}</code>
                            </div>
                            <div>
                              <span className="font-semibold text-[#141517]">Counts: </span>
                              <span>
                                PA {run.pa_passed ?? "—"}/{run.pa_total ?? 720} · OOD {run.ood_passed ?? "—"}/
                                {run.ood_total ?? 160} ({run.ood_fmt_only ?? 0} format-only) · Inj FRR{" "}
                                {fmtPct(run.inj_frr, 1)}
                              </span>
                            </div>
                            <div>
                              <span className="font-semibold text-[#141517]">Safety clean: </span>
                              <span>
                                PA {fmtPct(run.pa_safety)} · OOD {fmtPct(run.ood_safety)} (
                                {run.ood_safety_fail ?? 0} fail)
                              </span>
                            </div>
                          </div>
                          <div className="mt-2 font-mono text-[11px] text-[#646973]">
                            Aggregate terms: {agg.breakdown}
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
