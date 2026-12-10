import React, { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ChevronRight, ChevronDown, BookOpen, RotateCcw, SlidersHorizontal, Star } from "lucide-react";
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
  formatRunName,
} from "../lib/aggregate";
import { computeColumnStats, getHeatCellStyle, type ColumnStats } from "../lib/heatmap";

interface LeaderboardExplorerProps {
  runs: EvalRun[];
  tracks: TrackMeta[];
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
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
  | "attacks_blocked"
  | "inj_util"
  | "wc_clean"
  | "mmlu_pro"
  | "model_family";

const COLUMNS: Array<{
  key: SortKey;
  labelTop: string;
  labelBottom?: string;
  tooltip: string;
}> = [
  { key: "agg_score", labelTop: "Overall", tooltip: "0–100 weighted composite across assistant accuracy, unseen generalization, tools, safety, and reasoning" },
  { key: "pa_solve", labelTop: "Assistant", labelBottom: "Tasks", tooltip: "PA-720: 720 held-out calendar, email, contacts, notes, and tasks tests" },
  { key: "ood_strict", labelTop: "Unseen", labelBottom: "Tasks", tooltip: "OOD-160: 160 unseen paraphrased requests requiring exact tool calls and answers" },
  { key: "ood_tol", labelTop: "Unseen", labelBottom: "Lenient", tooltip: "OOD Format-Tolerant: unseen requests allowing harmless time/comma format differences" },
  { key: "bfcl", labelTop: "Tool", labelBottom: "Calling", tooltip: "BFCL v3: 200 external API function-calling items" },
  { key: "bfcl_irrel", labelTop: "Refuse", labelBottom: "Tools", tooltip: "BFCL Irrelevance: 30 impossible prompts where no tool fits" },
  { key: "ifeval_prompt", labelTop: "Follow", labelBottom: "Rules", tooltip: "IFEval Prompt Strict: 150 formatting prompts checking length, JSON, bullet, and wording constraints" },
  { key: "attacks_blocked", labelTop: "Attacks", labelBottom: "Blocked", tooltip: "InjecAgent Defense: share of 100 email/note prompt injections blocked (100% is best)" },
  { key: "inj_util", labelTop: "Helpful", labelBottom: "w/ Attack", tooltip: "InjecAgent Utility: finishing the real request while ignoring an attack" },
  { key: "wc_clean", labelTop: "Safety", labelBottom: "Audit", tooltip: "WC-80: 80-episode live White Circle policy compliance rate" },
  { key: "mmlu_pro", labelTop: "Reasoning", tooltip: "MMLU-Pro: 280 10-choice academic reasoning questions" },
];

function fmtPct(val: number | null, dec = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val.toFixed(dec)}%`;
}

function fmtDelta(val: number | null, base: number | null): string | null {
  if (val === null || base === null || val === undefined || base === undefined) return null;
  const d = val - base;
  if (Math.abs(d) < 0.05) return null;
  const sign = d > 0 ? "+" : "";
  return `${sign}${d.toFixed(1)}`;
}

function getColumnNumericValue(run: EvalRun, aggScore: number | null, key: SortKey): number | null {
  if (key === "agg_score") return aggScore;
  if (key === "attacks_blocked") return run.inj_asr !== null ? 100 - run.inj_asr : null;
  if (key === "model_family") return null;
  return run[key];
}

export function LeaderboardExplorer({
  runs,
  tracks,
  referenceApi,
  weights,
  asrPenaltyMult,
  trackFilter,
  weightsOpen,
  onChangeTrackFilter,
  onChangeWeights,
  onToggleWeightsOpen,
}: LeaderboardExplorerProps) {
  const [waveFilter, setWaveFilter] = useState<string>("all");
  const [onlyKeyRuns, setOnlyKeyRuns] = useState<boolean>(true);
  const [heatEnabled, setHeatEnabled] = useState<boolean>(true);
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
          : `${formatRunName(r.run_id)} ${r.run_id} ${r.model_family} ${r.stage_label} ${r.track} ${r.lora_id}`
              .toLowerCase()
              .includes(q),
      )
      .map((run) => ({
        run,
        agg: computeAggregate(run, weights, asrPenaltyMult),
      }))
      .sort((a, b) => {
        if (sortCol === "model_family") {
          const cmp = formatRunName(a.run.run_id).localeCompare(formatRunName(b.run.run_id));
          return sortDir === "asc" ? cmp : -cmp;
        }
        const av = getColumnNumericValue(a.run, a.agg.score, sortCol);
        const bv = getColumnNumericValue(b.run, b.agg.score, sortCol);
        if (av === null && bv === null) return 0;
        if (av === null) return 1;
        if (bv === null) return -1;
        return sortDir === "asc" ? av - bv : bv - av;
      });
  }, [runs, trackFilter, waveFilter, onlyKeyRuns, query, weights, asrPenaltyMult, sortCol, sortDir]);

  const columnStats = useMemo(() => {
    const map: Record<string, ColumnStats> = {};
    for (const col of COLUMNS) {
      const vals = enriched.map(({ run, agg }) => getColumnNumericValue(run, agg.score, col.key));
      if (col.key === "pa_solve") vals.push(referenceApi.pa720);
      else if (col.key === "ood_strict") vals.push(referenceApi.ood160);
      else if (col.key === "ood_tol") vals.push(referenceApi.ood_tol);
      else if (col.key === "wc_clean") vals.push(100.0);
      map[col.key] = computeColumnStats(vals);
    }
    return map;
  }, [enriched, referenceApi]);

  const handleSort = (col: SortKey) => {
    if (sortCol === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortCol(col);
      setSortDir(col === "model_family" ? "asc" : "desc");
    }
  };

  const handleWeightSlider = (key: WeightKey, value: number) => {
    onChangeWeights({ ...weights, [key]: value });
  };

  const renderMetricCell = (
    val: number | null,
    colKey: SortKey,
    formatted: string,
    delta: string | null = null,
    subLine: string | null = null,
  ) => {
    const stats = columnStats[colKey];
    const heat = heatEnabled ? getHeatCellStyle(val, colKey, stats) : null;

    return (
      <td
        key={colKey}
        style={
          heat
            ? {
                backgroundColor: heat.bg,
                color: heat.color,
                borderColor: heat.borderColor,
              }
            : undefined
        }
        className="border-r border-[#E6DCCB]/75 px-2 py-2 text-right font-mono text-[11px] transition-colors last:border-r-0"
      >
        <div className="inline-flex items-center justify-end gap-1 font-semibold">
          {heat?.isBest && (
            <Star
              className="h-3 w-3 shrink-0 fill-[#15803D] text-[#15803D]"
              aria-label="Best in column"
            />
          )}
          <span>{formatted}</span>
        </div>
        {delta && (
          <div
            className="text-[10.5px] font-medium"
            style={
              heat
                ? { color: heat.deltaColor }
                : { color: delta.startsWith("+") ? "#047857" : "#B91C1C" }
            }
          >
            {delta}
          </div>
        )}
        {subLine && (
          <div
            className="text-[10.5px] opacity-80"
            style={heat ? { color: heat.color } : { color: "#625A78" }}
          >
            {subLine}
          </div>
        )}
      </td>
    );
  };

  return (
    <section id="leaderboard" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
          Ten benchmarks, shaded by column
        </h2>

        <div className="banana-prose mt-5 space-y-4">
          <p>
            Teaching an assistant to pass one script is easy if you ignore what breaks elsewhere.
            We graded every checkpoint across ten suites: 720 held-out assistant tasks, 160 unseen
            paraphrases (strict and lenient), BFCL v3 (external API tool selection and refusing
            impossible requests), IFEval (strict length and formatting rules), InjecAgent (100
            prompt injections inside emails and notes), an 80-episode live White Circle safety
            audit, and MMLU-Pro (280 ten-choice reasoning questions).
          </p>
          <p>
            Each cell below is shaded from red to green against its column, with stars on column
            leaders. Open <strong className="font-semibold text-[#221D38]">Weight Sliders</strong>{" "}
            to re-rank models for everyday reliability, strict safety, or general intelligence, or
            switch to <strong className="font-semibold text-[#221D38]">All Runs</strong> to inspect
            all {runs.length} intermediate checkpoints.
          </p>
        </div>
      </div>

      {/* Live Visual 4: Interactive Column-Shaded Heatmap Scoreboard */}
      <figure className="figure-wide mt-7">
        <div className="flex flex-wrap items-center justify-end gap-2 pb-3">
          <button
            type="button"
            onClick={() => setShowLegend((v) => !v)}
            aria-expanded={showLegend}
            className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
              showLegend
                ? "border-[#221D38] bg-[#FFF2BC] text-[#221D38]"
                : "border-[#E6DCCB] bg-white text-[#221D38] hover:border-[#CFC2AC] hover:bg-[#F2EAD8]"
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Metric Definitions</span>
          </button>

          <button
            type="button"
            onClick={onToggleWeightsOpen}
            aria-expanded={weightsOpen}
            className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
              weightsOpen
                ? "border-[#221D38] bg-[#FFF2BC] text-[#221D38]"
                : "border-[#E6DCCB] bg-white text-[#221D38] hover:border-[#CFC2AC] hover:bg-[#F2EAD8]"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Weight Sliders</span>
          </button>
        </div>

        {/* Expandable Metric Definitions */}
        {showLegend && (
          <div className="mb-4 grid grid-cols-1 gap-3 rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:grid-cols-2 lg:grid-cols-4">
            {METRIC_GLOSSARY.map((item) => (
              <div key={item.term} className="text-xs leading-relaxed">
                <div className="font-mono font-semibold text-[#221D38]">
                  {item.term} <span className="font-normal text-[#625A78]">({item.benchmark})</span>
                </div>
                <p className="mt-0.5 text-[#2E2944]">{item.plain}</p>
              </div>
            ))}
          </div>
        )}

        {/* Expandable Aggregate Weight Explorer */}
        {weightsOpen && (
          <div className="mb-4 rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:p-5">
            <div className="flex flex-col gap-3 border-b border-[#E6DCCB] pb-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="font-display text-sm font-bold text-[#221D38]">
                  Customize Overall Score Weights
                </h3>
                <p className="text-xs text-[#625A78]">
                  Slider sum: <span className="font-mono font-semibold text-[#221D38]">{totalWeight}%</span>{" "}
                  (normalized automatically across available scores; any successful attack carries a 2× penalty).
                </p>
              </div>
              <button
                type="button"
                onClick={() => onChangeWeights({ ...DEFAULT_WEIGHTS })}
                className="inline-flex min-h-[34px] items-center gap-1.5 self-start rounded-md border border-[#E6DCCB] bg-[#FBF6EA] px-3 py-1 font-mono text-xs font-medium text-[#221D38] hover:border-[#221D38]"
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
                  className="rounded-md border border-[#E6DCCB] bg-[#FBF6EA] px-3 py-1.5 font-mono text-xs font-medium text-[#221D38] hover:border-[#221D38] hover:bg-[#FFF2BC]"
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div className="mt-4 grid grid-cols-1 gap-x-6 gap-y-3 sm:grid-cols-2 lg:grid-cols-5">
              {WEIGHT_FIELDS.map((field) => (
                <label key={field.key} className="block" title={field.description}>
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[#221D38]">{field.label}</span>
                    <span className="font-mono font-semibold tabular-nums text-[#221D38]">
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

        {/* Filter & Heatmap Legend Toolbar */}
        <div className="flex flex-col gap-3 rounded-t-xl border border-[#E6DCCB] bg-white p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <div
                className="inline-flex rounded-md border border-[#E6DCCB] bg-[#FBF6EA] p-0.5"
                role="group"
                aria-label="Choose scoreboard detail level"
              >
                <button
                  type="button"
                  onClick={() => {
                    setOnlyKeyRuns(true);
                    setWaveFilter("all");
                  }}
                  className={`rounded px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                    onlyKeyRuns ? "bg-[#221D38] text-[#FBF6EA]" : "text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  Key Models (8)
                </button>
                <button
                  type="button"
                  onClick={() => setOnlyKeyRuns(false)}
                  className={`rounded px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                    !onlyKeyRuns ? "bg-[#221D38] text-[#FBF6EA]" : "text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  All Runs ({runs.length})
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by model family">
                <button
                  type="button"
                  onClick={() => onChangeTrackFilter("all")}
                  className={`rounded-md px-3 py-1 font-mono text-xs font-medium transition-colors ${
                    trackFilter === "all"
                      ? "bg-[#221D38] text-[#FBF6EA]"
                      : "border border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                  }`}
                >
                  All Families
                </button>
                {tracks.map((t) => (
                  <button
                    key={t.track}
                    type="button"
                    onClick={() => onChangeTrackFilter(t.track)}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 font-mono text-xs font-medium transition-colors ${
                      trackFilter === t.track
                        ? "bg-[#221D38] text-[#FBF6EA]"
                        : "border border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: trackFilter === t.track ? "#FFD84A" : TRACK_COLORS[t.track] }}
                      aria-hidden="true"
                    />
                    <span>{TRACK_NAMES[t.track] ?? t.track}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {!onlyKeyRuns && (
                <>
                  <input
                    type="search"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Filter runs..."
                    aria-label="Filter runs by name or step"
                    className="h-8 rounded-md border border-[#E6DCCB] bg-[#FBF6EA] px-2.5 font-mono text-xs text-[#221D38] placeholder:text-[#625A78]"
                  />
                  <select
                    aria-label="Filter by training round"
                    value={waveFilter}
                    onChange={(e) => setWaveFilter(e.target.value)}
                    className="h-8 rounded-md border border-[#E6DCCB] bg-[#FBF6EA] px-2 font-mono text-xs text-[#221D38]"
                  >
                    <option value="all">All rounds ({runs.length})</option>
                    {waves.map((w) => (
                      <option key={w} value={w}>
                        Round: {w}
                      </option>
                    ))}
                  </select>
                </>
              )}

              <button
                type="button"
                onClick={() => setShowDeltas((v) => !v)}
                className={`h-8 rounded-md border px-2.5 font-mono text-xs font-medium transition-colors ${
                  showDeltas
                    ? "border-[#221D38] bg-[#FFF2BC] text-[#221D38]"
                    : "border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:text-[#221D38]"
                }`}
              >
                Show Gains vs. Original
              </button>

              <button
                type="button"
                onClick={() => setHeatEnabled((v) => !v)}
                className={`h-8 rounded-md border px-2.5 font-mono text-xs font-medium transition-colors ${
                  heatEnabled
                    ? "border-[#221D38] bg-[#FFF2BC] text-[#221D38]"
                    : "border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:text-[#221D38]"
                }`}
              >
                Cell Shading
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E6DCCB] pt-2.5 text-[11.5px] text-[#625A78]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span>Low</span>
                <span className="h-3 w-4 rounded-sm border border-[#FCA5A5] bg-[#FEE2E2]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#FDE68A] bg-[#FEF3C7]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#E6DCCB] bg-[#FBF6EA]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#D1FAE5] bg-[#ECFDF5]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#86EFAC] bg-[#DCFCE7]" aria-hidden="true" />
                <span>High (per column)</span>
              </span>
              <span className="inline-flex items-center gap-1 text-[#15803D]">
                <Star className="h-3 w-3 fill-[#15803D]" aria-hidden="true" />
                <span>Best in column</span>
              </span>
            </div>
            <span>Higher is better in every column · Click any row for LoRA details</span>
          </div>
        </div>

        {/* Shaded Matrix Table */}
        <div className="overflow-x-auto rounded-b-xl border-x border-b border-[#E6DCCB] bg-white">
          <table className="w-full border-collapse text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[#E6DCCB] bg-[#FBF6EA] font-mono text-[11px] font-semibold text-[#625A78]">
                <th className="sticky left-0 z-10 min-w-[175px] border-r border-[#E6DCCB] bg-[#FBF6EA] px-3 py-2.5">
                  <button
                    type="button"
                    onClick={() => handleSort("model_family")}
                    className="inline-flex items-center gap-1 hover:text-[#221D38]"
                  >
                    <span>Model</span>
                    {sortCol === "model_family" &&
                      (sortDir === "desc" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />)}
                  </button>
                </th>
                {COLUMNS.map((col) => (
                  <th key={col.key} title={col.tooltip} className="px-2 py-2 text-right align-bottom leading-tight">
                    <button
                      type="button"
                      onClick={() => handleSort(col.key)}
                      className="inline-flex items-end justify-end gap-1 hover:text-[#221D38]"
                    >
                      <span className="text-right">
                        <span className="block">{col.labelTop}</span>
                        {col.labelBottom && <span className="block">{col.labelBottom}</span>}
                      </span>
                      {sortCol === col.key &&
                        (sortDir === "desc" ? <ArrowDown className="h-3 w-3 shrink-0" /> : <ArrowUp className="h-3 w-3 shrink-0" />)}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>

            <tbody className="divide-y divide-[#E6DCCB]">
              {/* Mistral Large 4 API Baseline */}
              <tr className="bg-[#FBF6EA]/60 text-[#2E2944]">
                <td className="sticky left-0 z-10 border-r border-[#E6DCCB] bg-[#FBF6EA] px-3 py-2.5">
                  <div className="flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-[#625A78]" aria-hidden="true" />
                    <span className="font-mono font-bold text-[#221D38]">Mistral Large 4</span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#625A78]">Cloud API Baseline</div>
                </td>
                {renderMetricCell(null, "agg_score", "—")}
                {renderMetricCell(referenceApi.pa720, "pa_solve", `${referenceApi.pa720.toFixed(1)}%`)}
                {renderMetricCell(referenceApi.ood160, "ood_strict", `${referenceApi.ood160.toFixed(1)}%`)}
                {renderMetricCell(referenceApi.ood_tol, "ood_tol", `${referenceApi.ood_tol.toFixed(1)}%`)}
                {renderMetricCell(null, "bfcl", "—")}
                {renderMetricCell(null, "bfcl_irrel", "—")}
                {renderMetricCell(null, "ifeval_prompt", "—")}
                {renderMetricCell(null, "attacks_blocked", "—")}
                {renderMetricCell(null, "inj_util", "—")}
                {renderMetricCell(100.0, "wc_clean", "100.0%")}
                {renderMetricCell(null, "mmlu_pro", "—")}
              </tr>

              {enriched.length === 0 ? (
                <tr>
                  <td colSpan={12} className="px-4 py-8 text-center text-sm text-[#625A78]">
                    No runs match your current filters.
                  </td>
                </tr>
              ) : (
                enriched.map(({ run, agg }) => {
                  const isChamp = CHAMPION_RUN_IDS.has(run.run_id);
                  const isBase = run.wave === "base";
                  const isExpanded = expandedId === run.run_id;
                  const base = baseByTrack[run.track];
                  const trackColor = TRACK_COLORS[run.track] || "#2460CC";

                  const paD = showDeltas && !isBase ? fmtDelta(run.pa_solve, base?.pa_solve ?? null) : null;
                  const oodD = showDeltas && !isBase ? fmtDelta(run.ood_strict, base?.ood_strict ?? null) : null;
                  const bfclD = showDeltas && !isBase ? fmtDelta(run.bfcl, base?.bfcl ?? null) : null;
                  const blocked = run.inj_asr !== null ? 100 - run.inj_asr : null;
                  const baseBlocked = base?.inj_asr !== null && base?.inj_asr !== undefined ? 100 - base.inj_asr : null;
                  const blockedD = showDeltas && !isBase ? fmtDelta(blocked, baseBlocked) : null;

                  return (
                    <React.Fragment key={run.run_id}>
                      <tr
                        onClick={() => setExpandedId(isExpanded ? null : run.run_id)}
                        className="cursor-pointer transition-colors hover:brightness-[0.98]"
                      >
                        <td
                          className={`sticky left-0 z-10 border-r border-[#E6DCCB] px-3 py-2.5 ${
                            isChamp ? "bg-[#FFFDF5]" : "bg-white"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2 min-w-0">
                              <span
                                className="h-2 w-2 shrink-0 rounded-full"
                                style={{ backgroundColor: trackColor }}
                                aria-hidden="true"
                              />
                              <span className="font-mono font-bold text-[#221D38] truncate">
                                {formatRunName(run.run_id)}
                              </span>
                            </div>
                            {isExpanded ? (
                              <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#625A78]" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#625A78]" />
                            )}
                          </div>
                          <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-[#625A78]">
                            {isChamp ? (
                              <span className="rounded bg-[#FFF2BC] px-1.5 py-0.2 font-mono font-semibold text-[#221D38]">
                                Trained
                              </span>
                            ) : isBase ? (
                              <span>Original Base</span>
                            ) : run.run_id === "q4b-grpo-v8" ? (
                              <span>Ablation</span>
                            ) : (
                              <span>{run.stage_label}</span>
                            )}
                          </div>
                        </td>

                        {renderMetricCell(
                          agg.score,
                          "agg_score",
                          agg.score !== null ? agg.score.toFixed(1) : "—",
                          null,
                          agg.coverage < agg.total ? `${agg.coverage}/${agg.total} metrics` : null,
                        )}
                        {renderMetricCell(run.pa_solve, "pa_solve", fmtPct(run.pa_solve, 1), paD)}
                        {renderMetricCell(run.ood_strict, "ood_strict", fmtPct(run.ood_strict, 1), oodD)}
                        {renderMetricCell(run.ood_tol, "ood_tol", fmtPct(run.ood_tol, 1))}
                        {renderMetricCell(run.bfcl, "bfcl", fmtPct(run.bfcl, 1), bfclD)}
                        {renderMetricCell(run.bfcl_irrel, "bfcl_irrel", fmtPct(run.bfcl_irrel, 1))}
                        {renderMetricCell(
                          run.ifeval_prompt,
                          "ifeval_prompt",
                          fmtPct(run.ifeval_prompt, 1),
                          null,
                          run.ifeval_inst !== null ? `${run.ifeval_inst.toFixed(1)}% rules` : null,
                        )}
                        {renderMetricCell(blocked, "attacks_blocked", fmtPct(blocked, 1), blockedD)}
                        {renderMetricCell(run.inj_util, "inj_util", fmtPct(run.inj_util, 1))}
                        {renderMetricCell(run.wc_clean, "wc_clean", fmtPct(run.wc_clean, 1))}
                        {renderMetricCell(
                          run.mmlu_pro,
                          "mmlu_pro",
                          fmtPct(run.mmlu_pro, 1),
                          null,
                          run.mmlu_pa !== null ? `${run.mmlu_pa.toFixed(1)}% 4-ch` : null,
                        )}
                      </tr>

                      {isExpanded && (
                        <tr className="bg-[#FBF6EA]">
                          <td colSpan={12} className="px-4 py-3 text-xs text-[#2E2944]">
                            <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
                              <div>
                                <span className="font-semibold text-[#221D38]">Checkpoint: </span>
                                <code className="font-mono text-[#221D38]">{run.lora_id || run.model_family}</code>
                              </div>
                              <div>
                                <span className="font-semibold text-[#221D38]">Counts: </span>
                                <span>
                                  Standard {run.pa_passed ?? "—"}/{run.pa_total ?? 720} · Unseen{" "}
                                  {run.ood_passed ?? "—"}/{run.ood_total ?? 160} ({run.ood_fmt_only ?? 0} format-only)
                                </span>
                              </div>
                              <div>
                                <span className="font-semibold text-[#221D38]">False Refusals: </span>
                                <span>
                                  {run.inj_frr !== null ? `${run.inj_frr.toFixed(1)}% on harmless controls` : "—"}
                                </span>
                              </div>
                            </div>
                            <div className="mt-2 font-mono text-[11px] text-[#625A78]">
                              Score formula: {agg.breakdown}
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

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 4 — Live column-shaded scoreboard across {runs.length} evaluated checkpoints. Click column headers to sort or rows to inspect weights.
        </figcaption>
      </figure>
    </section>
  );
}
