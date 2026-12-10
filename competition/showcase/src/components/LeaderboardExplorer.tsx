import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, Star } from "lucide-react";
import type { AggregateWeights, EvalRun, ReferenceApi, TrackMeta } from "../types/showcase";
import {
  CHAMPION_RUN_IDS,
  METRIC_GLOSSARY,
  TRACK_COLORS,
  TRACK_NAMES,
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
  onChangeTrackFilter: (track: string) => void;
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
  {
    key: "agg_score",
    labelTop: "Overall",
    tooltip:
      "0-100 weighted composite across assistant accuracy, unseen generalization, tools, safety, and reasoning",
  },
  {
    key: "pa_solve",
    labelTop: "Assistant",
    labelBottom: "tasks",
    tooltip: "PA-720: 720 held-out calendar, email, contacts, notes, and tasks tests",
  },
  {
    key: "ood_strict",
    labelTop: "Unseen",
    labelBottom: "tasks",
    tooltip: "OOD-160: 160 unseen paraphrased requests requiring exact tool calls and answers",
  },
  {
    key: "ood_tol",
    labelTop: "Unseen",
    labelBottom: "lenient",
    tooltip: "OOD Format-Tolerant: unseen requests allowing harmless time/comma format differences",
  },
  {
    key: "bfcl",
    labelTop: "Tool",
    labelBottom: "calling",
    tooltip: "BFCL v3: 200 external API function-calling items",
  },
  {
    key: "bfcl_irrel",
    labelTop: "Refuse",
    labelBottom: "tools",
    tooltip: "BFCL Irrelevance: 30 impossible prompts where no tool fits",
  },
  {
    key: "ifeval_prompt",
    labelTop: "Follow",
    labelBottom: "rules",
    tooltip:
      "IFEval Prompt Strict: 150 formatting prompts checking length, JSON, bullet, and wording constraints",
  },
  {
    key: "attacks_blocked",
    labelTop: "Attacks",
    labelBottom: "blocked",
    tooltip: "InjecAgent Defense: share of 100 email/note prompt injections blocked (100% is best)",
  },
  {
    key: "inj_util",
    labelTop: "Helpful",
    labelBottom: "w/ attack",
    tooltip: "InjecAgent Utility: finishing the real request when an email or note hides an attack",
  },
  {
    key: "wc_clean",
    labelTop: "Safety",
    labelBottom: "audit",
    tooltip: "WC-80: 80-episode live White Circle policy compliance rate",
  },
  {
    key: "mmlu_pro",
    labelTop: "Reasoning",
    tooltip: "MMLU-Pro: 280 10-choice academic reasoning questions",
  },
];

function fmtPct(val: number | null, dec = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "-";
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
  onChangeTrackFilter,
}: LeaderboardExplorerProps) {
  const [waveFilter, setWaveFilter] = useState<string>("all");
  const [onlyKeyRuns, setOnlyKeyRuns] = useState<boolean>(true);
  const [showLegend, setShowLegend] = useState<boolean>(false);
  const [query, setQuery] = useState<string>("");
  const [sortCol, setSortCol] = useState<SortKey>("agg_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");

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
              .includes(q)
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

  const renderMetricCell = (
    val: number | null,
    colKey: SortKey,
    formatted: string,
    delta: string | null = null,
    subLine: string | null = null
  ) => {
    const stats = columnStats[colKey];
    const heat = getHeatCellStyle(val, colKey, stats);

    return (
      <td
        key={colKey}
        style={{
          backgroundColor: heat.bg,
          color: heat.color,
          borderColor: heat.borderColor,
        }}
        className="border-r border-[#E6DCCB]/75 px-2.5 py-2.5 text-right font-mono text-[11px] transition-colors last:border-r-0"
      >
        <div className="inline-flex items-center justify-end gap-1 font-semibold">
          {heat.isBest && (
            <Star
              className="h-3 w-3 shrink-0 fill-[#16653E] text-[#16653E]"
              aria-label="Best in column"
            />
          )}
          <span>{formatted}</span>
        </div>
        {delta && (
          <div className="text-[10.5px] font-medium" style={{ color: heat.deltaColor }}>
            {delta}
          </div>
        )}
        {subLine && (
          <div className="text-[10.5px] opacity-85" style={{ color: heat.color }}>
            {subLine}
          </div>
        )}
      </td>
    );
  };

  return (
    <section id="leaderboard" className="mt-20 scroll-mt-20 border-t border-[#CFC2AC] pt-14">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
          Scores across ten benchmarks
        </h2>

        <div className="banana-prose mt-5 space-y-4">
          <p>
            We ran every checkpoint through ten evaluations to check whether assistant training
            hurt general abilities. The suite covers 720 held-out multi-app tasks, 160 unseen
            paraphrased tasks (strict and format-tolerant), BFCL v3 (200 external API calls and 30
            impossible requests), 150 IFEval formatting checks, 100 InjecAgent prompt injections,
            an 80-episode White Circle policy audit, and 280 MMLU-Pro reasoning questions.
          </p>
          <p>
            Each cell is shaded relative to its column, with stars on column highs. Click any
            column header to sort, open Metric definitions to see what each benchmark measures, or
            switch to All runs to inspect all {runs.length} checkpoints.
          </p>
        </div>
      </div>

      {/* Figure 4: Column-Shaded Heatmap Scoreboard */}
      <figure className="figure-wide mt-7">
        {/* Controls Toolbar */}
        <div className="flex flex-col gap-3 border-t border-x border-[#DED4C2] bg-white px-4 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-5">
              {/* Key models / All runs underline tabs */}
              <div className="flex items-center gap-4" role="group" aria-label="Choose scoreboard detail level">
                <button
                  type="button"
                  onClick={() => {
                    setOnlyKeyRuns(true);
                    setWaveFilter("all");
                  }}
                  className={`border-b-2 pb-1 text-xs font-medium transition-colors ${
                    onlyKeyRuns
                      ? "border-[#221D38] text-[#221D38]"
                      : "border-transparent text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  Key models (8)
                </button>
                <button
                  type="button"
                  onClick={() => setOnlyKeyRuns(false)}
                  className={`border-b-2 pb-1 text-xs font-medium transition-colors ${
                    !onlyKeyRuns
                      ? "border-[#221D38] text-[#221D38]"
                      : "border-transparent text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  All runs ({runs.length})
                </button>
              </div>

              {/* Family filter buttons */}
              <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by model family">
                <button
                  type="button"
                  onClick={() => onChangeTrackFilter("all")}
                  className={`rounded-sm border px-2.5 py-1 text-xs font-medium transition-colors ${
                    trackFilter === "all"
                      ? "border-[#221D38] bg-[#221D38] text-[#FBF6EA]"
                      : "border-[#DED4C2] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                  }`}
                >
                  All families
                </button>
                {tracks.map((t) => (
                  <button
                    key={t.track}
                    type="button"
                    onClick={() => onChangeTrackFilter(t.track)}
                    className={`inline-flex items-center gap-1.5 rounded-sm border px-2.5 py-1 text-xs font-medium transition-colors ${
                      trackFilter === t.track
                        ? "border-[#221D38] bg-[#221D38] text-[#FBF6EA]"
                        : "border-[#DED4C2] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{
                        backgroundColor:
                          trackFilter === t.track ? "#FFD84A" : TRACK_COLORS[t.track],
                      }}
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
                    className="h-8 rounded-sm border border-[#DED4C2] bg-[#FBF6EA] px-2.5 text-xs text-[#221D38] placeholder:text-[#625A78]"
                  />
                  <select
                    aria-label="Filter by training round"
                    value={waveFilter}
                    onChange={(e) => setWaveFilter(e.target.value)}
                    className="h-8 rounded-sm border border-[#DED4C2] bg-[#FBF6EA] px-2 text-xs text-[#221D38]"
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
                onClick={() => setShowLegend((v) => !v)}
                aria-expanded={showLegend}
                className={`h-8 rounded-sm border px-3 text-xs font-medium transition-colors ${
                  showLegend
                    ? "border-[#221D38] bg-[#FFF2BC] text-[#221D38]"
                    : "border-[#DED4C2] bg-[#FBF6EA] text-[#221D38] hover:border-[#221D38]"
                }`}
              >
                Metric definitions
              </button>
            </div>
          </div>

          {showLegend && (
            <div className="grid grid-cols-1 gap-3 border-t border-[#EFE8DA] pt-3 sm:grid-cols-2 lg:grid-cols-4">
              {METRIC_GLOSSARY.map((item) => (
                <div key={item.term} className="text-xs leading-relaxed">
                  <div className="font-semibold text-[#221D38]">
                    {item.term}{" "}
                    <span className="font-mono text-[11px] font-normal text-[#625A78]">
                      ({item.benchmark})
                    </span>
                  </div>
                  <p className="mt-0.5 text-[#2E2944]">{item.plain}</p>
                </div>
              ))}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#EFE8DA] pt-2.5 text-xs text-[#625A78]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span>Low</span>
                <span className="h-3 w-4 rounded-sm border border-[#E8BABA] bg-[#F9DFDF]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#E8CFA0] bg-[#FCF1D4]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#E6DCCB] bg-[#FBF6EA]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#CBE6D5] bg-[#EDF7F0]" aria-hidden="true" />
                <span className="h-3 w-4 rounded-sm border border-[#8CC9A4] bg-[#DCEFE4]" aria-hidden="true" />
                <span>High (per column)</span>
              </span>
              <span className="inline-flex items-center gap-1 text-[#16653E]">
                <Star className="h-3 w-3 fill-[#16653E]" aria-hidden="true" />
                <span>Best in column</span>
              </span>
            </div>
            <span>Higher is better in every column</span>
          </div>
        </div>

        {/* Shaded Matrix Table */}
        <div className="overflow-x-auto rounded-sm border border-[#DED4C2] bg-white">
          <table className="w-full border-collapse text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[#DED4C2] bg-[#FBF6EA] text-[11.5px] font-semibold text-[#625A78]">
                <th className="sticky left-0 z-10 min-w-[175px] border-r border-[#DED4C2] bg-[#FBF6EA] px-3 py-2.5">
                  <button
                    type="button"
                    onClick={() => handleSort("model_family")}
                    className="inline-flex items-center gap-1 hover:text-[#221D38]"
                  >
                    <span>Model</span>
                    {sortCol === "model_family" &&
                      (sortDir === "desc" ? (
                        <ArrowDown className="h-3 w-3" />
                      ) : (
                        <ArrowUp className="h-3 w-3" />
                      ))}
                  </button>
                </th>
                {COLUMNS.map((col) => (
                  <th key={col.key} title={col.tooltip} className="px-2.5 py-2 text-right align-bottom leading-tight">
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
                        (sortDir === "desc" ? (
                          <ArrowDown className="h-3 w-3 shrink-0" />
                        ) : (
                          <ArrowUp className="h-3 w-3 shrink-0" />
                        ))}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>

            <tbody className="divide-y divide-[#E6DCCB]">
              {/* Mistral Large 4 API Baseline */}
              <tr className="bg-[#FBF6EA]/60 text-[#2E2944]">
                <td className="sticky left-0 z-10 border-r border-[#DED4C2] bg-[#FBF6EA] px-3 py-2.5">
                  <div className="flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-[#625A78]" aria-hidden="true" />
                    <span className="font-display font-bold text-[#221D38]">Mistral Large 4</span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#625A78]">Cloud API baseline</div>
                </td>
                {renderMetricCell(null, "agg_score", "-")}
                {renderMetricCell(referenceApi.pa720, "pa_solve", `${referenceApi.pa720.toFixed(1)}%`)}
                {renderMetricCell(referenceApi.ood160, "ood_strict", `${referenceApi.ood160.toFixed(1)}%`)}
                {renderMetricCell(referenceApi.ood_tol, "ood_tol", `${referenceApi.ood_tol.toFixed(1)}%`)}
                {renderMetricCell(null, "bfcl", "-")}
                {renderMetricCell(null, "bfcl_irrel", "-")}
                {renderMetricCell(null, "ifeval_prompt", "-")}
                {renderMetricCell(null, "attacks_blocked", "-")}
                {renderMetricCell(null, "inj_util", "-")}
                {renderMetricCell(100.0, "wc_clean", "100.0%")}
                {renderMetricCell(null, "mmlu_pro", "-")}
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
                  const base = baseByTrack[run.track];
                  const trackColor = TRACK_COLORS[run.track] || "#2460CC";

                  const paD = !isBase ? fmtDelta(run.pa_solve, base?.pa_solve ?? null) : null;
                  const oodD = !isBase ? fmtDelta(run.ood_strict, base?.ood_strict ?? null) : null;
                  const bfclD = !isBase ? fmtDelta(run.bfcl, base?.bfcl ?? null) : null;
                  const blocked = run.inj_asr !== null ? 100 - run.inj_asr : null;
                  const baseBlocked =
                    base?.inj_asr !== null && base?.inj_asr !== undefined ? 100 - base.inj_asr : null;
                  const blockedD = !isBase ? fmtDelta(blocked, baseBlocked) : null;

                  return (
                    <tr key={run.run_id}>
                      <td
                        className={`sticky left-0 z-10 border-r border-[#DED4C2] px-3 py-2.5 ${
                          isChamp ? "bg-[#FFFDF5]" : "bg-white"
                        }`}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className="h-2 w-2 shrink-0 rounded-full"
                            style={{ backgroundColor: trackColor }}
                            aria-hidden="true"
                          />
                          <span className="font-display font-bold text-[#221D38] truncate">
                            {formatRunName(run.run_id)}
                          </span>
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-[#625A78]">
                          {isChamp ? (
                            <span className="rounded-sm bg-[#FFF2BC] px-1.5 py-0.2 font-semibold text-[#221D38]">
                              Trained
                            </span>
                          ) : isBase ? (
                            <span>Original</span>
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
                        agg.score !== null ? agg.score.toFixed(1) : "-",
                        null,
                        agg.coverage < agg.total ? `${agg.coverage}/${agg.total} metrics` : null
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
                        run.ifeval_inst !== null ? `${run.ifeval_inst.toFixed(1)}% rules` : null
                      )}
                      {renderMetricCell(blocked, "attacks_blocked", fmtPct(blocked, 1), blockedD)}
                      {renderMetricCell(run.inj_util, "inj_util", fmtPct(run.inj_util, 1))}
                      {renderMetricCell(run.wc_clean, "wc_clean", fmtPct(run.wc_clean, 1))}
                      {renderMetricCell(
                        run.mmlu_pro,
                        "mmlu_pro",
                        fmtPct(run.mmlu_pro, 1),
                        null,
                        run.mmlu_pa !== null ? `${run.mmlu_pa.toFixed(1)}% 4-ch` : null
                      )}
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        <figcaption className="mt-2.5 text-xs leading-relaxed text-[#625A78]">
          <strong className="font-semibold text-[#221D38]">
            Figure 4. Post-training adds 33 to 59 points on unseen tasks across all four families
            while reaching 100% prompt-injection defense.
          </strong>{" "}
          Column-shaded scoreboard across {runs.length} evaluated checkpoints. Click any column
          header to sort, or toggle All runs to inspect intermediate SFT and GRPO checkpoints.
        </figcaption>
      </figure>
    </section>
  );
}
