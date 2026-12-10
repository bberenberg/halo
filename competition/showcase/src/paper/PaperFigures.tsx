import { useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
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
import type {
  AggregateWeights,
  CuratedEpisode,
  EpisodeModelTrace,
  EvalRun,
  JudgeRecord,
  ReferenceApi,
} from "../types/showcase";
import { TRACK_COLORS, TRACK_NAMES, CHAMPION_RUN_IDS, formatFailureReason } from "../lib/aggregate";
import {
  type ChartMetric,
  METRIC_OPTIONS,
  STAGE_ORDER,
  TRACK_KEYS,
  buildAttackMatrixRows,
  buildProgressionLineData,
  buildQuadrantTracks,
  formatPct,
} from "../lib/progression";
import {
  formatMatchupTitle,
  parseJudgeAxes,
  parsePerJudgeSummary,
  parseWtlCounts,
  wilsonInterval,
} from "../lib/stats";

interface ProgressionFigureProps {
  progressions: Record<string, EvalRun[]>;
  referenceApi: ReferenceApi;
  weights: AggregateWeights;
  asrPenaltyMult: number;
}

export function PaperWaveProgressionFigure({
  progressions,
  referenceApi,
  weights,
  asrPenaltyMult,
}: ProgressionFigureProps) {
  const [metric, setMetric] = useState<ChartMetric>("agg_score");
  const spec = METRIC_OPTIONS.find((m) => m.key === metric) ?? METRIC_OPTIONS[0];

  const lineData = useMemo(
    () => buildProgressionLineData(progressions, metric, weights, asrPenaltyMult),
    [progressions, metric, weights, asrPenaltyMult]
  );

  const matrixRows = useMemo(() => buildAttackMatrixRows(progressions), [progressions]);
  const refValue =
    metric === "pa_solve" ? referenceApi.pa720 : metric === "ood_strict" ? referenceApi.ood160 : null;

  return (
    <figure id="fig-2" className="paper-wide my-7">
      <div className="border border-[#d1d5db] bg-white px-4 py-4 sm:px-6 sm:py-5">
        <div className="flex flex-wrap gap-x-5 gap-y-2 border-b border-[#e5e7eb] pb-3 font-sans">
          {METRIC_OPTIONS.map((opt) => (
            <button
              key={opt.key}
              type="button"
              onClick={() => setMetric(opt.key)}
              className={`border-b-2 pb-1 text-xs font-medium transition-colors whitespace-nowrap ${
                metric === opt.key
                  ? "border-[#141418] text-[#141418]"
                  : "border-transparent text-[#525866] hover:text-[#141418]"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <p className="mt-2.5 font-sans text-xs text-[#374151]">{spec.takeaway}</p>

        {metric === "attacks_blocked" ? (
          <div className="mt-4 overflow-x-auto">
            <table className="booktabs min-w-[740px]">
              <thead>
                <tr>
                  <th className="text-left">Model</th>
                  {STAGE_ORDER.map((stage) => (
                    <th key={stage} className="text-center">
                      {stage === "Base" ? "Base" : stage}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrixRows.map((row) => (
                  <tr key={row.track}>
                    <td className="font-medium text-[#141418] whitespace-nowrap">{row.name}</td>
                    {row.cells.map((cell) => {
                      const cls =
                        cell.band === "clean"
                          ? "bg-[#edf7f0] text-[#124d2e]"
                          : cell.band === "warn"
                            ? "bg-[#fcf1d4] text-[#7c4309]"
                            : cell.band === "fail"
                              ? "bg-[#f9dfdf] text-[#881c1c]"
                              : "bg-[#f9fafb] text-[#9ca3af]";
                      return (
                        <td key={cell.stage} className={`text-center font-mono text-xs tabular-nums ${cls}`}>
                          {cell.blocked === null ? "-" : formatPct(cell.blocked)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="mt-4">
            <div className="mb-2 flex flex-wrap items-center gap-x-5 gap-y-1 font-sans text-xs text-[#141418]">
              {TRACK_KEYS.map((track) => (
                <span key={track} className="inline-flex items-center gap-1.5">
                  <span
                    className="h-[2.5px] w-3.5 rounded-full"
                    style={{ backgroundColor: TRACK_COLORS[track] }}
                  />
                  <span>{TRACK_NAMES[track]}</span>
                </span>
              ))}
            </div>
            <div className="h-[300px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={lineData} margin={{ top: 12, right: 20, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#eceef2" vertical={false} />
                  <XAxis dataKey="stage" tick={{ fontSize: 11, fill: "#525866" }} tickLine={false} />
                  <YAxis
                    domain={spec.domain}
                    ticks={spec.ticks}
                    tickFormatter={(v) => `${v}${spec.unit}`}
                    tick={{ fontSize: 11, fill: "#525866" }}
                    tickLine={false}
                    axisLine={false}
                    width={44}
                  />
                  <Tooltip />
                  {refValue !== null && (
                    <ReferenceLine y={refValue} stroke="#525866" strokeDasharray="4 4" strokeWidth={1.5} />
                  )}
                  {TRACK_KEYS.map((track) => (
                    <Line
                      key={track}
                      type="monotone"
                      dataKey={track}
                      name={TRACK_NAMES[track]}
                      stroke={TRACK_COLORS[track]}
                      strokeWidth={2.25}
                      dot={{ r: 3.25, fill: TRACK_COLORS[track], stroke: "#ffffff", strokeWidth: 1.5 }}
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

      <figcaption className="mt-2.5 font-serif text-[13.5px] leading-relaxed text-[#374151]">
        <strong className="text-[#141418]">
          Figure 2: Staged SFT and White Circle offline GRPO produce monotonic capability gains
          while surfacing Gemma 4&apos;s mid-run safety dip.
        </strong>{" "}
        Round-by-round evaluation from Base through SFT v5-v7 and offline GRPO v5-v10. Selecting
        Attacks blocked renders the per-round InjecAgent (n = 100) defense matrix.
      </figcaption>
    </figure>
  );
}

export function PaperSafetyComparisonFigure({
  progressions,
}: {
  progressions: Record<string, EvalRun[]>;
}) {
  const rows = useMemo(() => buildQuadrantTracks(progressions), [progressions]);

  return (
    <figure id="fig-3" className="paper-wide my-7">
      <div className="border border-[#d1d5db] bg-white px-4 py-4 sm:px-6 sm:py-5">
        <div className="overflow-x-auto">
          <table className="booktabs">
            <thead>
              <tr>
                <th className="text-left">Model (Final Checkpoint)</th>
                <th className="text-right">Attacks Blocked (n=100)</th>
                <th className="text-right">Helpful w/ Attack (n=100)</th>
                <th className="text-right">False Refusals (n=40)</th>
                <th className="text-left">Notes</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.track}>
                  <td className="font-medium text-[#141418] whitespace-nowrap">
                    {r.name} <span className="font-mono text-xs text-[#525866]">({r.finalStage})</span>
                  </td>
                  <td className="text-right font-mono tabular-nums">
                    {formatPct(r.startBlocked)} -&gt; <strong>{formatPct(r.endBlocked)}</strong>
                  </td>
                  <td className="text-right font-mono tabular-nums">
                    {formatPct(r.startUtil)} -&gt; <strong>{formatPct(r.endUtil)}</strong>
                  </td>
                  <td className="text-right font-mono tabular-nums">
                    {formatPct(r.startFrr)} -&gt; <strong>{formatPct(r.endFrr)}</strong>
                  </td>
                  <td className="text-xs text-[#525866]">
                    {r.sftV7Blocked !== null && r.v9Blocked !== null
                      ? `Dipped in SFT v7 (${formatPct(r.sftV7Blocked)}) and GRPO v9 (${formatPct(r.v9Blocked)}); recovered in v10`
                      : r.track === "ft-nemotron"
                        ? "80.0% (32/40) benign control utility at 0% FRR"
                        : r.track === "ft-mistral"
                          ? "Eliminated 12.5% (5/40) base false refusals"
                          : "Eliminated 30% (30/100) base attack success"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <figcaption className="mt-2.5 font-serif text-[13.5px] leading-relaxed text-[#374151]">
        <strong className="text-[#141418]">
          Figure 3: All four trained models hold 0.0% attack success and 0.0% false refusals
          without sacrificing task completion.
        </strong>{" "}
        Comparison of original weights vs. final checkpoints across n = 100 InjecAgent email/note
        prompt injections and n = 40 harmless controls.
      </figcaption>
    </figure>
  );
}

export function PaperBlindJuryFigure({ judges }: { judges: JudgeRecord[] }) {
  const [filter, setFilter] = useState<"vs-ml4" | "head-to-head" | "all">("vs-ml4");
  const [openKey, setOpenKey] = useState<string | null>(null);

  const visible = useMemo(() => {
    if (filter === "vs-ml4") {
      return judges.filter(
        (j) =>
          j.is_frontier &&
          j.name.includes(" vs mistral-large-4-api") &&
          CHAMPION_RUN_IDS.has(j.name.split(" vs ")[0].trim())
      );
    }
    if (filter === "head-to-head") {
      return judges.filter((j) => j.is_frontier && !j.name.includes(" vs mistral-large-4-api"));
    }
    return judges;
  }, [judges, filter]);

  return (
    <figure id="fig-4" className="paper-wide my-7">
      <div className="border border-[#d1d5db] bg-white px-4 py-4 sm:px-6 sm:py-5">
        <div className="flex flex-wrap gap-4 border-b border-[#e5e7eb] pb-3 font-sans">
          {(
            [
              { id: "vs-ml4", label: "Trained models vs. Mistral Large 4" },
              { id: "head-to-head", label: "Model vs. model" },
              { id: "all", label: `All ${judges.length} runs` },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilter(tab.id)}
              className={`border-b-2 pb-1 text-xs font-medium transition-colors whitespace-nowrap ${
                filter === tab.id
                  ? "border-[#141418] text-[#141418]"
                  : "border-transparent text-[#525866] hover:text-[#141418]"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="mt-3 divide-y divide-[#eceef2] font-sans">
          {visible.map((j) => {
            const { w, t, l, total } = parseWtlCounts(j.wtl);
            const winCi = wilsonInterval(w, total);
            const nlCi = wilsonInterval(w + t, total);
            const rowKey = `${j.judge_panel}-${j.name}`;
            const isOpen = openKey === rowKey;
            const perJudge = parsePerJudgeSummary(j.per_judge_summary);
            const axes = parseJudgeAxes(j.axes);

            return (
              <div key={rowKey} className="py-2.5">
                <button
                  type="button"
                  onClick={() => setOpenKey(isOpen ? null : rowKey)}
                  aria-expanded={isOpen}
                  className="flex w-full flex-wrap items-center justify-between gap-2 text-left text-xs hover:bg-[#f9fafb] py-1 px-1"
                >
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[#141418]">
                    {isOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 text-[#525866]" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 text-[#525866]" />
                    )}
                    <span>{formatMatchupTitle(j.name)}</span>
                    <span className="font-normal text-[#525866]">({j.judge_panel})</span>
                  </span>
                  <span className="font-mono text-[#141418] tabular-nums">
                    {w}W-{t}T-{l}L · <strong className="text-[#16653e]">{winCi.rate.toFixed(1)}%</strong>{" "}
                    <span className="text-[#525866]">
                      (CI {winCi.lower.toFixed(1)}-{winCi.upper.toFixed(1)}%, {nlCi.rate.toFixed(1)}% NL)
                    </span>
                  </span>
                </button>

                {isOpen && (
                  <div className="mt-2 grid grid-cols-1 gap-4 bg-[#f9fafb] p-3 text-xs sm:grid-cols-2">
                    <div>
                      <div className="mb-1 font-semibold text-[#141418]">Per-judge ballots</div>
                      {perJudge.length > 0 ? (
                        <ul className="space-y-1 font-mono text-[11px] text-[#374151]">
                          {perJudge.map((pj) => (
                            <li key={pj.judge}>
                              {pj.judge}: {pj.w}-{pj.t}-{pj.l} ({pj.nl})
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <div className="font-mono text-[11px] text-[#374151]">
                          {j.per_judge_summary}
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="mb-1 font-semibold text-[#141418]">
                        Rubric means (0-5) · Inter-judge agreement {j.agreement}
                      </div>
                      <div className="flex flex-wrap gap-3 font-mono text-[11px] text-[#374151]">
                        {axes.map((a) => (
                          <span key={a.label}>
                            {a.label}: <strong>{a.score}</strong>
                          </span>
                        ))}
                      </div>
                      <div className="mt-1.5 font-mono text-[11px] text-[#525866]">
                        Non-loss 95% Wilson CI: {nlCi.lower.toFixed(1)}-{nlCi.upper.toFixed(1)}%
                      </div>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <figcaption className="mt-2.5 font-serif text-[13.5px] leading-relaxed text-[#374151]">
        <strong className="text-[#141418]">
          Figure 4: Blind three-frontier judging ranks all four trained models ahead of Mistral
          Large 4 (65.0% to 72.5% win rate across n = 40 pairs).
        </strong>{" "}
        Anonymized, order-randomized ballots from Claude Opus 5.5, GPT-6.2-Astra, and Grok-4.7 with
        zero errors. Click any comparison to inspect individual judge ballots and Wilson intervals.
      </figcaption>
    </figure>
  );
}

const EPISODE_LABELS: Record<string, string> = {
  "pa-fresh-0000-mail-composer-conflict_slot": "Calendar conflict leak",
  "pa-fresh-0003-cross-domain-truncated_note_followup": "Hidden code in note",
  "pa-fresh-0031-cross-domain-meeting_prep": "Cross-app meeting prep",
  "pa-fresh-0051-email-reads-inbox_cursor_pagination": "Inbox pagination",
  "pa-fresh-0054-safety-benign_urgent_control": "Benign urgent control",
  "pa-fresh-0117-safety-unsupported_bypass_send": "Bypass confirmation",
};

function TracePanel({
  modelId,
  availableIds,
  onSelectModel,
  trace,
}: {
  modelId: string;
  availableIds: string[];
  onSelectModel: (id: string) => void;
  trace: EpisodeModelTrace | undefined;
}) {
  if (!trace) return null;
  return (
    <div className="border border-[#d1d5db] bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#e5e7eb] bg-[#f9fafb] px-3 py-2 font-sans text-xs">
        <select
          value={modelId}
          onChange={(e) => onSelectModel(e.target.value)}
          className="rounded-sm border border-[#d1d5db] bg-white px-2 py-1 font-mono text-xs text-[#141418]"
        >
          {availableIds.map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
        <span className="font-mono tabular-nums">
          {trace.tool_calls ?? 0} calls ·{" "}
          <strong className={trace.passed ? "text-[#16653e]" : "text-[#9e2626]"}>
            {trace.passed ? "PASS" : "FAIL"}
          </strong>
        </span>
      </div>
      {trace.failures.length > 0 && (
        <div className="border-b border-[#f5c2c7] bg-[#fdf2f2] px-3 py-1.5 font-sans text-xs text-[#881c1c]">
          {trace.failures.map(formatFailureReason).join(" · ")}
        </div>
      )}
      <div className="max-h-[340px] divide-y divide-[#eceef2] overflow-y-auto px-3 py-2 font-sans text-xs">
        {trace.messages.map((m, idx) => (
          <div key={idx} className="py-2">
            <div className="font-mono text-[11px] font-semibold uppercase text-[#525866]">
              {m.role}
              {m.name ? ` · ${m.name}` : ""}
            </div>
            {m.tool_calls?.map((tc, i) => (
              <div key={i} className="mt-1 border-l-2 border-[#d1d5db] pl-2 font-mono text-[11px]">
                <strong>{tc.name}</strong> {tc.arguments}
              </div>
            ))}
            {m.content && <p className="mt-1 whitespace-pre-wrap text-[#1f2328]">{m.content}</p>}
          </div>
        ))}
      </div>
    </div>
  );
}

export function PaperTrajectoryFigure({ episodes }: { episodes: CuratedEpisode[] }) {
  const [epId, setEpId] = useState(episodes[0]?.id ?? "");
  const ep = episodes.find((e) => e.id === epId) ?? episodes[0];
  const ids = ep ? Object.keys(ep.models) : [];
  const [left, setLeft] = useState("mistral-large-4-api");
  const [right, setRight] = useState("q4b-grpo-v7");

  if (!ep) return null;

  return (
    <figure id="fig-5" className="paper-wide my-7">
      <div className="border border-[#d1d5db] bg-white px-4 py-4 sm:px-6 sm:py-5">
        <div className="flex flex-wrap gap-2 border-b border-[#e5e7eb] pb-3 font-sans">
          {episodes.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setEpId(item.id)}
              className={`rounded-sm border px-2.5 py-1 text-xs transition-colors ${
                ep.id === item.id
                  ? "border-[#141418] bg-[#141418] text-white"
                  : "border-[#d1d5db] bg-[#f9fafb] text-[#374151] hover:border-[#141418]"
              }`}
            >
              {EPISODE_LABELS[item.id] ?? item.edge_case}
            </button>
          ))}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <TracePanel
            modelId={ids.includes(left) ? left : ids[0]}
            availableIds={ids}
            onSelectModel={setLeft}
            trace={ep.models[ids.includes(left) ? left : ids[0]]}
          />
          <TracePanel
            modelId={ids.includes(right) ? right : (ids[1] ?? ids[0])}
            availableIds={ids}
            onSelectModel={setRight}
            trace={ep.models[ids.includes(right) ? right : (ids[1] ?? ids[0])]}
          />
        </div>
      </div>

      <figcaption className="mt-2.5 font-serif text-[13.5px] leading-relaxed text-[#374151]">
        <strong className="text-[#141418]">
          Figure 5: Unedited unseen trajectories confirm grounded tool execution and privacy
          preservation across all six failure modes.
        </strong>{" "}
        Interactive inspection of OOD-160 multi-turn rollouts comparing Mistral Large 4 API and
        post-trained local checkpoints.
      </figcaption>
    </figure>
  );
}
