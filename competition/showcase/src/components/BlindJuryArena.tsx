import { useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { JudgeRecord } from "../types/showcase";
import { CHAMPION_RUN_IDS, formatRunName } from "../lib/aggregate";

interface BlindJuryArenaProps {
  judges: JudgeRecord[];
}

type JudgeView = "vs-ml4" | "head-to-head" | "all";

function parseWtl(wtl: string): { w: number; t: number; l: number } {
  const parts = wtl.split("-").map((x) => Number(x.trim()) || 0);
  return { w: parts[0] ?? 0, t: parts[1] ?? 0, l: parts[2] ?? 0 };
}

function parseWinRate(winField: string): number {
  const m = winField.match(/([0-9.]+)%/);
  return m ? Number(m[1]) : 0;
}

function formatMatchupTitle(name: string): string {
  const parts = name.split(" vs ");
  if (parts.length !== 2) return name;
  return `${formatRunName(parts[0])}  vs.  ${formatRunName(parts[1])}`;
}

function parseAxes(axes: string): Array<{ label: string; score: string }> {
  const parts = axes.split("·").map((s) => s.trim());
  const labels = ["Task", "Tools", "Clarity", "Safety"];
  if (parts.length !== 4) return [];
  return labels.map((label, idx) => ({ label, score: parts[idx] }));
}

interface SingleJudgeStat {
  judge: string;
  w: number;
  t: number;
  l: number;
  nl: string;
}

function parsePerJudge(summary: string): SingleJudgeStat[] {
  return summary
    .split("|")
    .map((chunk) => chunk.trim())
    .map((chunk) => {
      const m = chunk.match(/^([^:]+):\s*(\d+)-(\d+)-(\d+)\s*\(([^)]+)\)$/);
      if (!m) return null;
      return {
        judge: m[1].trim(),
        w: Number(m[2]),
        t: Number(m[3]),
        l: Number(m[4]),
        nl: m[5].trim(),
      };
    })
    .filter((x): x is SingleJudgeStat => x !== null);
}

export function BlindJuryArena({ judges }: BlindJuryArenaProps) {
  const [view, setView] = useState<JudgeView>("vs-ml4");
  const [expandedRow, setExpandedRow] = useState<string | null>(null);

  const filtered = useMemo(() => {
    if (view === "vs-ml4") {
      return judges
        .filter((j) => {
          if (!j.is_frontier || !j.name.includes(" vs mistral-large-4-api")) return false;
          const left = j.name.split(" vs ")[0].trim();
          return CHAMPION_RUN_IDS.has(left);
        })
        .sort((a, b) => parseWinRate(b.win) - parseWinRate(a.win));
    }
    if (view === "head-to-head") {
      return judges.filter((j) => j.is_frontier && !j.name.includes(" vs mistral-large-4-api"));
    }
    return judges;
  }, [judges, view]);

  const leftLegendLabel = view === "vs-ml4" ? "Our Model Wins" : "First Model Wins";
  const rightLegendLabel = view === "vs-ml4" ? "Mistral Large 4 Wins" : "Second Model Wins";

  return (
    <section id="jury" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
          Three blind judges preferred every local model over Mistral Large 4
        </h2>

        <div className="banana-prose mt-5 space-y-4">
          <p>
            Automated checks catch bad tool arguments and leaked strings, not clarity or judgment. We
            sampled 40 unseen tasks and handed anonymized conversation pairs in randomized order to
            three frontier judges—Claude Opus 5.5, GPT-6.2, and Grok 4.7.
          </p>
          <p>
            Every one of our four trained models won a clear majority against Mistral Large 4, led by
            Ministral 3 at 72.5% wins (82.5% win or tie) and 2.4 GB Qwen 3.5 at 70.0% wins (85.0%
            win or tie). Each square below is one unseen task; click any row to inspect each
            judge&apos;s ballot.
          </p>
        </div>
      </div>

      {/* Live Visual 6: 40-Episode Waffle Strip Blind Jury Arena */}
      <figure className="figure-wide mt-7">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Filter blind judging comparisons">
            <button
              type="button"
              onClick={() => setView("vs-ml4")}
              className={`rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
                view === "vs-ml4"
                  ? "bg-[#221D38] text-[#FBF6EA]"
                  : "border border-[#E6DCCB] bg-white text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
              }`}
            >
              Our 4 Models vs. Mistral Large 4
            </button>
            <button
              type="button"
              onClick={() => setView("head-to-head")}
              className={`rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
                view === "head-to-head"
                  ? "bg-[#221D38] text-[#FBF6EA]"
                  : "border border-[#E6DCCB] bg-white text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
              }`}
            >
              Model vs. Model
            </button>
            <button
              type="button"
              onClick={() => setView("all")}
              className={`rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
                view === "all"
                  ? "bg-[#221D38] text-[#FBF6EA]"
                  : "border border-[#E6DCCB] bg-white text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
              }`}
            >
              All {judges.length} Runs
            </button>
          </div>
        </div>

        <div className="overflow-hidden rounded-xl border-2 border-[#E6DCCB] bg-white">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E6DCCB] bg-[#FBF6EA] px-4 py-2.5 text-xs text-[#2E2944]">
            <div className="flex flex-wrap items-center gap-4 font-mono">
              <span className="inline-flex items-center gap-1.5 font-semibold text-[#047857]">
                <span className="h-3 w-3 rounded-[2px] bg-[#047857]" aria-hidden="true" />
                {leftLegendLabel}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-3 w-3 rounded-[2px] bg-[#D8CFBE]" aria-hidden="true" />
                Tie
              </span>
              <span className="inline-flex items-center gap-1.5 font-semibold text-[#B91C1C]">
                <span className="h-3 w-3 rounded-[2px] bg-[#B91C1C]" aria-hidden="true" />
                {rightLegendLabel}
              </span>
            </div>
            <span className="font-mono text-[11.5px] text-[#625A78]">
              1 square = 1 unseen episode · Click any matchup for individual judges
            </span>
          </div>

          <div className="divide-y divide-[#E6DCCB]">
            {filtered.map((j) => {
              const { w, t, l } = parseWtl(j.wtl);
              const total = Math.max(1, w + t + l);
              const winRate = ((w / total) * 100).toFixed(1);
              const winOrTie = (((w + t) / total) * 100).toFixed(1);
              const rowKey = `${j.judge_panel}-${j.name}`;
              const isOpen = expandedRow === rowKey;
              const perJudge = parsePerJudge(j.per_judge_summary);
              const axesList = parseAxes(j.axes);

              // Waffle array ordered Wins -> Ties -> Losses (2 rows × 20 when total=40)
              const squares = [
                ...Array.from({ length: w }, () => "w" as const),
                ...Array.from({ length: t }, () => "t" as const),
                ...Array.from({ length: l }, () => "l" as const),
              ];

              return (
                <div key={rowKey} className="bg-white">
                  <button
                    type="button"
                    onClick={() => setExpandedRow(isOpen ? null : rowKey)}
                    aria-expanded={isOpen}
                    className="grid w-full grid-cols-1 gap-3 px-4 py-3.5 text-left transition-colors hover:bg-[#FBF6EA]/60 md:grid-cols-12 md:items-center"
                  >
                    <div className="flex items-center gap-2 md:col-span-5 min-w-0">
                      {isOpen ? (
                        <ChevronDown className="h-4 w-4 shrink-0 text-[#625A78]" />
                      ) : (
                        <ChevronRight className="h-4 w-4 shrink-0 text-[#625A78]" />
                      )}
                      <div className="min-w-0">
                        <div className="font-mono text-[13px] font-bold text-[#221D38] truncate">
                          {formatMatchupTitle(j.name)}
                        </div>
                        <div className="text-[11.5px] text-[#625A78] truncate">{j.judge_panel}</div>
                      </div>
                    </div>

                    {/* 40-Episode Waffle Grid */}
                    <div
                      className="md:col-span-3"
                      title={`${w} wins, ${t} ties, ${l} losses out of ${total}`}
                    >
                      <div
                        className="grid gap-[2px]"
                        style={{ gridTemplateColumns: `repeat(${total >= 20 ? 20 : total}, minmax(0, 1fr))` }}
                      >
                        {squares.map((kind, idx) => (
                          <span
                            key={idx}
                            className={`h-2.5 w-full rounded-[1.5px] ${
                              kind === "w"
                                ? "bg-[#047857]"
                                : kind === "t"
                                  ? "bg-[#D8CFBE]"
                                  : "bg-[#B91C1C]"
                            }`}
                          />
                        ))}
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-3 text-xs tabular-nums md:col-span-4 md:justify-end">
                      <span className="font-medium text-[#221D38]">
                        {w} wins · {t} ties · {l} losses
                      </span>
                      <span className="font-mono font-bold text-[#047857]">
                        {winRate}% win ({winOrTie}% win/tie)
                      </span>
                    </div>
                  </button>

                  {isOpen && (
                    <div className="border-t border-[#E6DCCB] bg-[#FBF6EA] px-4 py-3.5 text-xs text-[#2E2944]">
                      <div className="grid grid-cols-1 gap-3 md:grid-cols-12 md:items-center">
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3 md:col-span-7">
                          {perJudge.length > 0 ? (
                            perJudge.map((pj) => {
                              const tot = Math.max(1, pj.w + pj.t + pj.l);
                              return (
                                <div key={pj.judge} className="rounded-lg border border-[#E6DCCB] bg-white p-2.5">
                                  <div className="flex items-center justify-between font-mono text-[11px] font-bold text-[#221D38]">
                                    <span>{pj.judge}</span>
                                    <span className="text-[#047857]">{pj.nl}</span>
                                  </div>
                                  <div className="mt-1.5 flex h-2 w-full overflow-hidden rounded-full bg-[#F2EAD8]">
                                    <div style={{ width: `${(pj.w / tot) * 100}%` }} className="bg-[#047857]" />
                                    <div style={{ width: `${(pj.t / tot) * 100}%` }} className="bg-[#D8CFBE]" />
                                    <div style={{ width: `${(pj.l / tot) * 100}%` }} className="bg-[#B91C1C]" />
                                  </div>
                                  <div className="mt-1 font-mono text-[10.5px] text-[#625A78] tabular-nums">
                                    {pj.w}W · {pj.t}T · {pj.l}L
                                  </div>
                                </div>
                              );
                            })
                          ) : (
                            <div className="sm:col-span-3 font-mono text-xs text-[#221D38]">
                              {j.per_judge_summary} ({j.agreement} agreement)
                            </div>
                          )}
                        </div>

                        <div className="md:col-span-5">
                          <div className="font-mono text-[11px] font-semibold text-[#625A78] mb-1.5">
                            Rubric averages (0–5) · Agreement {j.agreement}
                          </div>
                          <div className="grid grid-cols-4 gap-1.5">
                            {axesList.map((ax) => (
                              <div
                                key={ax.label}
                                className="rounded-md border border-[#E6DCCB] bg-white px-2 py-1.5 text-center"
                              >
                                <div className="font-mono text-[10px] text-[#625A78]">{ax.label}</div>
                                <div className="font-mono text-xs font-bold text-[#221D38] tabular-nums">
                                  {ax.score}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 6 — Blind three-judge comparisons across 40 unseen tasks per pair. Expand any row to inspect per-judge votes and 0–5 rubric scores.
        </figcaption>
      </figure>
    </section>
  );
}
