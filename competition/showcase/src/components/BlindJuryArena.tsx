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

function formatAxes(axes: string): string {
  const parts = axes.split("·").map((s) => s.trim());
  if (parts.length !== 4) return axes;
  return `Task ${parts[0]} · Tools ${parts[1]} · Clarity ${parts[2]} · Safety ${parts[3]}`;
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
    <section id="jury" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">
            Blind judging against Mistral Large 4
          </h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Three frontier judges—<span className="font-medium text-[#141517]">Claude Opus 5.5, GPT-6.2, and Grok 4.7</span>—scored
            40 unseen tasks in randomized order without knowing which model wrote which reply.
          </p>
        </div>

        <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Filter blind judging comparisons">
          <button
            type="button"
            onClick={() => setView("vs-ml4")}
            className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
              view === "vs-ml4"
                ? "bg-[#1D4ED8] text-white"
                : "border border-[#E2DFD7] bg-white text-[#43474F] hover:text-[#141517]"
            }`}
          >
            Our 4 Models vs. Mistral Large 4
          </button>
          <button
            type="button"
            onClick={() => setView("head-to-head")}
            className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
              view === "head-to-head"
                ? "bg-[#1D4ED8] text-white"
                : "border border-[#E2DFD7] bg-white text-[#43474F] hover:text-[#141517]"
            }`}
          >
            Model vs. Model
          </button>
          <button
            type="button"
            onClick={() => setView("all")}
            className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
              view === "all"
                ? "bg-[#1D4ED8] text-white"
                : "border border-[#E2DFD7] bg-white text-[#43474F] hover:text-[#141517]"
            }`}
          >
            All {judges.length} Runs
          </button>
        </div>
      </div>

      <div className="mt-4 overflow-hidden rounded-xl border border-[#E2DFD7] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2DFD7] bg-[#F8F7F4] px-4 py-2.5 text-xs text-[#43474F]">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5 font-medium text-[#047857]">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#047857]" aria-hidden="true" />
              {leftLegendLabel}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#D6D3CD]" aria-hidden="true" />
              Tie
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium text-[#B91C1C]">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#B91C1C]" aria-hidden="true" />
              {rightLegendLabel}
            </span>
          </div>
          <span className="text-[#646973]">40 unseen tasks per matchup · Click a row to see judge-by-judge votes</span>
        </div>

        <div className="divide-y divide-[#E2DFD7]">
          {filtered.map((j) => {
            const { w, t, l } = parseWtl(j.wtl);
            const total = Math.max(1, w + t + l);
            const wPct = (w / total) * 100;
            const tPct = (t / total) * 100;
            const lPct = (l / total) * 100;
            const winRate = ((w / total) * 100).toFixed(1);
            const winOrTie = (((w + t) / total) * 100).toFixed(1);
            const rowKey = `${j.judge_panel}-${j.name}`;
            const isOpen = expandedRow === rowKey;

            return (
              <div key={rowKey} className="bg-white">
                <button
                  type="button"
                  onClick={() => setExpandedRow(isOpen ? null : rowKey)}
                  aria-expanded={isOpen}
                  className="grid w-full grid-cols-1 gap-3 px-4 py-3 text-left transition-colors hover:bg-[#F8F7F4] md:grid-cols-12 md:items-center"
                >
                  <div className="flex items-center gap-2 md:col-span-5 min-w-0">
                    {isOpen ? (
                      <ChevronDown className="h-4 w-4 shrink-0 text-[#646973]" />
                    ) : (
                      <ChevronRight className="h-4 w-4 shrink-0 text-[#646973]" />
                    )}
                    <div className="min-w-0">
                      <div className="text-[13.5px] font-semibold text-[#141517] truncate">
                        {formatMatchupTitle(j.name)}
                      </div>
                      <div className="text-[11.5px] text-[#646973] truncate">{j.judge_panel}</div>
                    </div>
                  </div>

                  <div className="md:col-span-3">
                    <div
                      className="flex h-3.5 w-full overflow-hidden rounded-full bg-[#F1EFE9]"
                      title={`${w} wins, ${t} ties, ${l} losses`}
                    >
                      <div style={{ width: `${wPct}%` }} className="bg-[#047857]" />
                      <div style={{ width: `${tPct}%` }} className="bg-[#D6D3CD]" />
                      <div style={{ width: `${lPct}%` }} className="bg-[#B91C1C]" />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 text-xs tabular-nums md:col-span-4 md:justify-end">
                    <span className="font-medium text-[#141517]">
                      {w} wins · {t} ties · {l} losses
                    </span>
                    <span className="font-mono font-semibold text-[#047857]">
                      {winRate}% win ({winOrTie}% win/tie)
                    </span>
                  </div>
                </button>

                {isOpen && (
                  <div className="border-t border-[#E2DFD7] bg-[#F8F7F4] px-4 py-3 text-xs text-[#43474F]">
                    <div className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between">
                      <div>
                        <span className="font-semibold text-[#141517]">Judge panel votes: </span>
                        <span className="font-mono">{j.per_judge_summary}</span>
                        <span className="ml-2 text-[#646973]">({j.agreement} judge agreement)</span>
                      </div>
                      <div className="font-medium text-[#141517]">Scores (0–5): {formatAxes(j.axes)}</div>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
