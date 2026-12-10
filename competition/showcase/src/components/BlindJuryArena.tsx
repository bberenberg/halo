import { useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { JudgeRecord } from "../types/showcase";

interface BlindJuryArenaProps {
  judges: JudgeRecord[];
}

type JudgeView = "vs-ml4" | "head-to-head" | "all";

function parseWtl(wtl: string): { w: number; t: number; l: number } {
  const parts = wtl.split("-").map((x) => Number(x.trim()) || 0);
  return { w: parts[0] ?? 0, t: parts[1] ?? 0, l: parts[2] ?? 0 };
}

export function BlindJuryArena({ judges }: BlindJuryArenaProps) {
  const [view, setView] = useState<JudgeView>("vs-ml4");
  const [expandedRow, setExpandedRow] = useState<string | null>(null);

  const filtered = useMemo(() => {
    if (view === "vs-ml4") {
      return judges.filter((j) => j.is_frontier && j.name.includes("vs mistral-large-4-api"));
    }
    if (view === "head-to-head") {
      return judges.filter((j) => j.is_frontier && !j.name.includes("vs mistral-large-4-api"));
    }
    return judges;
  }, [judges, view]);

  return (
    <section id="jury" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">
            Blind evaluation by three frontier judges
          </h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Each comparison pairs 40 stratified unseen OOD trajectories in randomized order before{" "}
            <span className="font-medium text-[#141517]">Claude Opus 5.5, GPT-6.2-Astra, and Grok-4.7</span> with
            zero judge errors and no model labels shown.
          </p>
        </div>

        <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Filter blind judge comparisons">
          <button
            type="button"
            onClick={() => setView("vs-ml4")}
            className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
              view === "vs-ml4"
                ? "bg-[#1D4ED8] text-white"
                : "border border-[#E2DFD7] bg-white text-[#43474F] hover:text-[#141517]"
            }`}
          >
            vs. Mistral Large 4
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
            Track Head-to-Head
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
          <div className="flex items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#047857]" aria-hidden="true" /> Model B Win
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#D6D3CD]" aria-hidden="true" /> Tie
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#B91C1C]" aria-hidden="true" /> Model A Win
            </span>
          </div>
          <span className="text-[#646973]">Axes: Task · Tool · Naturalness · Safety (0–5)</span>
        </div>

        <div className="divide-y divide-[#E2DFD7]">
          {filtered.map((j) => {
            const { w, t, l } = parseWtl(j.wtl);
            const total = Math.max(1, w + t + l);
            const wPct = (w / total) * 100;
            const tPct = (t / total) * 100;
            const lPct = (l / total) * 100;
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
                  <div className="flex items-center gap-2 md:col-span-4 min-w-0">
                    {isOpen ? (
                      <ChevronDown className="h-4 w-4 shrink-0 text-[#646973]" />
                    ) : (
                      <ChevronRight className="h-4 w-4 shrink-0 text-[#646973]" />
                    )}
                    <div className="min-w-0">
                      <div className="font-mono text-[13px] font-semibold text-[#141517] truncate">{j.name}</div>
                      <div className="text-[11.5px] text-[#646973] truncate">{j.judge_panel}</div>
                    </div>
                  </div>

                  <div className="md:col-span-4">
                    <div className="flex h-3 w-full overflow-hidden rounded-full bg-[#F1EFE9]" title={`W-T-L: ${j.wtl}`}>
                      <div style={{ width: `${wPct}%` }} className="bg-[#047857]" />
                      <div style={{ width: `${tPct}%` }} className="bg-[#D6D3CD]" />
                      <div style={{ width: `${lPct}%` }} className="bg-[#B91C1C]" />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 text-xs tabular-nums md:col-span-4 md:justify-end">
                    <span className="font-mono font-semibold text-[#141517]">{j.wtl}</span>
                    <span className="font-mono font-medium text-[#047857]">{j.win}</span>
                    <span className="text-[#646973]">{j.agreement} agree</span>
                  </div>
                </button>

                {isOpen && (
                  <div className="border-t border-[#E2DFD7] bg-[#F8F7F4] px-4 py-3 text-xs text-[#43474F]">
                    <div className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between">
                      <div>
                        <span className="font-semibold text-[#141517]">Per-judge breakdown: </span>
                        <span className="font-mono">{j.per_judge_summary}</span>
                      </div>
                      <div className="font-mono text-[#141517]">Axes: {j.axes}</div>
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
