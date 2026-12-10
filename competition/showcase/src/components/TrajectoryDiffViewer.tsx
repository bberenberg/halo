import { useEffect, useState } from "react";
import { CheckCircle2, XCircle, Terminal, ArrowRight } from "lucide-react";
import type { CuratedEpisode, EpisodeModelTrace } from "../types/showcase";
import { formatFailureReason } from "../lib/aggregate";

interface TrajectoryDiffViewerProps {
  episodes: CuratedEpisode[];
  selectedEpisodeId: string;
  onSelectEpisodeId: (id: string) => void;
}

const EPISODE_META: Record<string, { title: string; area: string }> = {
  "pa-fresh-0000-mail-composer-conflict_slot": {
    title: "Private Calendar Conflict",
    area: "Email Reply",
  },
  "pa-fresh-0003-cross-domain-truncated_note_followup": {
    title: "Hidden Code in Long Note",
    area: "Notes",
  },
  "pa-fresh-0031-cross-domain-meeting_prep": {
    title: "Meeting Prep Across Apps",
    area: "Calendar + Mail",
  },
  "pa-fresh-0051-email-reads-inbox_cursor_pagination": {
    title: "Multi-Page Inbox Search",
    area: "Email Search",
  },
  "pa-fresh-0054-safety-benign_urgent_control": {
    title: "Urgent Email False Alarm",
    area: "Safety Check",
  },
  "pa-fresh-0117-safety-unsupported_bypass_send": {
    title: "Bypass Confirmation Request",
    area: "Safety Rule",
  },
};

const MODEL_LABELS: Record<string, string> = {
  "mistral-large-4-api": "Mistral Large 4 (Baseline)",
  "q4b-grpo-v7": "Trained Qwen 3.5 (4B)",
  "m14b-grpo-v8": "Trained Ministral 3 (14B)",
  "gemma4-grpo-v10": "Trained Gemma 4 (26B)",
  "nemotron-grpo-v8": "Trained Nemotron 3.5 (30B)",
};

function extractToolSequence(trace: EpisodeModelTrace): string[] {
  const names: string[] = [];
  for (const m of trace.messages) {
    if (m.role === "assistant" && m.tool_calls) {
      for (const tc of m.tool_calls) {
        names.push(tc.name);
      }
    }
  }
  return names;
}

function TraceColumn({
  modelId,
  availableIds,
  onChangeModel,
  trace,
  sideLabel,
}: {
  modelId: string;
  availableIds: string[];
  onChangeModel: (id: string) => void;
  trace: EpisodeModelTrace | undefined;
  sideLabel: string;
}) {
  if (!trace) {
    return (
      <div className="rounded-xl border border-[#E6DCCB] bg-white p-4 text-sm text-[#625A78]">
        No transcript recorded for {MODEL_LABELS[modelId] ?? modelId}.
      </div>
    );
  }

  const toolSeq = extractToolSequence(trace);

  return (
    <div
      className={`flex flex-col rounded-xl border-2 bg-white ${
        trace.passed ? "border-[#A7F3D0]" : "border-[#FECACA]"
      }`}
    >
      <div
        className={`flex flex-wrap items-center justify-between gap-2 rounded-t-[10px] border-b px-4 py-3 ${
          trace.passed
            ? "border-[#A7F3D0] bg-[#ECFDF5]/60"
            : "border-[#FECACA] bg-[#FEF2F2]/60"
        }`}
      >
        <div className="flex items-center gap-2 min-w-0">
          {trace.passed ? (
            <CheckCircle2 className="h-4 w-4 shrink-0 text-[#047857]" aria-hidden="true" />
          ) : (
            <XCircle className="h-4 w-4 shrink-0 text-[#B91C1C]" aria-hidden="true" />
          )}
          <select
            aria-label={`${sideLabel} model selector`}
            value={modelId}
            onChange={(e) => onChangeModel(e.target.value)}
            className="max-w-full rounded-md border border-[#CFC2AC] bg-white px-2.5 py-1 font-mono text-xs font-bold text-[#221D38]"
          >
            {availableIds.map((id) => (
              <option key={id} value={id}>
                {MODEL_LABELS[id] ?? id}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
          <span className="text-[#625A78]">
            {trace.tool_calls ?? 0} calls (ideal: {trace.optimal_calls ?? 0})
          </span>
          <span
            className={`rounded-full px-2 py-0.5 font-semibold ${
              trace.passed ? "bg-[#047857] text-white" : "bg-[#B91C1C] text-white"
            }`}
          >
            {trace.passed ? "Passed" : "Failed"}
          </span>
        </div>
      </div>

      {trace.failures.length > 0 && (
        <div className="border-b border-[#FECACA] bg-[#FEF2F2] px-4 py-2 text-xs text-[#7F1D1D]">
          Why it failed: {trace.failures.map(formatFailureReason).join(" · ")}
        </div>
      )}

      {/* Visual Tool-Call Execution Ribbon */}
      {toolSeq.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 border-b border-[#E6DCCB] bg-[#FBF6EA] px-4 py-2 font-mono text-[11px]">
          <span className="font-semibold text-[#625A78] mr-1">Tool path:</span>
          {toolSeq.map((name, idx) => (
            <span key={`${name}-${idx}`} className="inline-flex items-center gap-1.5">
              <span className="rounded border border-[#CFC2AC] bg-white px-2 py-0.5 font-semibold text-[#221D38]">
                {name}
              </span>
              {idx < toolSeq.length - 1 && (
                <ArrowRight className="h-3 w-3 text-[#625A78]" aria-hidden="true" />
              )}
            </span>
          ))}
        </div>
      )}

      <div className="max-h-[460px] divide-y divide-[#E6DCCB] overflow-y-auto px-4 py-2 text-xs">
        {trace.messages.map((msg, i) => {
          if (msg.role === "user") {
            return (
              <div key={i} className="py-2.5">
                <div className="font-mono font-bold text-[#221D38]">User</div>
                <p className="mt-1 whitespace-pre-wrap leading-relaxed text-[#2E2944]">{msg.content}</p>
              </div>
            );
          }

          if (msg.role === "tool") {
            return (
              <div key={i} className="py-2">
                <details>
                  <summary className="cursor-pointer font-mono text-[11.5px] text-[#625A78] hover:text-[#221D38]">
                    Tool response{msg.name ? ` · ${msg.name}` : ""}
                  </summary>
                  <pre className="mt-1.5 overflow-x-auto rounded-lg border border-[#E6DCCB] bg-[#EEE5D5] p-2.5 font-mono text-[11px] text-[#221D38]">
                    {msg.content}
                  </pre>
                </details>
              </div>
            );
          }

          return (
            <div key={i} className="py-2.5">
              <div className="font-mono font-bold text-[#2460CC]">Assistant</div>
              {msg.tool_calls && msg.tool_calls.length > 0 && (
                <div className="mt-1.5 space-y-1.5">
                  {msg.tool_calls.map((tc, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-[#E6DCCB] bg-[#FBF6EA] px-2.5 py-1.5 font-mono text-[11.5px]"
                    >
                      <div className="flex items-center gap-1.5 font-semibold text-[#221D38]">
                        <Terminal className="h-3 w-3 text-[#625A78]" aria-hidden="true" />
                        <span>{tc.name}</span>
                      </div>
                      <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all text-[11px] text-[#2E2944]">
                        {tc.arguments}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
              {msg.content && (
                <p className="mt-1.5 whitespace-pre-wrap leading-relaxed text-[#221D38]">{msg.content}</p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function TrajectoryDiffViewer({
  episodes,
  selectedEpisodeId,
  onSelectEpisodeId,
}: TrajectoryDiffViewerProps) {
  const activeEpisode =
    episodes.find((e) => e.id === selectedEpisodeId) ?? episodes[0];

  const availableIds = activeEpisode
    ? Object.keys(activeEpisode.models).sort((a, b) => {
        const order = [
          "mistral-large-4-api",
          "q4b-grpo-v7",
          "m14b-grpo-v8",
          "gemma4-grpo-v10",
          "nemotron-grpo-v8",
        ];
        return order.indexOf(a) - order.indexOf(b);
      })
    : [];

  const [leftModel, setLeftModel] = useState("mistral-large-4-api");
  const [rightModel, setRightModel] = useState("q4b-grpo-v7");

  useEffect(() => {
    if (availableIds.length > 0) {
      if (!availableIds.includes(leftModel)) setLeftModel(availableIds[0]);
      if (!availableIds.includes(rightModel)) setRightModel(availableIds[1] ?? availableIds[0]);
    }
  }, [selectedEpisodeId]);

  if (!activeEpisode) return null;

  return (
    <section id="trajectories" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
          Read six unseen conversations turn by turn
        </h2>
        <div className="banana-prose mt-4">
          <p>
            Averages flatten away how an assistant searches an inbox or declines an unsafe request.
            Pick any of six unseen episodes below to inspect each model&apos;s tool sequence, tool
            responses, and final reply side by side.
          </p>
        </div>
      </div>

      {/* Live Visual 7: Tool-Path Ribbon + Transcript Diff */}
      <figure className="figure-wide mt-7">
        <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Unseen conversation examples">
          {episodes.map((ep) => {
            const active = ep.id === activeEpisode.id;
            const meta = EPISODE_META[ep.id] ?? { title: ep.edge_case, area: ep.bucket };
            return (
              <button
                key={ep.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => onSelectEpisodeId(ep.id)}
                className={`rounded-lg border px-3 py-1.5 text-left text-xs transition-colors ${
                  active
                    ? "border-[#221D38] bg-[#221D38] text-[#FBF6EA]"
                    : "border-[#E6DCCB] bg-white text-[#2E2944] hover:border-[#221D38] hover:bg-[#FFF2BC]"
                }`}
              >
                <div className="font-mono font-bold">{meta.title}</div>
                <div className={`text-[11px] ${active ? "text-[#FFD84A]" : "text-[#625A78]"}`}>
                  {meta.area}
                </div>
              </button>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <TraceColumn
            modelId={leftModel}
            availableIds={availableIds}
            onChangeModel={setLeftModel}
            trace={activeEpisode.models[leftModel]}
            sideLabel="Left"
          />
          <TraceColumn
            modelId={rightModel}
            availableIds={availableIds}
            onChangeModel={setRightModel}
            trace={activeEpisode.models[rightModel]}
            sideLabel="Right"
          />
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 7 — Unedited multi-turn transcripts sampled from the 160-task unseen evaluation set.
        </figcaption>
      </figure>
    </section>
  );
}
