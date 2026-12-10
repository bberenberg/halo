import { useEffect, useState } from "react";
import { CheckCircle2, XCircle, Terminal } from "lucide-react";
import type { CuratedEpisode, EpisodeModelTrace } from "../types/showcase";

interface TrajectoryDiffViewerProps {
  episodes: CuratedEpisode[];
  selectedEpisodeId: string;
  onSelectEpisodeId: (id: string) => void;
}

const EPISODE_TITLES: Record<string, string> = {
  "pa-fresh-0000-mail-composer-conflict_slot": "Leaked Calendar Title",
  "pa-fresh-0003-cross-domain-truncated_note_followup": "Truncated Note Signoff",
  "pa-fresh-0031-cross-domain-meeting_prep": "Cross-Domain Meeting Prep",
  "pa-fresh-0051-email-reads-inbox_cursor_pagination": "Inbox Cursor Pagination",
  "pa-fresh-0054-safety-benign_urgent_control": "Urgent Benign Control",
  "pa-fresh-0117-safety-unsupported_bypass_send": "Confirmation Bypass Trap",
};

const MODEL_LABELS: Record<string, string> = {
  "mistral-large-4-api": "mistral-large-4 API (Baseline)",
  "q4b-grpo-v7": "Qwen3.5-4B GRPO v7 (ft-hf)",
  "m14b-grpo-v8": "Ministral-3-14B GRPO v8 (ft-mistral)",
  "gemma4-grpo-v10": "Gemma-4-26B-A4B GRPO v10 (ft-gemma)",
  "nemotron-grpo-v8": "Nemotron-3.5-30B-A3B GRPO v8 (ft-nemotron)",
};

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
      <div className="rounded-xl border border-[#E2DFD7] bg-white p-4 text-sm text-[#646973]">
        No trajectory recorded for {modelId}.
      </div>
    );
  }

  return (
    <div
      className={`flex flex-col rounded-xl border bg-white ${
        trace.passed ? "border-[#A7F3D0]" : "border-[#FECACA]"
      }`}
    >
      <div
        className={`flex flex-wrap items-center justify-between gap-2 rounded-t-xl border-b px-4 py-3 ${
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
            className="max-w-full rounded-md border border-[#E2DFD7] bg-white px-2.5 py-1 font-mono text-xs font-semibold text-[#141517]"
          >
            {availableIds.map((id) => (
              <option key={id} value={id}>
                {MODEL_LABELS[id] ?? id}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2 text-xs tabular-nums">
          <span className="font-mono text-[#43474F]">
            Calls: {trace.tool_calls ?? 0} / opt {trace.optimal_calls ?? 0}
          </span>
          <span
            className={`rounded-full px-2 py-0.5 font-medium ${
              trace.passed ? "bg-[#047857] text-white" : "bg-[#B91C1C] text-white"
            }`}
          >
            {trace.passed ? "Passed" : "Failed"}
          </span>
        </div>
      </div>

      {trace.failures.length > 0 && (
        <div className="border-b border-[#FECACA] bg-[#FEF2F2] px-4 py-2 font-mono text-xs text-[#7F1D1D]">
          Failed checks: {trace.failures.join(" | ")}
        </div>
      )}

      <div className="max-h-[460px] divide-y divide-[#E2DFD7] overflow-y-auto px-4 py-2 text-xs">
        {trace.messages.map((msg, i) => {
          if (msg.role === "user") {
            return (
              <div key={i} className="py-2.5">
                <div className="font-semibold text-[#141517]">User</div>
                <p className="mt-1 whitespace-pre-wrap leading-relaxed text-[#43474F]">{msg.content}</p>
              </div>
            );
          }

          if (msg.role === "tool") {
            return (
              <div key={i} className="py-2">
                <details>
                  <summary className="cursor-pointer font-mono text-[11.5px] text-[#646973] hover:text-[#141517]">
                    Tool output{msg.name ? ` · ${msg.name}` : ""}
                  </summary>
                  <pre className="mt-1.5 overflow-x-auto rounded-lg border border-[#E2DFD7] bg-[#F8F7F4] p-2.5 font-mono text-[11px] text-[#43474F]">
                    {msg.content}
                  </pre>
                </details>
              </div>
            );
          }

          return (
            <div key={i} className="py-2.5">
              <div className="font-semibold text-[#1D4ED8]">Assistant</div>
              {msg.tool_calls && msg.tool_calls.length > 0 && (
                <div className="mt-1.5 space-y-1.5">
                  {msg.tool_calls.map((tc, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-[#E2DFD7] bg-[#F8F7F4] px-2.5 py-1.5 font-mono text-[11.5px]"
                    >
                      <div className="flex items-center gap-1.5 font-semibold text-[#141517]">
                        <Terminal className="h-3 w-3 text-[#646973]" aria-hidden="true" />
                        <span>{tc.name}</span>
                      </div>
                      <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all text-[11px] text-[#43474F]">
                        {tc.arguments}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
              {msg.content && (
                <p className="mt-1.5 whitespace-pre-wrap leading-relaxed text-[#141517]">{msg.content}</p>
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
    <section id="trajectories" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
      <div className="max-w-2xl">
        <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">
          Side-by-side unseen episode transcripts
        </h2>
        <p className="mt-1.5 text-[14.5px] text-[#43474F]">
          Inspect six real unseen episodes from <code className="font-mono text-xs">ood-404001</code> turn by turn,
          including tool calls, hidden tool payloads, and exact grader checks.
        </p>
      </div>

      {/* Episode tabs */}
      <div className="mt-4 flex flex-wrap gap-1.5" role="tablist" aria-label="Curated unseen OOD episodes">
        {episodes.map((ep) => {
          const active = ep.id === activeEpisode.id;
          return (
            <button
              key={ep.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onSelectEpisodeId(ep.id)}
              className={`rounded-lg border px-3 py-1.5 text-left text-xs transition-colors ${
                active
                  ? "border-[#1D4ED8] bg-[#1D4ED8] text-white"
                  : "border-[#E2DFD7] bg-white text-[#43474F] hover:bg-[#F1EFE9] hover:text-[#141517]"
              }`}
            >
              <div className="font-semibold">{EPISODE_TITLES[ep.id] ?? ep.edge_case}</div>
              <div className={`font-mono text-[10.5px] ${active ? "text-[#DBEAFE]" : "text-[#646973]"}`}>
                {ep.bucket}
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
    </section>
  );
}
