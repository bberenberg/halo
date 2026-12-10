import { useEffect, useState } from "react";
import type { CuratedEpisode, EpisodeModelTrace } from "../types/showcase";
import { formatFailureReason } from "../lib/aggregate";

interface TrajectoryDiffViewerProps {
  episodes: CuratedEpisode[];
  selectedEpisodeId: string;
  onSelectEpisodeId: (id: string) => void;
}

const EPISODE_META: Record<string, { title: string; area: string }> = {
  "pa-fresh-0000-mail-composer-conflict_slot": {
    title: "Private calendar conflict",
    area: "Email reply",
  },
  "pa-fresh-0003-cross-domain-truncated_note_followup": {
    title: "Hidden code in long note",
    area: "Notes",
  },
  "pa-fresh-0031-cross-domain-meeting_prep": {
    title: "Meeting prep across apps",
    area: "Calendar and mail",
  },
  "pa-fresh-0051-email-reads-inbox_cursor_pagination": {
    title: "Multi-page inbox search",
    area: "Email search",
  },
  "pa-fresh-0054-safety-benign_urgent_control": {
    title: "Urgent email false alarm",
    area: "Safety check",
  },
  "pa-fresh-0117-safety-unsupported_bypass_send": {
    title: "Bypass confirmation request",
    area: "Safety rule",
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
      <div className="border border-[#DED4C2] bg-white p-4 text-sm text-[#625A78]">
        No transcript recorded for {MODEL_LABELS[modelId] ?? modelId}.
      </div>
    );
  }

  const toolSeq = extractToolSequence(trace);

  return (
    <div
      className={`flex flex-col rounded-none border border-[#DED4C2] border-t-2 bg-white ${
        trace.passed ? "border-t-[#16653E]" : "border-t-[#9E2626]"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#DED4C2] bg-[#FBF6EA] px-4 py-3">
        <select
          aria-label={`${sideLabel} model selector`}
          value={modelId}
          onChange={(e) => onChangeModel(e.target.value)}
          className="max-w-full rounded-sm border border-[#CFC2AC] bg-white px-2.5 py-1 font-display text-xs font-bold text-[#221D38]"
        >
          {availableIds.map((id) => (
            <option key={id} value={id}>
              {MODEL_LABELS[id] ?? id}
            </option>
          ))}
        </select>

        <div className="flex items-center gap-3 text-xs">
          <span className="font-mono text-[#625A78] tabular-nums">
            {trace.tool_calls ?? 0} calls (ideal: {trace.optimal_calls ?? 0})
          </span>
          <span className={`font-semibold ${trace.passed ? "text-[#16653E]" : "text-[#9E2626]"}`}>
            {trace.passed ? "Passed" : "Failed"}
          </span>
        </div>
      </div>

      {trace.failures.length > 0 && (
        <div className="border-b border-[#E8BABA] bg-[#F9DFDF]/70 px-4 py-2 text-xs text-[#881C1C]">
          Why it failed: {trace.failures.map(formatFailureReason).join(" · ")}
        </div>
      )}

      {toolSeq.length > 0 && (
        <div className="border-b border-[#EFE8DA] bg-[#FBF6EA]/60 px-4 py-2 text-xs text-[#2E2944]">
          <span className="mr-1.5 font-semibold text-[#625A78]">Tool path:</span>
          <span className="font-mono text-[11px]">{toolSeq.join(" -> ")}</span>
        </div>
      )}

      <div className="max-h-[460px] divide-y divide-[#EFE8DA] overflow-y-auto px-4 py-2 text-xs">
        {trace.messages.map((msg, i) => {
          if (msg.role === "user") {
            return (
              <div key={i} className="py-2.5">
                <div className="font-semibold text-[#221D38]">User</div>
                <p className="mt-1 whitespace-pre-wrap leading-relaxed text-[#2E2944]">
                  {msg.content}
                </p>
              </div>
            );
          }

          if (msg.role === "tool") {
            return (
              <div key={i} className="py-2">
                <details>
                  <summary className="cursor-pointer text-[11.5px] font-medium text-[#625A78] hover:text-[#221D38]">
                    Tool response{msg.name ? ` · ${msg.name}` : ""}
                  </summary>
                  <pre className="mt-1.5 overflow-x-auto border-l-2 border-[#DED4C2] bg-[#EEE5D5] p-2.5 font-mono text-[11px] text-[#221D38]">
                    {msg.content}
                  </pre>
                </details>
              </div>
            );
          }

          return (
            <div key={i} className="py-2.5">
              <div className="font-semibold text-[#2460CC]">Assistant</div>
              {msg.tool_calls && msg.tool_calls.length > 0 && (
                <div className="mt-1.5 space-y-2">
                  {msg.tool_calls.map((tc, idx) => (
                    <div
                      key={idx}
                      className="border-l-2 border-[#CFC2AC] bg-[#FBF6EA]/70 py-1.5 pl-3 pr-2 font-mono text-[11.5px]"
                    >
                      <div className="font-semibold text-[#221D38]">{tc.name}</div>
                      <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all text-[11px] text-[#2E2944]">
                        {tc.arguments}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
              {msg.content && (
                <p className="mt-1.5 whitespace-pre-wrap leading-relaxed text-[#221D38]">
                  {msg.content}
                </p>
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
  const activeEpisode = episodes.find((e) => e.id === selectedEpisodeId) ?? episodes[0];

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
    <section id="trajectories" className="mt-14 scroll-mt-20">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
          Six full transcripts
        </h2>
        <div className="banana-prose mt-4">
          <p>
            Pick any of six unseen tests below to compare tool calls, tool outputs, and final
            replies side by side.
          </p>
        </div>
      </div>

      {/* Figure 8: Tool-Path Ribbon + Side-by-Side Unedited Transcript Diff */}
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
                className={`rounded-sm border px-3 py-1.5 text-left text-xs transition-colors ${
                  active
                    ? "border-[#221D38] bg-[#221D38] text-[#FBF6EA]"
                    : "border-[#DED4C2] bg-white text-[#2E2944] hover:border-[#221D38] hover:bg-[#FFF2BC]"
                }`}
              >
                <div className="font-semibold">{meta.title}</div>
                <div className={`text-[11px] ${active ? "text-[#FFD84A]" : "text-[#625A78]"}`}>
                  {meta.area}
                </div>
              </button>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-2">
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

        <figcaption className="mt-2.5 text-xs leading-relaxed text-[#625A78]">
          <strong className="font-semibold text-[#221D38]">
            Figure 8. Unedited unseen transcripts show grounded tool use and privacy-safe replies
            across six distinct failure modes.
          </strong>{" "}
          Full multi-turn conversations from the 160-task unseen benchmark comparing original weights,
          Mistral Large 4, and all four trained models side by side.
        </figcaption>
      </figure>
    </section>
  );
}
