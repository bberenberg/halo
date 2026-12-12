import { useEffect, useState } from "react";
import type { EvalRun, ShowcaseData } from "./types/showcase";
import { PostIntro } from "./components/PostIntro";
import { MatchedResults } from "./components/MatchedResults";
import { CalendarStudy } from "./components/CalendarStudy";
import { TopNav } from "./components/TopNav";
import { HeroChampions } from "./components/HeroChampions";
import { DemoVideoBand } from "./components/DemoVideoBand";
import { BananaStorySection } from "./components/BananaStorySection";
import { FailureVsFixScene } from "./components/FailureVsFixScene";
import { LeaderboardExplorer } from "./components/LeaderboardExplorer";
import { ProgressionCharts } from "./components/ProgressionCharts";
import { BlindJuryArena } from "./components/BlindJuryArena";
import { TrajectoryDiffViewer } from "./components/TrajectoryDiffViewer";
import { MethodAndPlatforms } from "./components/MethodAndPlatforms";

export function App() {
  const [data, setData] = useState<ShowcaseData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trackFilter, setTrackFilter] = useState("all");
  const [selectedEpisodeId, setSelectedEpisodeId] = useState(
    "pa-fresh-0000-mail-composer-conflict_slot"
  );

  useEffect(() => {
    let cancelled = false;
    fetch("./showcase_data.json", { cache: "no-store" })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading showcase_data.json`);
        return res.json() as Promise<ShowcaseData>;
      })
      .then((json) => {
        if (!cancelled) {
          setData(json);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load benchmark dataset");
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!data || !window.location.hash) return;
    const id = window.location.hash.slice(1);
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "instant" as ScrollBehavior });
    }
  }, [data]);

  if (error) {
    return (
      <div className="mx-auto max-w-2xl px-4 py-16">
        <div className="border border-[#E8BABA] bg-[#F9DFDF] p-6 text-sm text-[#881C1C]">
          <h1 className="font-display text-base font-bold">Unable to load benchmark data</h1>
          <p className="mt-2">{error}. Verify showcase_data.json is served beside index.html.</p>
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="min-h-screen bg-[#FBF6EA]">
        <div className="h-16 border-b border-[#DED4C2]" />
        <main className="mx-auto max-w-[1180px] px-4 py-12 sm:px-6 lg:px-8">
          <div className="prose-col">
            <div className="h-10 w-5/6 animate-pulse rounded bg-[#EEE5D5]" />
            <div className="mt-4 h-5 w-2/3 animate-pulse rounded bg-[#EEE5D5]" />
          </div>
          <div className="mt-10 h-80 animate-pulse border-y border-[#DED4C2] bg-white" />
        </main>
      </div>
    );
  }

  const championList: EvalRun[] = [
    data.champions["ft-hf"],
    data.champions["ft-mistral"],
    data.champions["ft-gemma"],
    data.champions["ft-nemotron"],
  ].filter((x): x is EvalRun => Boolean(x));

  const conflictEpisode = data.curated_ood_diffs.find(
    (e) => e.id === "pa-fresh-0000-mail-composer-conflict_slot"
  );

  const handleSelectTrackForTable = (track: string) => {
    setTrackFilter(track);
    document.getElementById("leaderboard")?.scrollIntoView({ behavior: "auto" });
  };

  const handleInspectEpisode = (episodeId: string) => {
    setSelectedEpisodeId(episodeId);
    document.getElementById("trajectories")?.scrollIntoView({ behavior: "auto" });
  };

  return (
    <div id="top" className="min-h-screen bg-[#FBF6EA] text-[#221D38]">
      <TopNav />

      <main className="mx-auto max-w-[1180px] px-4 sm:px-6 lg:px-8">
        <article>
          <PostIntro />
          <MatchedResults />
          <CalendarStudy />
          <div className="prose-col post-bridge">
            <p>
              Better scheduling came with a cost. The new Qwen model slipped from 118 to 112
              on 150 instruction-following tasks. We kept the original checkpoint for scoring.
            </p>
            <a href="./paper/#when-should-the-assistant-name-the-weekday">Read the training study</a>
          </div>

          <DemoVideoBand />

          <HeroChampions
            champions={championList}
            runs={data.runs}
            referenceApi={data.reference_api}
            weights={data.aggregate_spec.weights}
            asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
            onSelectTrackForTable={handleSelectTrackForTable}
          />

          <BananaStorySection
            runs={data.runs}
            champions={data.champions}
            onSelectTrackForTable={handleSelectTrackForTable}
          />

          <FailureVsFixScene
            episode={conflictEpisode}
            onInspectAllEpisodes={handleInspectEpisode}
          />

          <LeaderboardExplorer
            runs={data.runs}
            tracks={data.tracks}
            referenceApi={data.reference_api}
            weights={data.aggregate_spec.weights}
            asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
            trackFilter={trackFilter}
            onChangeTrackFilter={setTrackFilter}
          />

          <ProgressionCharts
            progressions={data.progressions}
            referenceApi={data.reference_api}
            weights={data.aggregate_spec.weights}
            asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
          />

          <BlindJuryArena judges={data.judges} />

          <TrajectoryDiffViewer
            episodes={data.curated_ood_diffs}
            selectedEpisodeId={selectedEpisodeId}
            onSelectEpisodeId={setSelectedEpisodeId}
          />

          <MethodAndPlatforms />
        </article>
      </main>
    </div>
  );
}

export default App;
