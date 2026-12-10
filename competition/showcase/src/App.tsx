import { useEffect, useState } from "react";
import type { AggregateWeights, EvalRun, ShowcaseData } from "./types/showcase";
import { DEFAULT_WEIGHTS } from "./lib/aggregate";
import { TopNav } from "./components/TopNav";
import { HeroChampions } from "./components/HeroChampions";
import { FailureVsFixScene } from "./components/FailureVsFixScene";
import { LeaderboardExplorer } from "./components/LeaderboardExplorer";
import { ProgressionCharts } from "./components/ProgressionCharts";
import { BlindJuryArena } from "./components/BlindJuryArena";
import { TrajectoryDiffViewer } from "./components/TrajectoryDiffViewer";
import { MethodAndPlatforms } from "./components/MethodAndPlatforms";

export function App() {
  const [data, setData] = useState<ShowcaseData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [weights, setWeights] = useState<AggregateWeights>({ ...DEFAULT_WEIGHTS });
  const [gemmaStrict160, setGemmaStrict160] = useState(false);
  const [trackFilter, setTrackFilter] = useState("all");
  const [weightsOpen, setWeightsOpen] = useState(false);
  const [selectedEpisodeId, setSelectedEpisodeId] = useState("pa-fresh-0000-mail-composer-conflict_slot");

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
          setWeights({ ...json.aggregate_spec.weights });
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load showcase dataset");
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
        <div className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] p-6 text-sm text-[#7F1D1D]">
          <h1 className="text-base font-semibold">Unable to load benchmark data</h1>
          <p className="mt-2">{error}. Verify showcase_data.json is served beside index.html.</p>
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="min-h-screen bg-[#F8F7F4]">
        <div className="h-14 border-b border-[#E2DFD7]" />
        <main className="mx-auto max-w-[1320px] px-4 py-10 sm:px-6 lg:px-8">
          <div className="h-9 w-3/4 max-w-xl animate-pulse rounded-lg bg-[#E8E5DD]" />
          <div className="mt-4 h-5 w-2/3 max-w-lg animate-pulse rounded bg-[#E8E5DD]" />
          <div className="mt-8 grid grid-cols-1 gap-4 md:grid-cols-4">
            {[0, 1, 2, 3].map((n) => (
              <div key={n} className="h-56 animate-pulse rounded-xl border border-[#E2DFD7] bg-white" />
            ))}
          </div>
        </main>
      </div>
    );
  }

  const championList: EvalRun[] = [
    data.champions["ft-gemma"],
    data.champions["ft-mistral"],
    data.champions["ft-hf"],
    data.champions["ft-nemotron"],
  ].filter((x): x is EvalRun => Boolean(x));

  const conflictEpisode = data.curated_ood_diffs.find(
    (e) => e.id === "pa-fresh-0000-mail-composer-conflict_slot",
  );

  const handleSelectTrackForTable = (track: string) => {
    setTrackFilter(track);
    document.getElementById("leaderboard")?.scrollIntoView({ behavior: "smooth" });
  };

  const handleOpenWeights = () => {
    setWeightsOpen(true);
    document.getElementById("leaderboard")?.scrollIntoView({ behavior: "smooth" });
  };

  const handleInspectEpisode = (episodeId: string) => {
    setSelectedEpisodeId(episodeId);
    document.getElementById("trajectories")?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="min-h-screen bg-[#F8F7F4] text-[#141517]">
      <TopNav teamLead={data.team_lead} />

      <main className="mx-auto max-w-[1320px] px-4 sm:px-6 lg:px-8">
        <HeroChampions
          champions={championList}
          runs={data.runs}
          referenceApi={data.reference_api}
          weights={weights}
          asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
          gemmaStrict160={gemmaStrict160}
          onToggleGemmaStrict160={setGemmaStrict160}
          onSelectTrackForTable={handleSelectTrackForTable}
          onOpenWeightExplorer={handleOpenWeights}
        />

        <FailureVsFixScene
          episode={conflictEpisode}
          onInspectAllEpisodes={handleInspectEpisode}
        />

        <LeaderboardExplorer
          runs={data.runs}
          tracks={data.tracks}
          referenceApi={data.reference_api}
          weights={weights}
          asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
          gemmaStrict160={gemmaStrict160}
          trackFilter={trackFilter}
          weightsOpen={weightsOpen}
          onChangeTrackFilter={setTrackFilter}
          onChangeWeights={setWeights}
          onToggleWeightsOpen={() => setWeightsOpen((v) => !v)}
        />

        <ProgressionCharts
          progressions={data.progressions}
          referenceApi={data.reference_api}
          weights={weights}
          asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
          gemmaStrict160={gemmaStrict160}
        />

        <BlindJuryArena judges={data.judges} />

        <TrajectoryDiffViewer
          episodes={data.curated_ood_diffs}
          selectedEpisodeId={selectedEpisodeId}
          onSelectEpisodeId={setSelectedEpisodeId}
        />

        <MethodAndPlatforms />
      </main>
    </div>
  );
}

export default App;
