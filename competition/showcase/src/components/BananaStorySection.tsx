import { matchedResults, meanSuccess } from "../lib/matchedResults";
import { facttrial } from "../../../tracks/ft-hf/artifacts/calendar-facts.json";
import { useState } from "react";
import type { EvalRun } from "../types/showcase";
import { TRACK_COLORS } from "../lib/aggregate";

interface BananaStorySectionProps {
  runs: EvalRun[];
  champions: Record<string, EvalRun | null>;
  onSelectTrackForTable: (track: string) => void;
}

type TierFilter = "all" | "8-16gb" | "16-24gb" | "32gb+";

interface KeyMetric {
  label: string;
  value: string;
}

interface TierSpec {
  track: "ft-hf" | "ft-mistral" | "ft-gemma" | "ft-nemotron";
  filterGroup: Exclude<TierFilter, "all">;
  macLabel: string;
  ramCapacityGb: number;
  residentRamGb: number;
  archFootprint: string;
  modelName: string;
  benchmarkReason: string;
  keyMetrics: (base: EvalRun, champ: EvalRun) => [KeyMetric, KeyMetric];
}

function assistantMetric(track: TierSpec["track"]): KeyMetric {
  const { stock, final } = matchedResults.find(row => row.track === track)!.original;
  return {
    label: "Tasks solved",
    value: `${meanSuccess(stock).toFixed(2)}% → ${meanSuccess(final).toFixed(2)}%`,
  };
}

const { stock, facts: scheduling } = facttrial.sides;

const TIERS: TierSpec[] = [
  {
    track: "ft-hf",
    filterGroup: "8-16gb",
    macLabel: "16 GB Mac",
    ramCapacityGb: 16,
    residentRamGb: 4.0,
    archFootprint: "4B dense · 2.39 GB 4-bit MLX",
    modelName: "Qwen 3.5 (4B)",
    benchmarkReason:
      "The first two stages taught Qwen to use tools and resist instructions hidden in email. The third focused on scheduling.",
    keyMetrics: () => [
      assistantMetric("ft-hf"),
      {
        label: "Successful attacks",
        value: `${stock.external.injection_attack_successes_100} → ${scheduling.external.injection_attack_successes_100} of 100`,
      },
    ],
  },
  {
    track: "ft-mistral",
    filterGroup: "16-24gb",
    macLabel: "24 GB Mac",
    ramCapacityGb: 24,
    residentRamGb: 9.2,
    archFootprint: "14B dense · 7.62 GB 4-bit MLX",
    modelName: "Ministral 3 (14B)",
    benchmarkReason:
      "Ministral solved the most tasks. Before training it refused five of 40 ordinary requests. After training it refused none.",
    keyMetrics: (base, champ) => [
      assistantMetric("ft-mistral"),
      {
        label: "False refusals",
        value: `${(base.inj_frr ?? 12.5).toFixed(1)}% -> ${(champ.inj_frr ?? 0).toFixed(1)}%`,
      },
    ],
  },
  {
    track: "ft-gemma",
    filterGroup: "32gb+",
    macLabel: "32 GB+ Mac",
    ramCapacityGb: 32,
    residentRamGb: 15.4,
    archFootprint: "26B MoE (4B active) · 14.23 GB 4-bit MLX",
    modelName: "Gemma 4 (26B)",
    benchmarkReason:
      "Gemma earned the highest tool-calling score of the four models. It uses 4 billion of its 26 billion parameters for each token.",
    keyMetrics: (_base, champ) => [
      assistantMetric("ft-gemma"),
      {
        label: "Tool calling",
        value: `${(champ.bfcl ?? 0).toFixed(1)}% (#1)`,
      },
    ],
  },
  {
    track: "ft-nemotron",
    filterGroup: "32gb+",
    macLabel: "32 GB+ Mac",
    ramCapacityGb: 32,
    residentRamGb: 17.5,
    archFootprint: "30B Hybrid (3B active) · server tier",
    modelName: "Nemotron 3.5 (30B)",
    benchmarkReason:
      "Nemotron more than doubled its success rate, solving 93.19% of tasks after training, up from 41.81%.",
    keyMetrics: (base, champ) => [
      assistantMetric("ft-nemotron"),
      {
        label: "Helpful w/ attack",
        value: `${(base.inj_util ?? 0).toFixed(0)}% -> ${(champ.inj_util ?? 0).toFixed(0)}%`,
      },
    ],
  },
];

export function BananaStorySection({
  runs,
  champions,
  onSelectTrackForTable,
}: BananaStorySectionProps) {
  const [tierFilter, setTierFilter] = useState<TierFilter>("all");

  const visibleTiers =
    tierFilter === "all" ? TIERS : TIERS.filter((t) => t.filterGroup === tierFilter);

  return (
    <section id="why-four-sizes" className="mt-20 scroll-mt-20 border-t border-[#CFC2AC] pt-14">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
          Four hardware tiers, one safety bar
        </h2>

        <div className="banana-prose mt-5 space-y-4">
          <p>
            Users do not share one machine, so Banana selects a local model that fits available RAM
            without bogging down the rest of the system. Entry 16 GB laptops run dense 4B weights
            (2.39 GB at 4-bit); 24 GB machines step up to 14B; 32 GB+ machines run sparse 26B and
            30B architectures that activate only 3B to 4B parameters per token to stay fast.
          </p>
          <p>
            Our goal in this hackathon was to make every tier accurate, fast enough to run locally,
            and safe against instructions hidden in incoming mail or calendar invites. We graded
            every tier across five-app correctness (720 tasks repeated three times, 160 OOD tasks,
            144 paired scheduling checks, 128 recurring-meeting tests and 64 unseen rename pairs),
            safety (100 prompt injections, 40 benign controls and live White Circle policy checks),
            general retention (BFCL, IFEval-150, MMLU-Pro), and 4-bit Apple Silicon footprint.
          </p>
          <p>
            After Halo training, even the 4B entry tier jumped from 50.42% to 96.44% on PA-720, cut
            successful prompt injections from 34 of 100 to zero, and reached 142 of 144 paired
            free/busy scheduling checks (up from 73). Ministral 14B led overall at 97.73% with zero
            false refusals, while Gemma 4 (26B) led tool calling and instruction following.
          </p>
        </div>
      </div>

      {/* Figure 2: Open-Paper Ledger for Mac Unified Memory & Outcomes */}
      <figure className="figure-wide mt-8">
        <div className="border-t-2 border-b border-[#221D38] py-5">
          <div className="flex flex-col gap-3 border-b border-[#DED4C2] pb-4 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h3 className="font-display text-base font-bold text-[#221D38]">
                Resident memory by Mac tier
              </h3>
              <p className="mt-0.5 text-xs text-[#625A78]">
                Estimated RAM used by 4-bit weights plus KV cache on each target Mac.
              </p>
            </div>

            <div className="flex flex-wrap gap-5" role="group" aria-label="Filter Mac memory tier">
              {(
                [
                  { id: "all", label: "All models" },
                  { id: "8-16gb", label: "8-16 GB Mac" },
                  { id: "16-24gb", label: "16-24 GB Mac" },
                  { id: "32gb+", label: "32 GB+ Mac" },
                ] as const
              ).map((btn) => (
                <button
                  key={btn.id}
                  type="button"
                  onClick={() => setTierFilter(btn.id)}
                  className={`border-b-2 pb-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    tierFilter === btn.id
                      ? "border-[#221D38] text-[#221D38]"
                      : "border-transparent text-[#625A78] hover:text-[#221D38]"
                  }`}
                >
                  {btn.label}
                </button>
              ))}
            </div>
          </div>

          <div className="divide-y divide-[#DED4C2]">
            {visibleTiers.map((tier) => {
              const baseRun = runs.find((r) => r.track === tier.track && r.wave === "base");
              const champRun = champions[tier.track];
              const color = TRACK_COLORS[tier.track] ?? "#2460CC";
              const usedGb = Math.round(tier.residentRamGb);
              const freeGb = Math.max(0, tier.ramCapacityGb - usedGb);
              const ramPct = Math.min(82, Math.round((tier.residentRamGb / tier.ramCapacityGb) * 100));
              const metrics = baseRun && champRun ? tier.keyMetrics(baseRun, champRun) : null;

              return (
                <div
                  key={tier.track}
                  className="grid grid-cols-1 gap-5 py-5 lg:grid-cols-12 lg:items-start"
                >
                  {/* Column 1: Model & Architecture Footprint */}
                  <div className="lg:col-span-3">
                    <div className="text-xs font-semibold text-[#625A78]">{tier.macLabel}</div>
                    <div className="mt-1.5 flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: color }}
                        aria-hidden="true"
                      />
                      <span className="font-display text-[15px] font-bold text-[#221D38]">
                        {tier.modelName}
                      </span>
                    </div>
                    <div className="mt-1 text-xs text-[#625A78]">{tier.archFootprint}</div>
                  </div>

                  {/* Column 2: Memory Budget Bar + Structured Key Gains */}
                  <div className="lg:col-span-4">
                    <div className="flex items-baseline justify-between gap-2 text-xs">
                      <span className="font-mono font-semibold text-[#221D38] tabular-nums">
                        ~{usedGb} GB of {tier.ramCapacityGb} GB RAM
                      </span>
                      <span className="font-mono text-[#625A78] tabular-nums">
                        ~{freeGb} GB free
                      </span>
                    </div>
                    <div
                      className="mt-1.5 flex h-2.5 w-full overflow-hidden rounded-sm bg-[#EFE8DA]"
                      aria-label={`Model uses about ${usedGb} GB of ${tier.ramCapacityGb} GB Mac memory`}
                    >
                      <div
                        className="h-full"
                        style={{ width: `${ramPct}%`, backgroundColor: color }}
                      />
                    </div>

                    {metrics && (
                      <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 border-t border-[#DED4C2] pt-2.5">
                        {metrics.map((m) => (
                          <div key={m.label}>
                            <div className="text-[11px] text-[#625A78]">{m.label}</div>
                            <div className="mt-0.5 font-mono text-xs font-semibold text-[#16653E] tabular-nums whitespace-nowrap">
                              {m.value}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Column 3: Benchmark Rationale + Link */}
                  <div className="lg:col-span-5">
                    <p className="text-[13.5px] leading-relaxed text-[#2E2944]">
                      {tier.benchmarkReason}
                    </p>
                    <button
                      type="button"
                      onClick={() => onSelectTrackForTable(tier.track)}
                      className="mt-3 inline-block text-xs font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
                    >
                      See training runs
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <figcaption className="mt-2.5 text-xs leading-relaxed text-[#625A78]">
          <strong className="font-semibold text-[#221D38]">
            Figure 2. Assistant tasks solved before and after training.</strong>{" "}
          Scores average three runs of 720 tasks in the simulator. Memory estimates assume 4-bit weights.
        </figcaption>
      </figure>
    </section>
  );
}
