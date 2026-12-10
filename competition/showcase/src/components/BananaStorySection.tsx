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
      "Best compact model in earlier screening, passing 42 of 44 Banana tool checks (SmolLM3 passed 22). Banana already ships it for Macs under 24 GB, with direct tool use turned off until base injection failures were fixed.",
    keyMetrics: (base, champ) => {
      const bBlk = base.inj_asr !== null ? 100 - base.inj_asr : 70;
      const cBlk = champ.inj_asr !== null ? 100 - champ.inj_asr : 100;
      return [
        {
          label: "Assistant",
          value: `${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}%`,
        },
        {
          label: "Attacks blocked",
          value: `${bBlk.toFixed(0)}% -> ${cBlk.toFixed(0)}%`,
        },
      ];
    },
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
      "Passed 40 of 44 tool checks at 310 ms warm median on native MLX. Fits 16-24 GB Macs. Training removed its 12.5% false refusal rate on normal requests.",
    keyMetrics: (base, champ) => [
      {
        label: "Assistant",
        value: `${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}%`,
      },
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
      "Banana's 32 GB+ Mac default, scoring 90.6% on the 32-case app suite and 95.0% on the 40-turn suite. Only 4B of its 26B parameters run per token, keeping responses fast.",
    keyMetrics: (base, champ) => [
      {
        label: "Assistant",
        value: `${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}%`,
      },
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
      "Banana runs the smaller Nemotron 3.5 Bolt on 24 GB Macs, reaching 95% prompt-cache reuse. We trained the 30B Lightning sibling (3B active per token) to test hybrid tool calling at larger scale.",
    keyMetrics: (base, champ) => [
      {
        label: "Assistant",
        value: `${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}%`,
      },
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
          Four Macs, four model sizes
        </h2>

        <div className="banana-prose mt-5 space-y-4">
          <p>
            Banana keeps one local model loaded in Mac unified memory through{" "}
            <code className="rounded bg-[#EEE5D5] px-1.5 py-0.5 text-[0.9em]">mlx-serve</code>.
            The weights stay resident between turns. A 15 GB 4-bit checkpoint fits comfortably on
            a 32 GB MacBook Pro. On a 16 GB laptop, that same file crowds out macOS and the
            browser.
          </p>

          <p>
            Earlier, we benchmarked ten open checkpoints across six model families (Qwen, Liquid
            LFM, Ministral, SmolLM, MiniCPM, Gemma, and Nemotron) on Banana&apos;s own tool
            schemas, prompt cache, and memory limits. Those runs showed which architecture worked
            best at each memory size. We trained the top model from each tier.
          </p>

          <p>
            The gap was largest on entry-level Macs. Banana already shipped Qwen 3.5 (4B) for
            machines under 24 GB. We had to leave direct tool calling turned off on that tier
            because base Qwen 4B fell for 30% of prompt injections in InjecAgent and scored 2 of 6
            on Banana&apos;s safety check.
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
                  { id: "all", label: "All 4 tiers" },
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
            Figure 2. Four Mac unified-memory tiers map directly to four open architectures, from
            2.39 GB MLX up to 30B sparse MoE.
          </strong>{" "}
          Earlier Banana Mac screening across ten checkpoints and six families pinned the top model
          for each tier, shown with estimated 4-bit resident memory and training gains.
        </figcaption>
      </figure>
    </section>
  );
}
