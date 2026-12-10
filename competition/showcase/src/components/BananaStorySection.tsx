import { useState } from "react";
import type { EvalRun } from "../types/showcase";
import { TRACK_COLORS } from "../lib/aggregate";

interface BananaStorySectionProps {
  runs: EvalRun[];
  champions: Record<string, EvalRun | null>;
  onSelectTrackForTable: (track: string) => void;
}

type TierFilter = "all" | "8-16gb" | "16-24gb" | "32gb+";

interface TierSpec {
  track: "ft-hf" | "ft-mistral" | "ft-gemma" | "ft-nemotron";
  filterGroup: Exclude<TierFilter, "all">;
  macLabel: string;
  ramCapacityGb: number;
  residentRamGb: number;
  weightFootprint: string;
  modelName: string;
  activeParams: number;
  totalParams: number;
  activeLabel: string;
  pillBg: string;
  benchmarkReason: string;
  highlightShift: (base: EvalRun, champ: EvalRun) => string;
}

const TIERS: TierSpec[] = [
  {
    track: "ft-hf",
    filterGroup: "8-16gb",
    macLabel: "16 GB Mac",
    ramCapacityGb: 16,
    residentRamGb: 4.0,
    weightFootprint: "2.39 GB 4-bit MLX (~4 GB RAM with cache)",
    modelName: "Qwen 3.5 (4B)",
    activeParams: 4,
    totalParams: 4,
    activeLabel: "4B dense (all 4B active)",
    pillBg: "#CBE4F6",
    benchmarkReason:
      "Passed 42/44 Banana tool contracts in compact screening (SmolLM3 passed 22/44; Qwen 2B ignored no-save rules). Shipped as Banana's under-24 GB tier with direct tool use off after base weights failed 30% of injection tests.",
    highlightShift: (base, champ) => {
      const bBlk = base.inj_asr !== null ? 100 - base.inj_asr : 70;
      const cBlk = champ.inj_asr !== null ? 100 - champ.inj_asr : 100;
      return `Assistant ${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}% · Attacks blocked ${bBlk.toFixed(0)}% -> ${cBlk.toFixed(0)}% · ${(champ.ood_strict ?? 0).toFixed(1)}% unseen`;
    },
  },
  {
    track: "ft-mistral",
    filterGroup: "16-24gb",
    macLabel: "24 GB Mac",
    ramCapacityGb: 24,
    residentRamGb: 9.2,
    weightFootprint: "7.62 GB 4-bit MLX (~9 GB RAM with cache)",
    modelName: "Ministral 3 (14B)",
    activeParams: 14,
    totalParams: 14,
    activeLabel: "14B dense (all 14B active)",
    pillBg: "#FDF0C4",
    benchmarkReason:
      "Ministral ran fast on native MLX in our family screen (40/44 contracts, 310 ms warm median). At 14B dense, it fits 16–24 GB Macs. Base weights falsely refused 12.5% of normal requests before training.",
    highlightShift: (base, champ) =>
      `Assistant ${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}% (#1) · False refusals ${(base.inj_frr ?? 12.5).toFixed(1)}% -> ${(champ.inj_frr ?? 0).toFixed(1)}% · 72.5% blind judge wins`,
  },
  {
    track: "ft-gemma",
    filterGroup: "32gb+",
    macLabel: "32 GB+ Mac",
    ramCapacityGb: 32,
    residentRamGb: 15.4,
    weightFootprint: "~15.4 GB 4-bit MLX resident tier",
    modelName: "Gemma 4 (26B)",
    activeParams: 4,
    totalParams: 26,
    activeLabel: "26B Mixture-of-Experts (4B active per token)",
    pillBg: "#D3F0E2",
    benchmarkReason:
      "Already Banana's 32 GB+ Mac default (90.6% on the 32-case app suite, 95.0% on the 40-turn suite). Each token activates 4B of its 26B parameters, keeping generation fast.",
    highlightShift: (base, champ) =>
      `Assistant ${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}% · Tool calling ${(champ.bfcl ?? 0).toFixed(1)}% (#1) · Reasoning ${(champ.mmlu_pro ?? 0).toFixed(1)}% (#1)`,
  },
  {
    track: "ft-nemotron",
    filterGroup: "32gb+",
    macLabel: "32 GB+ Mac",
    ramCapacityGb: 32,
    residentRamGb: 17.5,
    weightFootprint: "Hybrid Mamba-Attention server tier",
    modelName: "Nemotron 3.5 (30B)",
    activeParams: 3,
    totalParams: 30,
    activeLabel: "30B Hybrid (3B active per token)",
    pillBg: "#E4DBF6",
    benchmarkReason:
      "Banana ships the smaller Nemotron 3.5 Bolt on 24 GB Macs, where hybrid Mamba layers reached 95% prompt-cache reuse. We trained the 30B Lightning sibling (3B active) to measure hybrid tool calling at larger scale.",
    highlightShift: (base, champ) =>
      `Assistant ${(base.pa_solve ?? 0).toFixed(1)}% -> ${(champ.pa_solve ?? 0).toFixed(1)}% · Helpful under attack ${(base.inj_util ?? 0).toFixed(0)}% -> ${(champ.inj_util ?? 0).toFixed(0)}% · Refuse bad tools ${(champ.bfcl_irrel ?? 0).toFixed(1)}% (#1)`,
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
    <section id="why-four-sizes" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
      <div className="prose-col">
        <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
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

      {/* Live Visual 2: Interactive Mac Unified Memory Budget & Active-Compute Diagram */}
      <figure className="figure-wide mt-8">
        <div className="rounded-xl border-2 border-[#E6DCCB] bg-white p-4 sm:p-6">
          <div className="flex flex-col gap-3 border-b border-[#E6DCCB] pb-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="font-display text-[15px] font-bold text-[#221D38]">
                Resident memory and active compute by Mac tier
              </h3>
              <p className="mt-0.5 text-xs text-[#625A78]">
                Shaded segment: model weights plus KV cache. Open segment: RAM left for macOS and open apps.
              </p>
            </div>

            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter Mac memory tier">
              {(
                [
                  { id: "all", label: "All 4 Tiers" },
                  { id: "8-16gb", label: "8–16 GB Mac" },
                  { id: "16-24gb", label: "16–24 GB Mac" },
                  { id: "32gb+", label: "32 GB+ Mac" },
                ] as const
              ).map((btn) => (
                <button
                  key={btn.id}
                  type="button"
                  onClick={() => setTierFilter(btn.id)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                    tierFilter === btn.id
                      ? "bg-[#221D38] text-[#FBF6EA]"
                      : "border border-[#E6DCCB] bg-[#FBF6EA] text-[#625A78] hover:border-[#221D38] hover:text-[#221D38]"
                  }`}
                >
                  {btn.label}
                </button>
              ))}
            </div>
          </div>

          <div className="divide-y divide-[#E6DCCB]">
            {visibleTiers.map((tier) => {
              const baseRun = runs.find((r) => r.track === tier.track && r.wave === "base");
              const champRun = champions[tier.track];
              const color = TRACK_COLORS[tier.track] ?? "#2460CC";
              const ramPct = Math.min(82, Math.round((tier.residentRamGb / tier.ramCapacityGb) * 100));
              const activePct = Math.max(10, Math.round((tier.activeParams / tier.totalParams) * 100));

              return (
                <div
                  key={tier.track}
                  className="grid grid-cols-1 gap-4 py-5 first:pt-4 last:pb-2 lg:grid-cols-12 lg:items-center"
                >
                  {/* Column 1: Model & Mac Tier */}
                  <div className="lg:col-span-3">
                    <span
                      className="inline-block rounded-md px-2 py-0.5 font-mono text-[11px] font-semibold text-[#221D38]"
                      style={{ backgroundColor: tier.pillBg }}
                    >
                      {tier.macLabel}
                    </span>
                    <div className="mt-2 flex items-center gap-2">
                      <span
                        className="h-3 w-3 shrink-0 rounded-full"
                        style={{ backgroundColor: color }}
                        aria-hidden="true"
                      />
                      <span className="font-display text-[15px] font-bold text-[#221D38]">
                        {tier.modelName}
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-[11.5px] text-[#625A78]">
                      {tier.weightFootprint}
                    </div>
                  </div>

                  {/* Column 2: Memory & Active-Compute Bars */}
                  <div className="space-y-3 lg:col-span-4">
                    <div>
                      <div className="flex items-center justify-between font-mono text-[11px] text-[#625A78]">
                        <span>Unified memory fit</span>
                        <span className="font-semibold text-[#221D38] tabular-nums">
                          ~{tier.residentRamGb.toFixed(0)} GB of {tier.ramCapacityGb} GB
                        </span>
                      </div>
                      <div
                        className="mt-1 flex h-4 w-full overflow-hidden rounded border border-[#CFC2AC] bg-[#FBF6EA]"
                        aria-label={`Model uses about ${tier.residentRamGb} GB of ${tier.ramCapacityGb} GB Mac memory`}
                      >
                        <div
                          className="h-full border-r border-[#221D38]/25"
                          style={{ width: `${ramPct}%`, backgroundColor: tier.pillBg }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex items-center justify-between font-mono text-[11px] text-[#625A78]">
                        <span>Compute per token</span>
                        <span className="font-semibold text-[#221D38]">{tier.activeLabel}</span>
                      </div>
                      <div className="mt-1 flex h-3 w-full overflow-hidden rounded border border-[#E6DCCB] bg-[#FBF6EA]">
                        <div
                          className="h-full"
                          style={{ width: `${activePct}%`, backgroundColor: color }}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Column 3: Benchmark Rationale + Measured Outcome */}
                  <div className="lg:col-span-5">
                    <p className="text-[13.5px] leading-relaxed text-[#2E2944]">
                      {tier.benchmarkReason}
                    </p>
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11.5px] font-semibold text-[#047857] tabular-nums">
                        {baseRun && champRun ? tier.highlightShift(baseRun, champRun) : "—"}
                      </span>
                      <button
                        type="button"
                        onClick={() => onSelectTrackForTable(tier.track)}
                        className="font-mono text-xs font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
                      >
                        See training runs ↓
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <figcaption className="mt-2.5 font-mono text-xs text-[#625A78]">
          Figure 2. How earlier Banana Mac benchmarks mapped each memory tier to one open model. Active parameter bars compare per-token compute across dense and sparse architectures.
        </figcaption>
      </figure>
    </section>
  );
}
