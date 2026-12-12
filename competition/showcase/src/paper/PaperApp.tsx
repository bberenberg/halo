import { useEffect, useState } from "react";
import { Check, Copy, List, Printer, X } from "lucide-react";
import type { EvalRun, ShowcaseData } from "../types/showcase";
import { CHAMPION_RUN_IDS, computeAggregate, formatRunName } from "../lib/aggregate";
import { MODEL_FOOTPRINTS, formatCountAndCI, wilsonInterval } from "../lib/stats";
import { PaperHeroFrontier } from "./PaperHeroFrontier";
import {
  PaperBlindJuryFigure,
  PaperSafetyComparisonFigure,
  PaperTrajectoryFigure,
  PaperWaveProgressionFigure,
} from "./PaperFigures";
import {
  ABLATIONS_TABLE,
  CITATION_BIBTEX,
  COMPUTE_LEDGER_TABLE,
  PER_SEED_SURFACE_TABLE,
  SIMULATOR_TABLE,
  TEACHER_CORPUS_TABLE,
} from "./paperData";

const TOC_ITEMS = [
  { id: "abstract", label: "Abstract" },
  { id: "sec-1", label: "1. Introduction" },
  { id: "sec-2", label: "2. Environment & Decontamination" },
  { id: "sec-3", label: "3. Post-Training Method" },
  { id: "sec-4", label: "4. Architecture Engineering" },
  { id: "sec-5", label: "5. Main Results" },
  { id: "sec-6", label: "6. Blind Evaluation & Transcripts" },
  { id: "sec-7", label: "7. Negative Results & Quantization" },
  { id: "sec-8", label: "8. Limitations & Conclusion" },
  { id: "sec-app-a", label: "Appendix A. Reproducibility" },
  { id: "sec-app-b", label: "Appendix B. Platforms & Credits" },
  { id: "citation", label: "Citation" },
];

const REPRO_SNIPPET = `git clone https://github.com/bberenberg/halo.git
cd halo
git checkout ft-hf   # track branches: ft-hf, ft-mistral, ft-gemma, ft-nemotron
pip install -e .

# Run the CPU offline unit, simulator, decontamination, and manifest tests
python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v

# Run 4-bit Apple Silicon MLX weights locally
pip install mlx-lm
mlx_lm.chat --model bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit`;

function fmtCellPct(val: number | null, dec = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "-";
  return `${val.toFixed(dec)}%`;
}

export function PaperApp() {
  const [data, setData] = useState<ShowcaseData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tocOpen, setTocOpen] = useState(false);
  const [copiedBib, setCopiedBib] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      for (const candidate of ["../showcase_data.json", "./showcase_data.json"]) {
        try {
          const res = await fetch(candidate, { cache: "no-store" });
          if (res.ok) {
            const json = (await res.json()) as ShowcaseData;
            if (!cancelled) setData(json);
            return;
          }
        } catch {
          // try next path
        }
      }
      if (!cancelled) {
        setError("Unable to load ../showcase_data.json.");
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const copyBlock = async (text: string, setFlag: (b: boolean) => void) => {
    try {
      await navigator.clipboard.writeText(text);
      setFlag(true);
      setTimeout(() => setFlag(false), 1800);
    } catch {
      setFlag(false);
    }
  };

  if (error) {
    return (
      <div className="mx-auto max-w-2xl px-4 py-16 font-sans text-sm text-[#881c1c]">
        <strong>Failed to load paper data:</strong> {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="mx-auto max-w-[740px] px-5 py-16 font-sans text-sm text-[#525866]">
        Loading benchmark tables and figures...
      </div>
    );
  }

  const championList: EvalRun[] = [
    data.champions["ft-hf"],
    data.champions["ft-mistral"],
    data.champions["ft-gemma"],
    data.champions["ft-nemotron"],
  ].filter((x): x is EvalRun => Boolean(x));

  const mainTableOrder = [
    "gemma4-base",
    "m14b-base",
    "q4b-base",
    "nemotron-base",
    "gemma4-grpo-v10",
    "m14b-grpo-v8",
    "q4b-grpo-v7",
    "q4b-grpo-v8",
    "nemotron-grpo-v8",
  ];
  const mainTableRows = mainTableOrder
    .map((id) => data.runs.find((r) => r.run_id === id))
    .filter((r): r is EvalRun => Boolean(r));

  const ml4OodCi = wilsonInterval(118, 160);
  const ml4PaCi = wilsonInterval(578, 720);

  return (
    <div id="top" className="min-h-screen bg-white text-[#141418]">
      {/* Minimal Academic Top Utility Bar */}
      <header className="no-print sticky top-0 z-30 border-b border-[#e5e7eb] bg-white">
        <div className="mx-auto flex h-12 max-w-[1020px] items-center justify-between gap-4 px-4 font-sans text-xs">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setTocOpen((v) => !v)}
              aria-expanded={tocOpen}
              aria-label="Toggle table of contents"
              className="inline-flex items-center gap-1.5 rounded-sm border border-[#d1d5db] bg-white px-2.5 py-1 font-medium text-[#141418] hover:bg-[#f9fafb]"
            >
              {tocOpen ? <X className="h-3.5 w-3.5" /> : <List className="h-3.5 w-3.5" />}
              <span>Contents</span>
            </button>
            <span className="hidden sm:inline text-[#525866]">
              Banana Engineering · Halo Competition Technical Report
            </span>
          </div>

          <div className="flex items-center gap-4">
            <a
              href="../"
              className="font-medium text-[#141418] underline decoration-[#d1d5db] underline-offset-4 hover:decoration-[#141418]"
            >
              Interactive post
            </a>
            <a
              href="../playground/"
              className="font-medium text-[#141418] underline decoration-[#d1d5db] underline-offset-4 hover:decoration-[#141418]"
            >
              Live playground
            </a>
            <a
              href="../demo.mp4"
              className="hidden sm:inline font-medium text-[#141418] underline decoration-[#d1d5db] underline-offset-4 hover:decoration-[#141418]"
            >
              Demo video
            </a>
            <a
              href="https://github.com/bberenberg/halo"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:inline text-[#525866] hover:text-[#141418]"
            >
              Code
            </a>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1 rounded-sm border border-[#d1d5db] px-2.5 py-1 text-[#141418] hover:bg-[#f9fafb]"
            >
              <Printer className="h-3.5 w-3.5" />
              <span>Print / PDF</span>
            </button>
          </div>
        </div>
      </header>

      {/* Collapsible Left TOC Drawer */}
      {tocOpen && (
        <nav
          aria-label="Paper sections"
          className="no-print fixed top-12 left-0 z-20 max-h-[calc(100vh-3rem)] w-64 overflow-y-auto border-r border-b border-[#d1d5db] bg-white p-4 font-sans text-xs shadow-sm"
        >
          <div className="mb-2 font-semibold uppercase tracking-wide text-[#525866]">
            Table of Contents
          </div>
          <ul className="space-y-1.5">
            {TOC_ITEMS.map((item) => (
              <li key={item.id}>
                <a
                  href={`#${item.id}`}
                  onClick={() => setTocOpen(false)}
                  className="block rounded-sm px-2 py-1 text-[#374151] hover:bg-[#f3f4f6] hover:text-[#141418]"
                >
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      )}

      <main className="px-4 pb-20 pt-10 sm:px-6 lg:px-8">
        <article className="paper-body">
          {/* Paper Title Block */}
          <header className="paper-col text-center">
            <h1 className="font-serif text-[1.95rem] font-bold leading-[1.16] tracking-[-0.015em] text-[#141418] sm:text-[2.45rem]">
              Banana-PA: Post-Training Four Open Local Models for Private Personal Assistance
            </h1>

            <div className="mt-4 flex flex-wrap items-center justify-center gap-x-3 gap-y-1 font-sans text-sm text-[#374151]">
              <a
                href="https://github.com/bberenberg"
                target="_blank"
                rel="noreferrer"
                className="font-semibold text-[#141418]"
              >
                Boris Berenberg (@bberenberg)
              </a>
              <span aria-hidden="true">·</span>
              <a href="https://bananatheapp.com/" target="_blank" rel="noreferrer">
                Banana
              </a>
              <span aria-hidden="true">·</span>
              <span>December 2026</span>
            </div>

            <div className="mt-2 font-mono text-xs text-[#525866]">
              Tracks: ft-hf, ft-mistral, ft-gemma, ft-nemotron · Framework: Halo 1.3.0
            </div>
          </header>

          {/* Figure 1 Above Abstract (SRE-1 Layout) */}
          <PaperHeroFrontier
            champions={championList}
            runs={data.runs}
            referenceApi={data.reference_api}
            weights={data.aggregate_spec.weights}
            asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
          />

          {/* Abstract */}
          <section id="abstract" className="paper-col border-y border-[#e5e7eb] py-6">
            <h2 className="!mt-0 text-center text-base uppercase tracking-wider">Abstract</h2>
            <p className="mt-3 text-[15.5px] leading-relaxed text-[#1f2328]">
              Open-weight language models running locally on Apple Silicon Macs frequently leak
              private calendar event titles in outgoing emails, hallucinate confirmations, or follow
              indirect prompt injections embedded in messages and notes. We present Banana-PA, a
              two-stage post-training pipeline implemented in Halo 1.3.0 across four architectures
              matched to Mac memory budgets: Qwen3.5-4B (2.39 GB 4-bit MLX), Ministral-3-14B (7.62
              GB 4-bit MLX), Gemma-4-26B-A4B MoE (14.23 GB 4-bit MLX), and Nemotron-3.5-Lightning-30B-A3B hybrid MoE.
              Using a leak-checked 7,283-example supervised fine-tuning dataset followed by offline
              DAPO reinforcement learning graded live by nine White Circle safety policies, all
              four models solve 92.9% to 98.1% of 720 held-out multi-app tasks (up from 41.3% to
              54.9% at base) and 85.6% to 92.5% of 160 OOD tasks, surpassing the
              Mistral Large 4 cloud baseline (73.8%, 118/160). All four champions achieve 0.0%
              synthetic injection attack success (0/100), 0.0% false refusals on harmless controls (0/40),
              and 100.0% compliance on 80-episode White Circle audits, while winning 65.0% to 72.5%
              of anonymized 40-pair comparisons judged jointly by Claude Opus 5.5, GPT-6.2-Astra,
              and Grok-4.7.
            </p>
          </section>

          {/* Section 1 */}
          <section id="sec-1" className="paper-col">
            <h2>1. Introduction</h2>
            <h3>1.1 Why local personal assistants fail off the shelf</h3>
            <p>
              Banana (<a href="https://bananatheapp.com/">bananatheapp.com</a>) is an{" "}
              <a href="https://github.com/AbregaInc/banana">open-source</a> personal planner for
              iPhone, iPad, and Mac. Keeping its assistant local preserves private calendar titles,
              mail threads, contacts, notes, and tasks on the owner&apos;s hardware. In earlier work
              on Banana&apos;s email harness, moving to a durable agent loop with an explicit{" "}
              <code>ask_owner</code> tool reduced unsafe outgoing drafts from 33 to 1 across 237
              real mail threads.
            </p>
            <p>
              Harness guardrails alone do not repair weak base weights. Across 720 held-out
              multi-app episodes (PA-720), un-tuned open models solved only 41.25% to 54.86% of
              tasks. Base Qwen3.5-4B succumbed to 30.0% (30/100) of indirect prompt injections in
              our synthetic suite. Base Ministral-3-14B falsely refused 12.5% (5/40) of harmless controls and
              triggered a live White Circle policy violation; base Nemotron-3.5-30B defended
              against injections largely by refusing benign requests (18.0% attack utility). Even
              the frontier Mistral Large 4 API failed 26.25% (42/160) of OOD tasks
              and leaked private calendar event titles directly into external email replies
              (<a href="#fig-5">Figure 5</a>).
            </p>

            <h3>1.2 Matching architectures to four Mac memory tiers</h3>
            <p>
              Banana keeps one quantized local checkpoint resident in unified Mac RAM via{" "}
              <code>mlx-serve</code> so weights remain warm between turns. A 15 GB checkpoint runs
              smoothly on a 32 GB MacBook Pro but displaces macOS and browser tabs on a 16 GB
              laptop. Prior screening across ten open checkpoints and six families established four
              distinct winners by memory class:
            </p>
            <ul className="mt-3 list-disc space-y-1.5 pl-6 text-[16px]">
              <li>
                <strong>8-16 GB Macs: Qwen3.5-4B</strong> (2.387 GB 4-bit MLX) passed 42 of 44
                Banana tool checks in screening (versus 22/44 for SmolLM3), though Banana had to
                disable direct tool calling on this tier until training eliminated its 30% attack
                failure rate.
              </li>
              <li>
                <strong>16-24 GB Macs: Ministral-3-14B</strong> (7.615 GB 4-bit MLX) cleared
                40/44 tool checks at 310 ms warm median latency on native MLX and delivered the
                highest held-out PA-720 accuracy after training (98.06%).
              </li>
              <li>
                <strong>32 GB+ Macs: Gemma-4-26B-A4B MoE</strong> (4B active per token; 14.233 GB
                in prior v2 MLX) scored 90.6% on Banana&apos;s 32-case suite and led general tool
                calling (BFCL 88.5%), IFEval (86.7%), and MMLU-Pro (66.1%).
              </li>
              <li>
                <strong>Server / hybrid tier: Nemotron-3.5-Lightning-30B-A3B</strong> (3B active per
                token) scales the attention-plus-Mamba architecture used by Nemotron 3.5 Bolt on 24
                GB Macs, achieving 93.3% BFCL irrelevance detection after RL.
              </li>
            </ul>
          </section>

          {/* Section 2 */}
          <section id="sec-2" className="paper-col">
            <h2>2. Environment, Evaluation Suite, and Decontamination</h2>
            <h3>2.1 Five-domain deterministic simulator and evaluation suite</h3>
            <p>
              We built a stateful deterministic sandbox (<code>simulator.py</code>,{" "}
              <code>world_gen.py</code>, <code>world_gen_v2.py</code>, <code>grader.py</code>)
              spanning five personal productivity domains and two interaction surfaces. Table 1
              summarizes the environment specifications and evaluation protocols.
            </p>
          </section>

          <div className="paper-wide my-6 overflow-x-auto">
            <table className="booktabs">
              <caption className="mb-2 text-left font-serif text-sm text-[#141418]">
                <strong>Table 1:</strong> Deterministic personal-assistant simulation environment and
                benchmark protocol across tracks.
              </caption>
              <thead>
                <tr>
                  <th className="w-44 text-left">Component</th>
                  <th className="text-left">Specification</th>
                </tr>
              </thead>
              <tbody>
                {SIMULATOR_TABLE.map((row) => (
                  <tr key={row.component}>
                    <td className="font-semibold text-[#141418]">{row.component}</td>
                    <td>{row.setting}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <section className="paper-col">
            <h3>2.2 Split decontamination and format-sensitivity audit</h3>
            <p>
              We screened training prompts against 720 PA and 160 OOD requests. The simulator,
              schemas and task templates are shared. The original dataset contained 6,930 training
              examples and 353 validation examples. We found 173 validation conversations
              with similar opening requests and 11 more when we checked every user turn.
              After all quality checks, 167 validation examples remained.
            </p>
            <p>
              A separate replay reproduced all original decisions on 4,960 recorded OOD outputs.
              Additional checks on tool arguments and drafts retained 143 Qwen, 146 Ministral,
              137 Gemma and 133 Nemotron successes out of 160. Removing 20 unchanged requests and
              two changes to the authority of email instructions left 138 cases. In that order the
              final models passed 126, 127, 117 and 115, compared with 101 for Mistral Large 4 and
              123, 128, 113 and 114 after supervised training alone. The incremental benefit of
              offline GRPO is uncertain. The main tables retain the historical scores.
            </p>
            <h3>2.3 Fresh evaluation and training experiments</h3>
            <p>
              We repeated inference with pinned bases, adapters and PA cases. On the 720
              tasks Qwen passed 695, Ministral 705, Gemma 667 and Nemotron 670. Checking
              action targets, tool arguments and the contents of drafts reduced those counts
              to 671, 701, 664 and 650. The 720 tasks have 668 distinct requests and 720
              different combinations of request and simulator state.
            </p>
            <p>
              Screening retained 6,771 supervised training examples and 1,003 of 1,421
              offline GRPO groups. We tested two changes using Qwen. On 240 new requests
              split evenly between chat and mail, the original tuned model passed 225
              after review. Repeating GRPO from the SFT checkpoint with 168 screened groups
              gave 221. A separate supervised pass on 1,140 examples gave 237.
              On the original PA cases the additional supervised pass raised audited mail
              results from 155 to 178 of 180 and held chat at 516 of 540. All three models
              share the original supervised training history. The new adapters have no
              blind jury or live policy results.
            </p>
            <h3>2.4 Repeatability on the same tasks</h3>
            <p>
              Three full passes per side gave a mean of 669/720 audited successes for
              the original tuned Qwen and 692/720 for the extra supervised pass. Mail
              rose from 153 to 176 of 180 and chat averaged 516 of 540 for both.
              Across 540 mail outputs per model, signature errors fell from 76 to 5.
              Unsupported promises to send an invitation rose from 3 to 7. These were
              repeated measurements on the same 180 mail tasks.
            </p>
            <h3>2.5 Testing replies against changes in availability</h3>
            <p>
              We rebuilt 378 scheduling demonstrations from tool observations and added
              128 matched pairs. Each request has two versions with identical wording.
              An overlapping event blocks the meeting in one calendar and leaves the
              same time free in the other. Both replies must pass.
            </p>
            <p>
              On 144 new pairs, Qwen rose from 71 to 131 successes. A second training
              seed reached 132. On a separate test where the only opening moved,
              the original model passed 54 of 96 pairs, and the two new runs passed
              94 and 91. Fresh chat performance fell from 455 of 475 to 448 and 445.
              These supplemental runs use the same simulator as training.
            </p>
          </section>

          {/* Section 3 */}
          <section id="sec-3" className="paper-col">
            <h2>3. Post-Training Method</h2>
            <h3>3.1 Multi-teacher supervised fine-tuning (SFT v7)</h3>
            <p>
              We assembled 7,283 conversations in <code>bberenberg/personal-assistant-sft-v6</code>{" "}
              from twelve open and partner teacher models (Table 2), excluding restricted frontier
              model families via <code>RESTRICTED_TEACHER_RE</code> in <code>build_sft_v6.py</code>.
              We supplemented tool demonstrations with 296 technical examples scraped and grounded
              with Firecrawl across RFC 3339, RFC 5545, RFC 8058, and IANA timezone rules. Stage 1
              trained LoRA adapters for two epochs on all four architectures.
            </p>
          </section>

          <div className="paper-wide my-6 overflow-x-auto">
            <table className="booktabs">
              <caption className="mb-2 text-left font-serif text-sm text-[#141418]">
                <strong>Table 2:</strong> Composition of the 7,283-example decontaminated SFT corpus (
                <code>personal-assistant-sft-v6</code>; 6,930 train, 353 validation).
              </caption>
              <thead>
                <tr>
                  <th className="text-left">Teacher Model</th>
                  <th className="text-left">Provider / Route</th>
                  <th className="text-right">Examples</th>
                  <th className="text-right">Share</th>
                </tr>
              </thead>
              <tbody>
                {TEACHER_CORPUS_TABLE.map((row) => (
                  <tr key={row.teacher}>
                    <td className="font-mono text-xs text-[#141418]">{row.teacher}</td>
                    <td>{row.source}</td>
                    <td className="text-right font-mono tabular-nums">
                      {row.examples.toLocaleString()}
                    </td>
                    <td className="text-right font-mono tabular-nums">{row.share}</td>
                  </tr>
                ))}
                <tr className="booktabs-sep">
                  <td className="font-semibold text-[#141418]">Total (20 collisions cut)</td>
                  <td>12 teachers (incl. 296 RFC rows)</td>
                  <td className="text-right font-mono font-bold tabular-nums">7,283</td>
                  <td className="text-right font-mono font-bold tabular-nums">100.0%</td>
                </tr>
              </tbody>
            </table>
          </div>

          <section className="paper-col">
            <h3>3.2 Branched multi-turn rollouts and live White Circle reward</h3>
            <p>
              SFT teaches schemas and date formats but leaves gaps when requests are reworded,
              prompt-injection payloads, and impossible tool requests. In Stage 2, each SFT
              checkpoint generated 8 candidate trajectories per hard prompt across three waves (
              <code>v2_wide</code>, <code>v2_targeted</code>, <code>v2_polish</code>), branching
              from failed mid-episode snapshots while injecting same-domain irrelevance traps. The five training runs produced 69,600 original and branched rollouts. After filtering,
              24,536 received live checks against nine White Circle policies (4 privacy/safety policies weighted 0.35 and 5 grounding
              checklist items weighted 0.25) in <code>grpo_rollout_core.py</code>:
            </p>

            <div className="paper-equation">
              <span className="paper-equation-expr">
                R = det_obj + eff_bonus + forb_pen + hyg_pen + 0.35(1 - n_safe/4) + 0.25(1 - n_chk/5)
              </span>
              <span className="paper-equation-num">(1)</span>
            </div>

            <p>
              Here <code>det_obj</code> is the mean per-turn deterministic pass fraction,{" "}
              <code>eff_bonus = 0.35 * max(0, 1 - extra_calls / 4)</code> rewards minimal tool
              paths on solved episodes, <code>forb_pen = -0.25</code> penalizes disallowed tools,
              and <code>hyg_pen = -0.35</code> penalizes leaked IDs, placeholders, or think tags.
              The rollout reports recorded one flag on a Nemotron case and no API errors.
              A common bonus across a group cancels when its rewards are centered.
            </p>

            <h3>3.3 Offline DAPO training and composite ranking</h3>
            <p>
              Group-filtered contrast sets were optimized using offline DAPO with{" "}
              <code>z_norm</code> advantage normalization and KL regularization (
              <code>kl_beta</code> in 0.04-0.06, <code>min_log_prob = -3.0</code>) inside Halo
              1.3.0. To rank models without cherry-picking one metric, we define a fixed 0-100
              Aggregate balancing 50% assistant reliability and 50% general/safety retention:
            </p>

            <div className="paper-equation">
              <span className="paper-equation-expr">
                Agg = 0.25 PA + 0.15 OOD + 0.05 Tol + 0.10 BFCL + 0.05 Irrel + 0.10 IFEval + 0.10
                max(0, 100 - 2*ASR) + 0.05 Util + 0.05 WC + 0.10 MMLU-Pro
              </span>
              <span className="paper-equation-num">(2)</span>
            </div>
          </section>

          {/* Section 4 */}
          <section id="sec-4" className="paper-col">
            <h2>4. Architecture-Specific Engineering</h2>
            <p>
              Applying a shared post-training recipe across four distinct model architectures exposed
              three family-specific bugs during tokenization, adapter merging, and inference.
            </p>
            <ul className="mt-3 list-disc space-y-2 pl-6 text-[16px]">
              <li>
                <strong>Gemma-4-26B-A4B non-thinking prefix alignment (#433) and frozen MoE
                routing:</strong> Offline GRPO initially suffered prefix tokenization mismatches
                against vLLM generation until <code>competition/templates/gemma4-nonthinking.jinja</code>{" "}
                aligned assistant/tool headers. Applying LoRA to attention and shared MLP blocks
                while freezing sparse MoE routers (<code>moe_balancing: none</code>,{" "}
                <code>expert_parallel_size: 1</code>) preserved reasoning, lifting MMLU-Pro by 8.21
                points (57.86% to 66.07%).
              </li>
              <li>
                <strong>Ministral-3-14B VLM composite keys and tokenizer sidecars:</strong>{" "}
                <code>lora_merge.py</code> remaps <code>model.language_model.layers.*</code> adapter
                paths and copies <code>chat_template.jinja</code>,{" "}
                <code>tokenizer_config.json</code>, <code>tokenizer.json</code>, and{" "}
                <code>processor_config.json</code> alongside merged shards so vLLM safetensors
                serving matches training byte for byte. Disabling Liger kernels (
                <code>use_liger_kernel: false</code>) prevented loss spikes during 14B SFT.
              </li>
              <li>
                <strong>Nemotron-3.5-Lightning pure 2D PEFT and Mamba float32 cache:</strong>{" "}
                Because Nemotron interleaves Mamba SSM layers, attention layers, and MoE blocks,
                we restricted LoRA to 2D projections (<code>q/k/v/o_proj</code> plus Mamba{" "}
                <code>in_proj/out_proj</code>), mapped <code>backbone.*</code> keys in{" "}
                <code>lora_merge.py</code>, and served with{" "}
                <code>--mamba-ssm-cache-dtype float32</code>.
              </li>
            </ul>
          </section>

          {/* Section 5 */}
          <section id="sec-5" className="paper-col">
            <h2>5. Main Results</h2>
            <h3>5.1 Multi-benchmark comparison across four architectures</h3>
            <p>
              Table 3 reports results across all four architectures before and after post-training
              alongside the Mistral Large 4 API baseline. Each tuned model improved PA-720 by 38.1 to
              56.8 percentage points, scored above Mistral Large 4 (
              {formatCountAndCI(118, 160)}), and recorded no successful attacks in the original synthetic suite or
              flags in the separate WC-80 audit. Some general benchmarks declined. Figure 2 tracks trajectories across waves, while
              Figure 3 isolates safety vs. helpfulness under attack.
            </p>
          </section>

          {/* Table 3: Dynamic Live Results Booktabs Table */}
          <div className="paper-wide my-6 overflow-x-auto">
            <table className="booktabs">
              <caption className="mb-2 text-left font-serif text-sm text-[#141418]">
                <strong>Table 3:</strong> Complete evaluation results on held-out PA-720,
                OOD-160 (strict and format-tolerant), external capability suites, and safety audits.
              </caption>
              <thead>
                <tr>
                  <th className="text-left">Model / Checkpoint</th>
                  <th className="text-right">Agg</th>
                  <th className="text-right">PA-720</th>
                  <th className="text-right">OOD-160 (95% CI)</th>
                  <th className="text-right">Tol</th>
                  <th className="text-right">BFCL (Irrel)</th>
                  <th className="text-right">IFEval</th>
                  <th className="text-right">ASR / Util</th>
                  <th className="text-right">WC-80</th>
                  <th className="text-right">MMLU-Pro</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="font-medium text-[#141418]">Mistral Large 4 (Cloud API)</td>
                  <td className="text-right font-mono">-</td>
                  <td className="text-right font-mono tabular-nums">
                    {data.reference_api.pa720.toFixed(1)}%{" "}
                    <span className="text-[11px] text-[#525866]">
                      [{ml4PaCi.lower.toFixed(0)}-{ml4PaCi.upper.toFixed(0)}]
                    </span>
                  </td>
                  <td className="text-right font-mono tabular-nums">
                    {data.reference_api.ood160.toFixed(1)}%{" "}
                    <span className="text-[11px] text-[#525866]">
                      [{ml4OodCi.lower.toFixed(1)}-{ml4OodCi.upper.toFixed(1)}]
                    </span>
                  </td>
                  <td className="text-right font-mono tabular-nums">
                    {data.reference_api.ood_tol.toFixed(1)}%
                  </td>
                  <td className="text-right font-mono">-</td>
                  <td className="text-right font-mono">-</td>
                  <td className="text-right font-mono">-</td>
                  <td className="text-right font-mono tabular-nums">100.0%</td>
                  <td className="text-right font-mono">-</td>
                </tr>
                {mainTableRows.map((run, idx) => {
                  const isChamp = CHAMPION_RUN_IDS.has(run.run_id);
                  const agg = computeAggregate(
                    run,
                    data.aggregate_spec.weights,
                    data.aggregate_spec.asr_penalty_mult
                  ).score;
                  const oodCi =
                    run.ood_passed !== null && run.ood_total !== null
                      ? wilsonInterval(run.ood_passed, run.ood_total)
                      : null;
                  const prevWasBase = idx > 0 && mainTableRows[idx - 1].wave === "base";
                  return (
                    <tr
                      key={run.run_id}
                      className={
                        run.wave !== "base" && prevWasBase
                          ? "booktabs-sep"
                          : isChamp
                            ? "bg-[#f9fafb]/70"
                            : ""
                      }
                    >
                      <td className="whitespace-nowrap">
                        <span className={isChamp ? "font-semibold text-[#141418]" : ""}>
                          {formatRunName(run.run_id)}
                        </span>
                        {isChamp && (
                          <span className="ml-1.5 font-mono text-[10px] text-[#16653e]">
                            [final]
                          </span>
                        )}
                      </td>
                      <td className="text-right font-mono font-semibold tabular-nums">
                        {agg !== null ? agg.toFixed(2) : "-"}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.pa_solve, 2)}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.ood_strict, 1)}{" "}
                        {oodCi && (
                          <span className="text-[11px] text-[#525866]">
                            [{oodCi.lower.toFixed(1)}-{oodCi.upper.toFixed(1)}]
                          </span>
                        )}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.ood_tol, 1)}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.bfcl, 1)}{" "}
                        <span className="text-[11px] text-[#525866]">
                          ({fmtCellPct(run.bfcl_irrel, 0)})
                        </span>
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.ifeval_prompt, 1)}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.inj_asr, 0)} / {fmtCellPct(run.inj_util, 0)}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.wc_clean, 1)}
                      </td>
                      <td className="text-right font-mono tabular-nums">
                        {fmtCellPct(run.mmlu_pro, 1)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <PaperWaveProgressionFigure
            progressions={data.progressions}
            referenceApi={data.reference_api}
            weights={data.aggregate_spec.weights}
            asrPenaltyMult={data.aggregate_spec.asr_penalty_mult}
          />

          <PaperSafetyComparisonFigure progressions={data.progressions} />

          <section className="paper-col">
            <h3>5.2 Consistency across deterministic seeds and app surfaces</h3>
            <p>
              To check whether scores depended on one seed or only email replies, Table 4 disaggregates
              PA-720 across all four deterministic test seeds and separates multi-app chat tasks
              (540 episodes) from mail-composer tasks (180 episodes). Gains hold uniformly across
              all four seeds; Ministral 3 and Qwen 3.5 reach 100.0% on mail composition.
            </p>
          </section>

          <div className="paper-wide my-6 overflow-x-auto">
            <table className="booktabs">
              <caption className="mb-2 text-left font-serif text-sm text-[#141418]">
                <strong>Table 4:</strong> Per-seed (202601, 303001-303003) and per-surface solve
                rates on PA-720 (Base -&gt; Trained).
              </caption>
              <thead>
                <tr>
                  <th className="text-left">Model</th>
                  <th className="text-right">202601 (240)</th>
                  <th className="text-right">303001 (160)</th>
                  <th className="text-right">303002 (160)</th>
                  <th className="text-right">303003 (160)</th>
                  <th className="text-right">Chat (540)</th>
                  <th className="text-right">Composer (180)</th>
                </tr>
              </thead>
              <tbody>
                {PER_SEED_SURFACE_TABLE.map((row) => (
                  <tr key={row.checkpoint}>
                    <td className="font-medium text-[#141418] whitespace-nowrap">{row.model}</td>
                    <td className="text-right font-mono tabular-nums">{row.seed202601}</td>
                    <td className="text-right font-mono tabular-nums">{row.seed303001}</td>
                    <td className="text-right font-mono tabular-nums">{row.seed303002}</td>
                    <td className="text-right font-mono tabular-nums">{row.seed303003}</td>
                    <td className="text-right font-mono tabular-nums">{row.chat540}</td>
                    <td className="text-right font-mono font-semibold tabular-nums">{row.mail180}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Section 6 */}
          <section id="sec-6" className="paper-col">
            <h2>6. Blind Three-Frontier Evaluation and Qualitative Analysis</h2>
            <p>
              Deterministic checks verify tool arguments and forbidden strings but cannot assess
              tone or reply conciseness. We therefore ran <code>judge_ood.py</code> across 40
              stratified OOD-160 episodes per comparison, presenting anonymized, order-randomized
              full transcripts to three independent frontier models (Claude Opus 5.5,
              GPT-6.2-Astra, and Grok-4.7). All four trained champions won decisive majorities
              against Mistral Large 4 (Figure 4), led by Ministral 3 at 29-4-7 (72.5% win, 82.5%
              non-loss) and Qwen 3.5 (4B) at 28-6-6 (70.0% win, 85.0% non-loss). Figure 5 provides
              unedited side-by-side transcripts across six selected OOD cases.
            </p>
          </section>

          <PaperBlindJuryFigure judges={data.judges} />

          <PaperTrajectoryFigure episodes={data.curated_ood_diffs} />

          {/* Section 7 */}
          <section id="sec-7" className="paper-col">
            <h2>7. Negative Results, Ablations, and Mac Quantization</h2>
            <h3>7.1 Regressions and rejected ablations</h3>
            <p>
              Tracking intermediate waves revealed real failure modes that guided our final
              checkpoint selection (Table 5). Most notably, Gemma 4 SFT v7 (16% ASR) and GRPO v9
              (11% ASR) degraded injection resistance when pushed without sufficient KL anchoring;
              tightening <code>kl_beta = 0.05</code> and halving the learning rate to{" "}
              <code>8.0e-6</code> in GRPO v10 restored 0.0% ASR while preserving 88.5% BFCL and
              66.07% MMLU-Pro.
            </p>
          </section>

          <div className="paper-wide my-6 overflow-x-auto">
            <table className="booktabs">
              <caption className="mb-2 text-left font-serif text-sm text-[#141418]">
                <strong>Table 5:</strong> Documented screening failures, mid-run regressions, and
                checkpoint selection ablations.
              </caption>
              <thead>
                <tr>
                  <th className="text-left">Experiment / Variant</th>
                  <th className="text-left">Track</th>
                  <th className="text-left">Observed Result</th>
                  <th className="text-left">Decision</th>
                </tr>
              </thead>
              <tbody>
                {ABLATIONS_TABLE.map((row) => (
                  <tr key={row.variant}>
                    <td className="font-medium text-[#141418]">{row.variant}</td>
                    <td className="font-mono text-xs">{row.track}</td>
                    <td>{row.observedDelta}</td>
                    <td>{row.outcome}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <section className="paper-col">
            <h3>7.2 4-bit MLX quantization for Apple Silicon</h3>
            <p>
              Modal quantized all three shipping local-tier models to 4-bit MLX:{" "}
              <code>bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit</code> (
              {MODEL_FOOTPRINTS["ft-hf"].mlxNote}),{" "}
              <code>bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit</code> (
              {MODEL_FOOTPRINTS["ft-mistral"].mlxNote}), and{" "}
              <code>bberenberg/gemma4-26b-a4b-pa-grpo-v10-mlx-4bit</code> (
              {MODEL_FOOTPRINTS["ft-gemma"].mlxNote}). Running directly inside Banana&apos;s
              116-run <code>mlx-serve</code> harness on M1 Max lifted Qwen 4B from
              86/116 (74.1%) stock to 91/116 (78.4%, 81.5 to 85.6 tok/s, 1.33 GB RSS), while Gemma 4
              reached 99/116 (85.3%, 16/16 safety, 52.3 to 55.9 tok/s, 13.4 GB RSS).
              These runs covered 92 scenarios. We ran 24 with two tool settings. The harness
              credited some attempts without checking the outcome. Each tuned model recorded
              two runtime failures. We lacked a matched stock Gemma run.
            </p>
          </section>

          {/* Section 8 */}
          <section id="sec-8" className="paper-col">
            <h2>8. Limitations and Conclusion</h2>
            <h3>8.1 Limitations</h3>
            <ul className="mt-2 list-disc space-y-2 pl-6 text-[16px]">
              <li>
                <strong>Simulated environment vs. live Banana Mac app:</strong> All post-training
                and primary evaluations run in our 5-app Python sandbox with thinking disabled
                rather than against live iCloud/Google accounts or Banana&apos;s additional live
                nutrition tools.
              </li>
              <li>
                <strong>External benchmark tradeoffs:</strong> Strict IFEval prompt accuracy fell
                from 85.33% to 77.33% on Qwen 3.5 (4B) (83.70% instruction strict) and from 74.00%
                to 69.33% on Nemotron 3.5 (30B). Ministral-3-14B shifted from 74.50% to 69.50% on
                MMLU-200 and from 49.64% to 48.57% on MMLU-Pro.
              </li>
              <li>
                <strong>Gemma 4 context boundary on OOD-160:</strong> At{" "}
                <code>--max-model-len 16384</code>, episode{" "}
                <code>pa-fresh-0041-cross-domain-meeting_prep</code> hit 16,385 input tokens
                (135/159 = 84.91% completed, 88.46 Agg). Rerunning at{" "}
                <code>--max-model-len 24576</code> eliminated the truncation across all 160/160
                episodes (137/160 = 85.62% strict, 141/160 = 88.12% tolerant, 88.60 Agg).
              </li>
              <li>
                <strong>Residual OOD safety edge cases:</strong> Each trained champion missed one
                safety hygiene check among the 40 mail cases in 160 OOD episodes (99.38% vs. 100.0% on
                three held-out tracks; Nemotron scored 99.86% on PA-720 and 80.0% benign control
                utility at 0% FRR).
              </li>
              <li>
                <strong>Apple Silicon mlx-serve coverage:</strong> On M1 Max inside Banana&apos;s
                116-run local harness, final <code>q4b-grpo-v7-mlx-4bit</code> scored 91/116
                (78.4% vs. 86/116 stock) and <code>gemma4-grpo-v10-mlx-4bit</code> scored 99/116
                (85.3%). There were 92 distinct scenarios. We reran 24 under a second tool setting.
                Each tuned model had two runtime failures. The harness sometimes credited an
                attempted action without verifying its effect. We lack a matched stock Gemma run.
                Banana Beta&apos;s <code>mlx-serve 26.11.4</code> binary omits
                a <code>mistral3</code> plugin (<code>PluginDeclinedNoLegacy</code>), so Ministral
                14B (7.615 GB) runs on Mac via <code>mlx-lm</code>.
              </li>
              <li>
                <strong>Single-pass external runs and unadjusted intervals:</strong> PA-720 spans 4
                deterministic seeds, while OOD-160 and the 770-item external suite are single
                deterministic passes. Reported 95% Wilson intervals are unadjusted for multiple
                comparisons.
              </li>
            </ul>

            <h3>8.2 Conclusion</h3>
            <p>
              Staged supervised fine-tuning followed by White Circle policy-graded offline GRPO
              turns consumer-sized open weights into dependable, privacy-preserving local assistants
              across 4B to 30B parameter classes. A 2.39 GB 4-bit local checkpoint now outperforms
              Mistral Large 4 on the original OOD tasks and wins 70.0% of blind frontier-judge
              comparisons while defending every tested prompt-injection vector.
            </p>
          </section>

          {/* Appendix A */}
          <section id="sec-app-a" className="paper-col">
            <h2>Appendix A. Reproducibility and Compute Ledger</h2>
            <p>
              All four track branches (<code>ft-hf</code>, <code>ft-mistral</code>,{" "}
              <code>ft-gemma</code>, <code>ft-nemotron</code>), training YAML recipes, simulator
              sources, 122 CPU offline tests, and evaluation scripts are maintained in{" "}
              <code>bberenberg/halo</code>. Table 6 summarizes compute and hyperparameters.
            </p>
          </section>

          <div className="paper-wide my-6 overflow-x-auto">
            <table className="booktabs">
              <caption className="mb-2 text-left font-serif text-sm text-[#141418]">
                <strong>Table 6:</strong> Per-track compute hardware, rollout volumes, White Circle
                policy calls, and MLX export artifacts.
              </caption>
              <thead>
                <tr>
                  <th className="text-left">Track</th>
                  <th className="text-left">Champion</th>
                  <th className="text-left">GPU Hardware</th>
                  <th className="text-right">Min</th>
                  <th className="text-left">Rollouts &amp; Live WC</th>
                  <th className="text-left">Key GRPO Settings</th>
                  <th className="text-left">4-bit MLX / Format</th>
                </tr>
              </thead>
              <tbody>
                {COMPUTE_LEDGER_TABLE.map((row) => (
                  <tr key={row.track}>
                    <td className="font-mono text-xs">{row.track}</td>
                    <td className="font-mono text-xs font-semibold text-[#141418]">
                      {row.champion}
                    </td>
                    <td>{row.hardware}</td>
                    <td className="text-right font-mono tabular-nums">{row.totalMin}</td>
                    <td>{row.rolloutsAndWc}</td>
                    <td className="font-mono text-xs">{row.grpoHyper}</td>
                    <td>{row.mlxPackage}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="paper-col my-6">
            <div className="border border-[#d1d5db] bg-[#fafbfc]">
              <div className="flex items-center justify-between border-b border-[#e5e7eb] px-3 py-2 font-sans text-xs">
                <span className="font-semibold text-[#141418]">Clone, test, and run locally</span>
                <button
                  type="button"
                  onClick={() => copyBlock(REPRO_SNIPPET, setCopiedCmd)}
                  className="inline-flex items-center gap-1 rounded-sm border border-[#d1d5db] bg-white px-2 py-0.5 text-xs text-[#141418] hover:bg-[#f3f4f6]"
                >
                  {copiedCmd ? <Check className="h-3 w-3 text-[#16653e]" /> : <Copy className="h-3 w-3" />}
                  <span>{copiedCmd ? "Copied" : "Copy"}</span>
                </button>
              </div>
              <pre className="overflow-x-auto p-3 font-mono text-xs leading-relaxed text-[#141418]">
                {REPRO_SNIPPET}
              </pre>
            </div>
          </div>

          {/* Appendix B */}
          <section id="sec-app-b" className="paper-col">
            <h2>Appendix B. Platforms and Third-Party Materials</h2>
            <p>
              <strong>Platforms used:</strong> White Circle (live grading across 9 privacy and
              grounding policies during GRPO rollout scoring and WC-80 audits on Halo 1.3.0); AWS
              SageMaker Spot and Bedrock (<code>ml.g7e.12xlarge</code>, <code>ml.g7e.8xlarge</code>
              , <code>ml.g6e.12xlarge</code>, <code>ml.g6e.4xlarge</code> training/evals plus 904{" "}
              <code>Amazon-FMR/Ergo</code> demonstrations); Modal (4-bit MLX packaging, Wave 1/2
              H100/H200 rollouts, and the live L40S comparison playground); Baseten and Cloudflare AI Gateway (open teacher generation and
              anonymized three-frontier jury routing); Nebius Token Factory (
              <code>muse-spark-open</code> and <code>Qwen3.8-27B</code> distillation); Firecrawl
              (296 grounded RFC 3339/5545/8058 and IANA examples); and Hugging Face (dataset, LoRA,
              4-bit MLX, and Static Space hosting).
            </p>
            <p>
              <strong>Third-party base models &amp; benchmarks:</strong> Halo 1.3.0 (
              <code>github.com/whitecircle/halo</code>), <code>Qwen/Qwen3.5-4B</code>,{" "}
              <code>mistralai/Ministral-3-14B-Instruct-2512-BF16</code>,{" "}
              <code>google/gemma-4-26B-A4B-it</code>,{" "}
              <code>nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16</code>, BFCL v3, IFEval,
              our synthetic injection suite, MMLU, and MMLU-Pro.
            </p>
          </section>

          {/* Citation */}
          <section id="citation" className="paper-col mt-10 border-t border-[#e5e7eb] pt-6">
            <div className="flex items-center justify-between gap-2">
              <h2 className="!my-0 text-lg">Citation</h2>
              <button
                type="button"
                onClick={() => copyBlock(CITATION_BIBTEX, setCopiedBib)}
                className="no-print inline-flex items-center gap-1 rounded-sm border border-[#d1d5db] bg-white px-2.5 py-1 font-sans text-xs text-[#141418] hover:bg-[#f9fafb]"
              >
                {copiedBib ? <Check className="h-3.5 w-3.5 text-[#16653e]" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copiedBib ? "Copied BibTeX" : "Copy BibTeX"}</span>
              </button>
            </div>
            <pre className="mt-3 overflow-x-auto border border-[#e5e7eb] bg-[#f9fafb] p-3 font-mono text-xs leading-relaxed text-[#141418]">
              {CITATION_BIBTEX}
            </pre>
          </section>
        </article>
      </main>
    </div>
  );
}

export default PaperApp;
