import { useState } from "react";
import { Check, Copy } from "lucide-react";

const PLATFORMS = [
  {
    name: "White Circle",
    role: "Live Trajectory Safety Grading & Audits",
    detail:
      "Scored 4,536 to 5,680 unique GRPO rollout episodes per training wave across nine live safety and grounding policies with zero API errors, plus 80-episode WC-80 audits (100.0% across all four champions). Runs on Halo 1.3.0.",
  },
  {
    name: "AWS SageMaker Spot & Bedrock",
    role: "Primary GPU Training, Eval & Teacher Synthesis",
    detail:
      "Executed SFT v7, vLLM rollouts, offline GRPO, and full evaluations across ml.g7e.12xlarge (2x RTX 6000 PRO), ml.g7e.8xlarge, ml.g6e.12xlarge (4x L40S), and ml.g6e.4xlarge. Bedrock supplied 904 Amazon-FMR/Ergo teacher demonstrations.",
  },
  {
    name: "Modal",
    role: "Cloud 4-Bit MLX Exports & Early Wave Compute",
    detail:
      "Built 4-bit Apple Silicon MLX packages via modal_mlx_quant.py (Qwen3.5-4B at 2.387 GB, Ministral-3-14B at 7.615 GB) alongside Wave 1 and Wave 2 H100/H200 rollouts and evaluations.",
  },
  {
    name: "Baseten",
    role: "Open-Teacher Trajectories & Three-Frontier Jury",
    detail:
      "Generated SFT demonstrations from DeepSeek-V4-Pro-0813, GLM-5.4, DeepSeek-V4.1-Flash, and Kimi-K3.1-Pro, and routed anonymized 40-pair Claude Opus 5.5 + GPT-6.2-Astra + Grok-4.7 panels via Cloudflare AI Gateway.",
  },
  {
    name: "Nebius Token Factory",
    role: "Open-Weight Teacher Distillation",
    detail:
      "Generated open-model SFT demonstrations from muse-spark-open (344 rows) and Qwen3.8-27B (252 rows) plus technical Q&A pairs.",
  },
  {
    name: "Firecrawl",
    role: "Standards Documentation Corpus",
    detail:
      "Scraped RFC 3339, RFC 5545, RFC 8058, and IANA timezone documentation into 296 grounded SFT training rows in firecrawl_corpus.py.",
  },
  {
    name: "Hugging Face",
    role: "Private Artifact & Weight Hosting",
    detail:
      "Hosted base checkpoints, decontaminated SFT and GRPO datasets, LoRA adapters, and 4-bit MLX exports (kept private pending pre-cutoff release).",
  },
  {
    name: "Lovable",
    role: "Public Interactive Competition Writeup",
    detail:
      "Target deployment host for this interactive showcase (Aggregate explorer, wave progression charts, blind jury results, and side-by-side OOD trajectory viewer).",
  },
];

const REPRO_COMMANDS: Array<{ id: string; label: string; command: string }> = [
  {
    id: "tests",
    label: "Verify All 114 Halo Tests",
    command: `python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v`,
  },
  {
    id: "ft-gemma",
    label: "ft-gemma (Gemma-4-26B)",
    command: `PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id google/gemma-4-26B-A4B-it \\
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora \\
  --profile gemma4 --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-gemma.json`,
  },
  {
    id: "ft-mistral",
    label: "ft-mistral (Ministral-14B)",
    command: `PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id mistralai/Ministral-3-14B-Instruct-2512-BF16 \\
  --lora-id bberenberg/ministral3-14b-pa-sft-v7-lora,bberenberg/ministral3-14b-pa-grpo-v8-lora \\
  --profile ministral3 --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-mistral.json`,
  },
  {
    id: "ft-hf",
    label: "ft-hf (Qwen3.5-4B)",
    command: `PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id Qwen/Qwen3.5-4B \\
  --lora-id bberenberg/qwen35-4b-pa-sft-v7-lora,bberenberg/qwen35-4b-pa-grpo-v7-lora \\
  --profile qwen3_5 --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-hf.json`,
  },
  {
    id: "ft-nemotron",
    label: "ft-nemotron (Nemotron-3.5)",
    command: `PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \\
  --lora-id bberenberg/nemotron35-lightning-pa-sft-v7-lora,bberenberg/nemotron35-lightning-pa-grpo-v8-lora \\
  --profile nemotron_h --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-nemotron.json`,
  },
];

export function MethodAndPlatforms() {
  const [activeCmdId, setActiveCmdId] = useState("tests");
  const [copied, setCopied] = useState(false);

  const activeCmd = REPRO_COMMANDS.find((c) => c.id === activeCmdId) ?? REPRO_COMMANDS[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeCmd.command);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="pb-16">
      {/* Method summary */}
      <section id="method" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">How we built it</h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Four engineering stages carry each model from fragile base weights to verified multi-turn reliability.
          </p>
        </div>

        <ol className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">Deterministic sandbox &amp; leak checks</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Built <code className="font-mono text-xs">simulator.py</code>,{" "}
              <code className="font-mono text-xs">grader.py</code>, and{" "}
              <code className="font-mono text-xs">audit_format_sensitivity.py</code> across Calendar, Mail, Contacts,
              Notes, and Tasks, checking all training sets for zero overlap against evaluation episodes.
            </p>
          </li>

          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">7,283-row 12-teacher SFT dataset</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Merged 6,930 training and 353 validation demonstrations (20 overlap rows removed; zero restricted
              teachers) from 12 open and partner teachers plus 296 Firecrawl RFC and IANA examples in{" "}
              <code className="font-mono text-xs">personal-assistant-sft-v6</code>.
            </p>
          </li>

          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">White Circle–scored offline GRPO</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Sampled eight completions per prompt across three escalating mixes (<code className="font-mono text-xs">v2_wide</code>{" "}
              to <code className="font-mono text-xs">v2_polish</code>) and graded 4,536–5,680 unique episodes per run
              against nine live White Circle policies with DAPO KL regularization (<code className="font-mono text-xs">0.04–0.06</code>).
            </p>
          </li>

          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">Architecture fixes &amp; 4-bit MLX</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Fixed Gemma-4 nonthinking prefix alignment (<code className="font-mono text-xs">#433</code>), Mistral
              tokenizer collisions, and Nemotron 2D LoRA + float32 SSM caching. Packaged{" "}
              <code className="font-mono text-xs">q4b-grpo-v7</code> to 2.387 GB and{" "}
              <code className="font-mono text-xs">m14b-grpo-v8</code> to 7.615 GB in 4-bit MLX.
            </p>
          </li>
        </ol>
      </section>

      {/* Platforms Used */}
      <section id="platforms" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">Platforms used</h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Partner infrastructure used for training, teacher synthesis, live safety rewards, quantization, and hosting.
          </p>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2">
          {PLATFORMS.map((p) => (
            <div key={p.name} className="rounded-xl border border-[#E2DFD7] bg-white p-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-[#141517]">{p.name}</h3>
                <span className="text-xs font-medium text-[#1D4ED8]">{p.role}</span>
              </div>
              <p className="mt-1.5 text-[13px] leading-relaxed text-[#43474F]">{p.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Reproducibility & Credits */}
      <section id="reproduce" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">How to reproduce and verify</h2>
            <p className="mt-1.5 text-[14.5px] text-[#43474F]">
              Run the unit suite offline inside <code className="font-mono text-xs">halo-private</code> or evaluate any
              checkpoint with <code className="font-mono text-xs">eval_standalone.py</code>.
            </p>
          </div>
        </div>

        <div className="mt-4 overflow-hidden rounded-xl border border-[#E2DFD7] bg-white">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2DFD7] bg-[#F8F7F4] px-3 py-2">
            <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Reproduction commands">
              {REPRO_COMMANDS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  role="tab"
                  aria-selected={activeCmdId === c.id}
                  onClick={() => {
                    setActiveCmdId(c.id);
                    setCopied(false);
                  }}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                    activeCmdId === c.id
                      ? "bg-[#141517] text-white"
                      : "text-[#43474F] hover:bg-[#EFECE5] hover:text-[#141517]"
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex min-h-[32px] items-center gap-1.5 rounded-md border border-[#E2DFD7] bg-white px-2.5 py-1 text-xs font-medium text-[#141517] hover:bg-[#F1EFE9]"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-[#047857]" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5 text-[#646973]" aria-hidden="true" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>

          <pre className="overflow-x-auto bg-[#FFFFFF] p-4 font-mono text-xs leading-relaxed text-[#141517]">
            {activeCmd.command}
          </pre>
        </div>

        <footer className="mt-8 flex flex-col gap-2 border-t border-[#E2DFD7] pt-6 text-xs text-[#646973] sm:flex-row sm:items-center sm:justify-between">
          <div>
            Built on <strong className="font-medium text-[#141517]">Halo 1.3.0</strong> (
            <code className="font-mono">db5cca3f</code>) · External suites: BFCL v3, IFEval, InjecAgent, MMLU, MMLU-Pro
          </div>
          <div>Team lead: @bberenberg · Private pre-cutoff build (final_review: false)</div>
        </footer>
      </section>
    </div>
  );
}
