import { useState } from "react";
import { Check, Copy, GitBranch } from "lucide-react";

const PLATFORMS = [
  {
    name: "White Circle",
    role: "Live Safety Grading & Policy Audits",
    detail:
      "Graded 4,536 to 5,680 unique training rollouts per wave against nine privacy and tool-grounding policies with zero API errors, plus 80-episode final compliance audits (100% pass across all four models). Training ran on Halo 1.3.0.",
  },
  {
    name: "AWS SageMaker Spot & Bedrock",
    role: "GPU Training, Evals & Teacher Data",
    detail:
      "Ran SFT, vLLM rollouts, offline RL, and full evaluations across RTX 6000 PRO Blackwell and L40S instances. Bedrock supplied 904 Amazon-FMR/Ergo demonstrations for training.",
  },
  {
    name: "Modal",
    role: "Apple Silicon 4-Bit MLX & Cloud Evals",
    detail:
      "Packaged Qwen 3.5 (2.39 GB) and Ministral 3 (7.62 GB) into 4-bit MLX weights alongside early H100 and H200 rollouts and evaluations.",
  },
  {
    name: "Baseten",
    role: "Open Teachers & Blind Judge Routing",
    detail:
      "Generated DeepSeek, GLM-5.4, and Kimi teacher examples, and routed anonymized 40-pair Claude Opus 5.5 + GPT-6.2 + Grok 4.7 comparisons through Cloudflare AI Gateway.",
  },
  {
    name: "Nebius Token Factory",
    role: "Open-Weight Teacher Distillation",
    detail:
      "Generated multi-turn assistant demonstrations from muse-spark-open (344 examples) and Qwen3.8-27B (252 examples) plus technical Q&A.",
  },
  {
    name: "Firecrawl",
    role: "Internet Standards Corpus",
    detail:
      "Converted RFC 3339, RFC 5545, RFC 8058, and IANA timezone documentation into 296 grounded training rows.",
  },
  {
    name: "Hugging Face",
    role: "Model & Dataset Hosting",
    detail:
      "Hosts base weights, the decontaminated 7,283-row training corpus, LoRA adapters, offline RL rollout datasets, and 4-bit MLX builds.",
  },
  {
    name: "Lovable",
    role: "Interactive Showcase",
    detail:
      "Deployment target for this interactive results page, letting visitors re-weight rankings, inspect wave progress, and compare real conversations.",
  },
];

const CLONE_STEP = `git clone https://github.com/bberenberg/halo.git
cd halo
git checkout ft-hf   # track branches: ft-hf, ft-mistral, ft-gemma, ft-nemotron

# Requires Python 3.12 — installs Halo 1.3.0 and evaluation dependencies
pip install -e .`;

const REPRO_COMMANDS: Array<{ id: string; label: string; command: string }> = [
  {
    id: "tests",
    label: "Offline Tests (114 tests, CPU)",
    command: `python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v`,
  },
  {
    id: "mlx",
    label: "Run on Mac (4-bit MLX)",
    command: `pip install mlx-lm

# 2.39 GB — Qwen 3.5 (4B)
mlx_lm.chat --model bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit

# Or 7.62 GB — Ministral 3 (14B)
mlx_lm.chat --model bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit`,
  },
  {
    id: "ft-hf",
    label: "Qwen 3.5 (4B)",
    command: `# Evaluate final model on 3 deterministic held-out seeds
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id Qwen/Qwen3.5-4B \\
  --lora-id bberenberg/qwen35-4b-pa-sft-v7-lora,bberenberg/qwen35-4b-pa-grpo-v7-lora \\
  --profile qwen3_5 --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-hf.json

# Or retrain Stage 1 SFT -> merge -> Stage 2 offline GRPO
halo launch sft competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none`,
  },
  {
    id: "ft-mistral",
    label: "Ministral 3 (14B)",
    command: `# Evaluate final model on 3 deterministic held-out seeds
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id mistralai/Ministral-3-14B-Instruct-2512-BF16 \\
  --lora-id bberenberg/ministral3-14b-pa-sft-v7-lora,bberenberg/ministral3-14b-pa-grpo-v8-lora \\
  --profile ministral3 --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-mistral.json

# Or retrain Stage 1 SFT -> merge -> Stage 2 offline GRPO
halo launch sft competition/configs/ministral3-14b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id mistralai/Ministral-3-14B-Instruct-2512-BF16 --lora-id /tmp/out/ministral3-14b-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/ministral3-14b-pa-offline-grpo-v8-lora.yaml \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none`,
  },
  {
    id: "ft-gemma",
    label: "Gemma 4 (26B)",
    command: `# Evaluate final model on 3 deterministic held-out seeds
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id google/gemma-4-26B-A4B-it \\
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora \\
  --profile gemma4 --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-gemma.json

# Or retrain SFT v7 -> merge -> GRPO v7 -> merge -> GRPO v10
halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id google/gemma-4-26B-A4B-it --lora-id /tmp/out/gemma4-26b-a4b-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id /tmp/sft-merged --lora-id /tmp/out/gemma4-26b-a4b-pa-grpo-v7-lora --out-dir /tmp/grpo7-merged
halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml \\
  --model_name_or_path=/tmp/grpo7-merged --push_to_hub=false --report_to=none`,
  },
  {
    id: "ft-nemotron",
    label: "Nemotron 3.5 (30B)",
    command: `# Evaluate final model on 3 deterministic held-out seeds
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \\
  --lora-id bberenberg/nemotron35-lightning-pa-sft-v7-lora,bberenberg/nemotron35-lightning-pa-grpo-v8-lora \\
  --profile nemotron_h --backend auto --seeds 202601,303001,303002 --count 160 \\
  --out /tmp/eval-ft-nemotron.json

# Or retrain Stage 1 SFT -> merge -> Stage 2 offline GRPO
halo launch sft competition/configs/nemotron-3.5-lightning-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --lora-id /tmp/out/nemotron35-lightning-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none`,
  },
];

export function MethodAndPlatforms() {
  const [activeCmdId, setActiveCmdId] = useState("tests");
  const [copiedClone, setCopiedClone] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const activeCmd = REPRO_COMMANDS.find((c) => c.id === activeCmdId) ?? REPRO_COMMANDS[0];

  const copyText = async (text: string, setter: (v: boolean) => void) => {
    try {
      await navigator.clipboard.writeText(text);
      setter(true);
      setTimeout(() => setter(false), 1800);
    } catch {
      setter(false);
    }
  };

  return (
    <div className="pb-16">
      {/* Method summary */}
      <section id="method" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">How we built it</h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Four practical engineering steps took each open model from unreliable defaults to safe multi-turn execution.
          </p>
        </div>

        <ol className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">Stateful sandbox and leak checks</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Built a deterministic simulator covering Calendar, Mail, Contacts, Notes, and Tasks, plus automated checks
              ensuring zero overlap between training examples and evaluation prompts.
            </p>
          </li>

          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">Clean 7,283-example training set</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Combined 6,930 training and 353 validation examples from twelve open and partner teacher models alongside
              296 date, calendar, and email-standard examples grounded in public RFC specs.
            </p>
          </li>

          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">Reinforcement learning graded live for safety</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Generated eight candidate conversations per hard prompt and scored 4,536–5,680 unique episodes per run
              against nine live White Circle safety policies before running offline GRPO.
            </p>
          </li>

          <li className="rounded-xl border border-[#E2DFD7] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#141517]">Architecture fixes and 4-bit Mac builds</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-[#43474F]">
              Fixed Gemma 4 chat-template alignment, Mistral tokenizer collisions during LoRA merging, and Nemotron Mamba
              cache precision, then quantized Qwen 3.5 (2.39 GB) and Ministral 3 (7.62 GB) to 4-bit MLX.
            </p>
          </li>
        </ol>
      </section>

      {/* Platforms Used */}
      <section id="platforms" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">Platforms used</h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Partner tools and infrastructure used to synthesize data, train models, grade safety, and package weights.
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

      {/* Reproduce the Results */}
      <section id="reproduce" className="mt-14 scroll-mt-20 border-t border-[#E2DFD7] pt-10">
        <div className="max-w-2xl">
          <h2 className="text-[1.4rem] font-semibold tracking-[-0.02em] text-[#141517]">
            Clone and reproduce the results
          </h2>
          <p className="mt-1.5 text-[14.5px] text-[#43474F]">
            Clone the repository and pick any track branch (<code className="font-mono text-xs">ft-hf</code>,{" "}
            <code className="font-mono text-xs">ft-mistral</code>, <code className="font-mono text-xs">ft-gemma</code>,
            or <code className="font-mono text-xs">ft-nemotron</code>). All 114 unit and simulator tests run locally on CPU
            with zero API keys.
          </p>
        </div>

        {/* Step 1: Clone & Install */}
        <div className="mt-5 overflow-hidden rounded-xl border border-[#E2DFD7] bg-white">
          <div className="flex items-center justify-between gap-2 border-b border-[#E2DFD7] bg-[#F8F7F4] px-4 py-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#141517]">
              <GitBranch className="h-3.5 w-3.5 text-[#1D4ED8]" aria-hidden="true" />
              <span>Step 1 · Clone repository and install dependencies</span>
            </div>
            <button
              type="button"
              onClick={() => copyText(CLONE_STEP, setCopiedClone)}
              className="inline-flex min-h-[30px] items-center gap-1.5 rounded-md border border-[#E2DFD7] bg-white px-2.5 py-1 text-xs font-medium text-[#141517] hover:bg-[#F1EFE9]"
            >
              {copiedClone ? (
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
          <pre className="overflow-x-auto bg-white p-4 font-mono text-xs leading-relaxed text-[#141517]">
            {CLONE_STEP}
          </pre>
        </div>

        {/* Step 2: Test, Run on Mac, or Evaluate / Retrain */}
        <div className="mt-4 overflow-hidden rounded-xl border border-[#E2DFD7] bg-white">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2DFD7] bg-[#F8F7F4] px-3 py-2">
            <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Step 2 commands">
              {REPRO_COMMANDS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  role="tab"
                  aria-selected={activeCmdId === c.id}
                  onClick={() => {
                    setActiveCmdId(c.id);
                    setCopiedCmd(false);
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
              onClick={() => copyText(activeCmd.command, setCopiedCmd)}
              className="inline-flex min-h-[30px] items-center gap-1.5 rounded-md border border-[#E2DFD7] bg-white px-2.5 py-1 text-xs font-medium text-[#141517] hover:bg-[#F1EFE9]"
            >
              {copiedCmd ? (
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

          <pre className="overflow-x-auto bg-white p-4 font-mono text-xs leading-relaxed text-[#141517]">
            {activeCmd.command}
          </pre>
        </div>

        <footer className="mt-8 flex flex-col gap-2 border-t border-[#E2DFD7] pt-6 text-xs text-[#646973] sm:flex-row sm:items-center sm:justify-between">
          <div>
            Built with <strong className="font-medium text-[#141517]">Halo 1.3.0</strong> · External suites: BFCL v3,
            IFEval, InjecAgent, MMLU-Pro
          </div>
          <div>Team lead: @bberenberg</div>
        </footer>
      </section>
    </div>
  );
}
