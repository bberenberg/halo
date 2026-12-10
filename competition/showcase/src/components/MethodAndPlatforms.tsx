import { useState } from "react";
import { ArrowRight, ArrowUpRight, Check, Copy, GitBranch } from "lucide-react";

const PIPELINE_STEPS = [
  {
    step: "1. Five-App Sandbox",
    bg: "#CBE4F6",
    stat: "114 offline checks",
    summary: "Mirror Calendar, Mail, Contacts, Notes, and Tasks—with zero train/test overlap.",
  },
  {
    step: "2. Clean SFT Corpus",
    bg: "#FDF0C4",
    stat: "7,283 examples",
    summary: "Teach exact tool schemas and RFC time/calendar standards across all four base models.",
  },
  {
    step: "3. Live Privacy RL",
    bg: "#D3F0E2",
    stat: "9 safety policies",
    summary: "Grade 4,536–5,680 candidate runs per wave via White Circle before offline GRPO.",
  },
  {
    step: "4. 4-Bit MLX Export",
    bg: "#E4DBF6",
    stat: "2.39 GB & 7.62 GB",
    summary: "Fix per-family tokenizer & state bugs, then quantize weights for local Mac inference.",
  },
];

const PLATFORMS = [
  {
    name: "White Circle",
    role: "Live Safety Grading & Policy Audits",
    detail:
      "Graded 4,536 to 5,680 training rollouts per wave against nine privacy and grounding policies with zero API errors, plus 80-episode compliance checks.",
  },
  {
    name: "AWS SageMaker & Bedrock",
    role: "Training, Evals & Demonstrations",
    detail:
      "Ran SFT, vLLM rollouts, offline GRPO, and evaluations on RTX 6000 PRO and L40S GPUs; Bedrock supplied 904 teacher demonstrations.",
  },
  {
    name: "Modal",
    role: "4-Bit Mac Packaging & Cloud Evals",
    detail:
      "Built the 2.39 GB Qwen 3.5 and 7.62 GB Ministral 3 4-bit MLX packages alongside early H100 and H200 rollouts.",
  },
  {
    name: "Baseten & Cloudflare Gateway",
    role: "Open Teachers & Blind Judges",
    detail:
      "Served DeepSeek, GLM-5.4, and Kimi teacher runs, and routed anonymized 40-pair Claude Opus 5.5, GPT-6.2, and Grok 4.7 comparisons.",
  },
  {
    name: "Nebius Token Factory",
    role: "Open-Weight Teacher Distillation",
    detail:
      "Generated multi-turn assistant examples from muse-spark-open (344 episodes) and Qwen3.8-27B (252 episodes).",
  },
  {
    name: "Firecrawl",
    role: "Internet Standards Corpus",
    detail:
      "Turned RFC 3339, RFC 5545, RFC 8058, and IANA timezone docs into 296 grounded date and email examples.",
  },
  {
    name: "Hugging Face",
    role: "Weights & Datasets",
    detail:
      "Hosts base checkpoints, the 7,283-row training set, LoRA adapters, offline RL rollout datasets, and 4-bit MLX weights.",
  },
  {
    name: "Lovable",
    role: "Interactive Publishing Target",
    detail:
      "Target runtime for this interactive writeup, letting readers re-weight rankings, trace wave gains, and inspect real transcripts.",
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
    label: "Offline Tests (114)",
    command: `python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v`,
  },
  {
    id: "mlx",
    label: "Mac 4-bit MLX",
    command: `pip install mlx-lm

# 2.39 GB — Qwen 3.5 (4B)
mlx_lm.chat --model bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit

# Or 7.62 GB — Ministral 3 (14B)
mlx_lm.chat --model bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit`,
  },
  {
    id: "ft-hf",
    label: "Qwen 4B",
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
    label: "Ministral 14B",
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
    label: "Gemma 26B",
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
    label: "Nemotron 30B",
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
    <div className="pb-14">
      {/* Method summary + Visual Pipeline */}
      <section id="method" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
            How we built and trained them
          </h2>
          <div className="banana-prose mt-4">
            <p>
              Four engineering steps took every model from leaky base weights to safe multi-turn
              tool execution inside Halo 1.3.0.
            </p>
          </div>
        </div>

        {/* 4-Stage Visual Training Pipeline */}
        <figure className="figure-wide mt-6">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
            {PIPELINE_STEPS.map((st, idx) => (
              <div key={st.step} className="relative flex flex-col justify-between rounded-xl border-2 border-[#E6DCCB] bg-white p-4">
                <div>
                  <span
                    className="inline-block rounded-md px-2 py-0.5 font-mono text-[11px] font-bold text-[#221D38]"
                    style={{ backgroundColor: st.bg }}
                  >
                    {st.stat}
                  </span>
                  <h3 className="mt-2.5 font-display text-sm font-bold text-[#221D38]">
                    {st.step}
                  </h3>
                  <p className="mt-1.5 text-[13px] leading-relaxed text-[#2E2944]">
                    {st.summary}
                  </p>
                </div>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight
                    className="hidden md:block absolute -right-3.5 top-1/2 -translate-y-1/2 z-10 h-5 w-5 rounded-full border border-[#CFC2AC] bg-[#FBF6EA] p-0.5 text-[#221D38]"
                    aria-hidden="true"
                  />
                )}
              </div>
            ))}
          </div>
        </figure>

        <div className="prose-col mt-7">
          <ol className="banana-prose space-y-4 list-decimal pl-5 text-[#221D38]">
            <li>
              <p>
                <strong className="font-semibold text-[#221D38]">
                  Mirror Banana&apos;s tools in a deterministic sandbox.
                </strong>{" "}
                We built a five-app simulator covering Calendar, Mail, Contacts, Notes, and
                Tasks—including <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">submit_reply</code>,{" "}
                <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ask_owner</code>, and{" "}
                <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">no_reply_needed</code>—plus
                automated leak checks verifying zero overlap between training and test prompts.
              </p>
            </li>
            <li>
              <p>
                <strong className="font-semibold text-[#221D38]">
                  Distill 7,283 clean multi-turn examples.
                </strong>{" "}
                We combined 6,930 training and 353 validation episodes from twelve open and partner
                teacher models with 296 date, calendar, and email-standard rows grounded in RFC
                3339, RFC 5545, RFC 8058, and IANA timezones.
              </p>
            </li>
            <li>
              <p>
                <strong className="font-semibold text-[#221D38]">
                  Grade candidate conversations live for privacy before reinforcement learning.
                </strong>{" "}
                For hard prompts, each model generated eight candidate trajectories. White Circle
                graded 4,536 to 5,680 unique episodes per wave against nine privacy and grounding
                policies before running offline GRPO (Group Relative Policy Optimization).
              </p>
            </li>
            <li>
              <p>
                <strong className="font-semibold text-[#221D38]">
                  Fix each architecture&apos;s edge cases and package 4-bit Mac builds.
                </strong>{" "}
                We fixed Gemma 4 chat-template alignment, Mistral tokenizer collisions during LoRA
                merging, and Nemotron Mamba state precision, then quantized Qwen 3.5 (2.39 GB) and
                Ministral 3 (7.62 GB) to 4-bit MLX.
              </p>
            </li>
          </ol>
        </div>
      </section>

      {/* Platforms Used */}
      <section id="platforms" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
            Tools and platforms used
          </h2>
          <div className="banana-prose mt-4">
            <p>
              Infrastructure partners used to generate teacher data, train adapters, run policy
              checks, and package 4-bit weights.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] grid grid-cols-1 gap-3 sm:grid-cols-2">
          {PLATFORMS.map((p) => (
            <div key={p.name} className="rounded-xl border border-[#E6DCCB] bg-white p-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="font-display text-sm font-bold text-[#221D38]">{p.name}</h3>
                <span className="font-mono text-[11px] font-medium text-[#625A78]">{p.role}</span>
              </div>
              <p className="mt-1.5 text-[13px] leading-relaxed text-[#2E2944]">{p.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Reproduce the Results */}
      <section id="reproduce" className="mt-16 scroll-mt-20 border-t-2 border-[#E6DCCB] pt-12">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.025em] text-[#221D38]">
            Clone the repo and test it yourself
          </h2>
          <div className="banana-prose mt-4">
            <p>
              All training configs, simulator tests, and evaluation scripts live in the repository.
              Clone it, check out any track branch (<code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-hf</code>,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-mistral</code>,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-gemma</code>, or{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-nemotron</code>),
              and run all 114 offline checks on CPU with no API keys—or load the 4-bit MLX weights
              on Apple silicon.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] space-y-4">
          {/* Step 1: Clone & Install */}
          <div className="overflow-hidden rounded-xl border-2 border-[#E6DCCB] bg-white">
            <div className="flex items-center justify-between gap-2 border-b border-[#E6DCCB] bg-[#FBF6EA] px-4 py-2.5">
              <div className="flex items-center gap-2 font-mono text-xs font-bold text-[#221D38]">
                <GitBranch className="h-3.5 w-3.5 text-[#625A78]" aria-hidden="true" />
                <span>Step 1 · Clone repository and install Halo 1.3.0</span>
              </div>
              <button
                type="button"
                onClick={() => copyText(CLONE_STEP, setCopiedClone)}
                className="inline-flex min-h-[30px] items-center gap-1.5 rounded-md border border-[#CFC2AC] bg-white px-2.5 py-1 font-mono text-xs font-medium text-[#221D38] hover:border-[#221D38] hover:bg-[#FFF2BC]"
              >
                {copiedClone ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-[#047857]" aria-hidden="true" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5 text-[#625A78]" aria-hidden="true" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <pre className="overflow-x-auto bg-[#EEE5D5] p-4 font-mono text-xs leading-relaxed text-[#221D38]">
              {CLONE_STEP}
            </pre>
          </div>

          {/* Step 2: Test, Run on Mac, or Evaluate / Retrain */}
          <div className="overflow-hidden rounded-xl border-2 border-[#E6DCCB] bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E6DCCB] bg-[#FBF6EA] px-3 py-2">
              <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Step 2 reproduction commands">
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
                    className={`rounded-md px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                      activeCmdId === c.id
                        ? "bg-[#221D38] text-[#FBF6EA]"
                        : "text-[#625A78] hover:bg-[#F2EAD8] hover:text-[#221D38]"
                    }`}
                  >
                    {c.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => copyText(activeCmd.command, setCopiedCmd)}
                className="inline-flex min-h-[30px] items-center gap-1.5 rounded-md border border-[#CFC2AC] bg-white px-2.5 py-1 font-mono text-xs font-medium text-[#221D38] hover:border-[#221D38] hover:bg-[#FFF2BC]"
              >
                {copiedCmd ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-[#047857]" aria-hidden="true" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5 text-[#625A78]" aria-hidden="true" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>

            <pre className="overflow-x-auto bg-[#EEE5D5] p-4 font-mono text-xs leading-relaxed text-[#221D38]">
              {activeCmd.command}
            </pre>
          </div>
        </div>

        {/* Banana Editorial Footer */}
        <footer className="figure-wide mt-16 flex flex-col gap-4 border-t-2 border-[#E6DCCB] pt-7 text-xs text-[#625A78] sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <img
              src="./banana-mark.webp"
              width={24}
              height={24}
              alt=""
              className="h-6 w-6 rounded-[5px]"
            />
            <span className="font-mono font-bold text-[#221D38]">Banana</span>
            <span aria-hidden="true">·</span>
            <a
              href="https://bananatheapp.com/"
              target="_blank"
              rel="noreferrer"
              className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
            >
              bananatheapp.com
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://github.com/AbregaInc/banana"
              target="_blank"
              rel="noreferrer"
              className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
            >
              AbregaInc/banana
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://bananatheapp.com/blog/building-my-own-agent-harness/"
              target="_blank"
              rel="noreferrer"
              className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
            >
              Previous: Agent harness post
            </a>
          </div>

          <div className="flex flex-wrap items-center gap-3 font-mono">
            <span>Trained with Halo 1.3.0 · @bberenberg</span>
            <a
              href="../"
              className="inline-flex items-center gap-1 font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
            >
              <span>Live Ops</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>
        </footer>
      </section>
    </div>
  );
}
