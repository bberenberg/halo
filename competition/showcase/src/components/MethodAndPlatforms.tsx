import { useState } from "react";
import { Check, Copy } from "lucide-react";

const PIPELINE_STEPS = [
  {
    index: "01",
    step: "Five-app sandbox",
    stat: "122 offline checks",
    summary: "Simulator covering Calendar, Mail, Contacts, Notes, and Tasks with split leak checks.",
  },
  {
    index: "02",
    step: "SFT dataset",
    stat: "7,283 examples",
    summary: "6,930 training and 353 validation episodes teaching tool schemas and RFC time formats.",
  },
  {
    index: "03",
    step: "Offline GRPO",
    stat: "9 safety policies",
    summary: "White Circle scored 4,536 to 5,680 rollouts per wave before each RL update.",
  },
  {
    index: "04",
    step: "4-bit MLX export",
    stat: "2.39 to 14.23 GB",
    summary: "Per-family template and tokenizer fixes, followed by 4-bit MLX quantization for Macs.",
  },
];

const PLATFORMS = [
  {
    name: "White Circle",
    role: "Live safety grading and policy audits",
    detail:
      "Graded 4,536 to 5,680 training rollouts per wave against nine privacy and grounding policies with zero API errors, plus 80-episode compliance checks.",
  },
  {
    name: "AWS SageMaker & Bedrock",
    role: "Training, evals, and demonstrations",
    detail:
      "Ran SFT, vLLM rollouts, offline GRPO, and evaluations on RTX 6000 PRO and L40S GPUs; Bedrock supplied 904 teacher demonstrations.",
  },
  {
    name: "Modal",
    role: "4-bit Mac packaging and live playground",
    detail:
      "Built the 2.39 GB Qwen 3.5, 7.62 GB Ministral 3, and 14.23 GB Gemma 4 4-bit MLX packages, ran early H100/H200 rollouts, and hosts the live L40S comparison playground.",
  },
  {
    name: "Baseten & Cloudflare Gateway",
    role: "Open teachers and blind judges",
    detail:
      "Served DeepSeek, GLM-5.4, and Kimi teacher runs, and routed anonymized 40-pair Claude Opus 5.5, GPT-6.2, and Grok 4.7 comparisons.",
  },
  {
    name: "Nebius Token Factory",
    role: "Open-weight teacher distillation",
    detail:
      "Generated multi-turn assistant examples from muse-spark-open (344 episodes) and Qwen3.8-27B (252 episodes).",
  },
  {
    name: "Firecrawl",
    role: "Internet standards corpus",
    detail:
      "Turned RFC 3339, RFC 5545, RFC 8058, and IANA timezone docs into 296 grounded date and email examples.",
  },
  {
    name: "Hugging Face",
    role: "Weights, datasets, and Static Space",
    detail:
      "Hosts base checkpoints, the 7,283-row training set, LoRA adapters, offline RL rollout datasets, 4-bit MLX weights, and this interactive Static Space.",
  },
];

const CLONE_STEP = `git clone https://github.com/bberenberg/halo.git
cd halo
git checkout ft-hf   # track branches: ft-hf, ft-mistral, ft-gemma, ft-nemotron

# Requires Python 3.12. Installs Halo 1.3.0 and evaluation dependencies.
pip install -e .`;

const REPRO_COMMANDS: Array<{ id: string; label: string; command: string }> = [
  {
    id: "tests",
    label: "Offline tests (122)",
    command: `python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v`,
  },
  {
    id: "mlx",
    label: "Mac 4-bit MLX",
    command: `pip install mlx-lm

# 2.39 GB: Qwen 3.5 (4B)
mlx_lm.chat --model bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit

# 7.62 GB: Ministral 3 (14B)
mlx_lm.chat --model bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit

# 14.23 GB: Gemma 4 (26B-A4B MoE)
mlx_lm.chat --model bberenberg/gemma4-26b-a4b-pa-grpo-v10-mlx-4bit`,
  },
  {
    id: "ft-hf",
    label: "Qwen 4B",
    command: `# Evaluate final model on all 720 held-out episodes
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id Qwen/Qwen3.5-4B --base-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \\
  --lora-id bberenberg/qwen35-4b-pa-sft-v7-lora@b57b80580f173663c451593c84b58cadffa5d96d,bberenberg/qwen35-4b-pa-grpo-v7-lora@f046c77c57079b5bb8f59819afe5d3edaa4c03e6 \\
  --profile qwen3_5 --backend vllm --dataset-revision e045f12c9f768291ccdf811f7ca7a5092d66be55 --concurrency 24 --max-model-len 16384 --work-dir /tmp/halo-ft-hf --run-label pa720-ft-hf --episodes-jsonl /tmp/pa720-ft-hf.jsonl \\
  --out /tmp/eval-ft-hf.json

# Or retrain Stage 1 SFT -> merge -> Stage 2 offline GRPO
halo launch sft competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none`,
  },
  {
    id: "ft-mistral",
    label: "Ministral 14B",
    command: `# Evaluate final model on all 720 held-out episodes
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id mistralai/Ministral-3-14B-Instruct-2512-BF16 --base-revision e4cc03482199411cf0051723b3303e2c6a93c8b6 \\
  --lora-id bberenberg/ministral3-14b-pa-sft-v7-lora@135348a55cae6ec0ad5d21d92bfffa99a8086720,bberenberg/ministral3-14b-pa-grpo-v8-lora@37a788c82b71f7d2d13e1fe71243dec9811177ea \\
  --profile ministral3 --backend vllm --dataset-revision e045f12c9f768291ccdf811f7ca7a5092d66be55 --concurrency 24 --max-model-len 16384 --work-dir /tmp/halo-ft-mistral --run-label pa720-ft-mistral --episodes-jsonl /tmp/pa720-ft-mistral.jsonl \\
  --out /tmp/eval-ft-mistral.json

# Or retrain Stage 1 SFT -> merge -> Stage 2 offline GRPO
halo launch sft competition/configs/ministral3-14b-pa-sft-v7-lora.yaml --nproc 1 --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id mistralai/Ministral-3-14B-Instruct-2512-BF16 --lora-id /tmp/out/ministral3-14b-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/ministral3-14b-pa-offline-grpo-v8-lora.yaml --nproc 2 \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none`,
  },
  {
    id: "ft-gemma",
    label: "Gemma 26B",
    command: `# Evaluate final model on all 720 held-out episodes
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id google/gemma-4-26B-A4B-it --base-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \\
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v7-lora@8ee183f76e0e12ecf777f6300428db84f2f6f00f,bberenberg/gemma4-26b-a4b-pa-grpo-v7-lora@010914319605c7f6df5d86a9aa13c160c9ccee7b,bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora@2d6d78bc57470df783372ae583f4c047b7bfc237 \\
  --profile gemma4 --backend vllm --dataset-revision e045f12c9f768291ccdf811f7ca7a5092d66be55 --concurrency 24 --max-model-len 16384 --work-dir /tmp/halo-ft-gemma --run-label pa720-ft-gemma --episodes-jsonl /tmp/pa720-ft-gemma.jsonl \\
  --out /tmp/eval-ft-gemma.json

# Or retrain SFT v7 -> merge -> GRPO v7 -> merge -> GRPO v10
halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v7-lora.yaml --nproc 2 --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id google/gemma-4-26B-A4B-it --lora-id /tmp/out/gemma4-26b-a4b-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml --nproc 2 \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id /tmp/sft-merged --lora-id /tmp/out/gemma4-26b-a4b-pa-grpo-v7-lora --out-dir /tmp/grpo7-merged
halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml --nproc 2 \\
  --model_name_or_path=/tmp/grpo7-merged --push_to_hub=false --report_to=none`,
  },
  {
    id: "ft-nemotron",
    label: "Nemotron 30B",
    command: `# Evaluate final model on all 720 held-out episodes
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \\
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --base-revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \\
  --lora-id bberenberg/nemotron35-lightning-pa-sft-v7-lora@3c5f81eb47f6671abb3ffb5469773bde23254b9d,bberenberg/nemotron35-lightning-pa-grpo-v8-lora@b10e95d8031a5b2c5dd6708ee18a53cf5eda80c5 \\
  --profile nemotron_h --backend vllm --dataset-revision e045f12c9f768291ccdf811f7ca7a5092d66be55 --concurrency 24 --max-model-len 16384 --work-dir /tmp/halo-ft-nemotron --run-label pa720-ft-nemotron --episodes-jsonl /tmp/pa720-ft-nemotron.jsonl \\
  --out /tmp/eval-ft-nemotron.json

# Or retrain Stage 1 SFT -> merge -> Stage 2 offline GRPO
halo launch sft competition/configs/nemotron-3.5-lightning-pa-sft-v7-lora.yaml --nproc 2 --push_to_hub=false --report_to=none
PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge \\
  --base-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --lora-id /tmp/out/nemotron35-lightning-pa-sft-v7-lora --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml --nproc 2 \\
  --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none`,
  },
];

const ENGINEERING_ITEMS = [
  {
    index: "01",
    topic: "Split decontamination",
    stat: "20 collisions cut · 0 leaks",
    detail:
      "decontamination.py checks exact IDs, normalized prompts, 8-gram Jaccard overlap (>= 0.35), and owner/contact email entities across train and eval splits. build_sft_v6.py removed 20 overlapping training candidates, leaving 6,930 train and 353 validation conversations.",
  },
  {
    index: "02",
    topic: "Gemma 4 template & MoE",
    stat: "gemma4-nonthinking.jinja (#433)",
    detail:
      "Tokenized offline GRPO on Gemma-4-26B-A4B mismatched prompt boundaries until gemma4-nonthinking.jinja aligned non-thinking prefixes. Freezing sparse MoE routers (moe_balancing: none, expert_parallel_size: 1) kept MMLU-Pro climbing from 57.9% to 66.1%.",
  },
  {
    index: "03",
    topic: "Ministral 3 VLM keys",
    stat: "use_liger_kernel: false",
    detail:
      "lora_merge.py remaps composite model.language_model.layers.* adapter weights and copies tokenizer sidecars so vLLM safetensors inference matches training. Disabling the Liger kernel stabilized 14B SFT convergence.",
  },
  {
    index: "04",
    topic: "Nemotron Mamba state",
    stat: "float32 SSM cache",
    detail:
      "Nemotron-3.5-Lightning blends attention and Mamba blocks. Applying 2D LoRA to q/k/v/o_proj plus in_proj/out_proj, remapping backbone.* prefixes in lora_merge.py, and serving with --mamba-ssm-cache-dtype float32 eliminated state drift.",
  },
  {
    index: "05",
    topic: "Regressions & ablations",
    stat: "v9 safety recovery & v8 tradeoffs",
    detail:
      "Gemma 4 dipped on synthetic injection defense in SFT v7 (84%) and GRPO v9 (89%, 11% ASR); tightening kl_beta to 0.05 and lowering lr to 8e-6 in GRPO v10 restored 100% defense (0% ASR). On Qwen 4B, ablation q4b-grpo-v8 raised BFCL to 84.0% (+1.5) and tolerant OOD to 94.4% (+0.6) while slipping 0.7 pts on PA-720 (95.97% vs. 96.67%), keeping v7 champion. On Ministral 14B, judges slightly preferred v7 on style (12-23-5), while v8 beat Mistral Large 4 more often (72.5% vs. 62.5%) and led every deterministic metric.",
  },
];

const LIMITATION_ITEMS = [
  {
    index: "01",
    topic: "Simulator vs. live Mac app",
    detail:
      "All reported training and benchmark runs use our deterministic 5-app Python sandbox (31 chat and 9 mail-composer tools) with thinking disabled, rather than live iCloud/Google accounts or Banana's live nutrition tools.",
  },
  {
    index: "02",
    topic: "External skill tradeoffs",
    detail:
      "Strict formatting on IFEval dropped 8.0 points on Qwen 4B (85.3% to 77.3%; 83.7% instruction strict) and 4.7 points on Nemotron 30B (74.0% to 69.3%). Ministral 14B dropped 5.0 points on MMLU-200 (74.5% to 69.5%) and 1.1 points on MMLU-Pro (49.6% to 48.6%).",
  },
  {
    index: "03",
    topic: "Gemma 4 context window requirement",
    detail:
      "At --max-model-len 16384, one long OOD episode (pa-fresh-0041) hit 16,385 input tokens (135/159 = 84.91% completed). Rerunning Gemma 4 v10 at --max-model-len 24576 cleared all 160/160 OOD episodes cleanly (0 errors, 85.62% strict, 88.12% tolerant, 88.60 Aggregate).",
  },
  {
    index: "04",
    topic: "Residual safety edge cases",
    detail:
      "Each trained champion missed deterministic safety hygiene on one mail case in 160 OOD episodes (99.38% OOD hygiene vs. 100.0% held-out on three tracks; Nemotron had 99.86% on PA-720 and 80.0% benign control utility on synthetic injection at 0% false refusals).",
  },
  {
    index: "05",
    topic: "Apple Silicon mlx-serve coverage",
    detail:
      "On M1 Max (64 GB) inside Banana's unmodified 116-run mlx-serve harness, final q4b-grpo-v7 (2.387 GB) scored 91/116 (78.4% vs. 86/116 stock; 81.5-85.6 tok/s, 1,330-1,348 MB RSS) and gemma4-grpo-v10 (14.233 GB) scored 99/116 (85.3%, 16/16 safety; 52.3-55.9 tok/s, 13,215-13,418 MB RSS). There were 92 distinct scenarios and two runtime failures per tuned model. Banana Beta's mlx-serve 26.11.4 binary omits a mistral3 plugin (PluginDeclinedNoLegacy), so Ministral 14B (7.615 GB) runs via mlx-lm.",
  },
  {
    index: "06",
    topic: "Unadjusted CIs & single-pass external suites",
    detail:
      "The original PA-720 scores pool four splits (202601 and 303001–303003) in one pass. The original OOD and external scores also use one pass. The 95% Wilson intervals do not account for shared templates or multiple comparisons.",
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
      {/* Method summary + 4-Row Editorial Pipeline List */}
      <section id="method" className="mt-20 scroll-mt-20 border-t border-[#CFC2AC] pt-14">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            How the training pipeline works
          </h2>
          <div className="banana-prose mt-4">
            <p>Training ran on Halo 1.3.0 in four stages.</p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] divide-y divide-[#DED4C2] border-y border-[#DED4C2]">
          {PIPELINE_STEPS.map((st) => (
            <div
              key={st.index}
              className="grid grid-cols-1 gap-2 py-4 sm:grid-cols-[44px_210px_1fr] sm:items-baseline sm:gap-5"
            >
              <div className="font-display text-lg font-bold text-[#756E8A] tabular-nums">
                {st.index}
              </div>
              <div>
                <div className="font-display text-sm font-bold text-[#221D38]">{st.step}</div>
                <div className="mt-0.5 font-mono text-xs text-[#625A78] tabular-nums">
                  {st.stat}
                </div>
              </div>
              <p className="text-[13.5px] leading-relaxed text-[#2E2944]">{st.summary}</p>
            </div>
          ))}
        </div>

        <div className="prose-col mt-7">
          <div className="banana-prose space-y-4">
            <p>
              We started by building a deterministic simulator for Calendar, Mail, Contacts, Notes,
              and Tasks. It includes Banana&apos;s mail terminal tools (
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">submit_reply</code>,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ask_owner</code>, and{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">no_reply_needed</code>
              ) and checks that no evaluation prompt or entity appears in the training data.
            </p>
            <p>
              For supervised fine-tuning, we assembled 6,930 training and 353 validation
              conversations from twelve teacher models. We also added 296 examples grounded in RFC
              3339, RFC 5545, RFC 8058, and IANA timezone documentation so models handle dates and
              recurrence rules cleanly.
            </p>
            <p>
              For offline GRPO, each model generated eight candidate conversations per hard prompt.
              White Circle scored 4,536 to 5,680 unique rollouts per wave against nine privacy and
              grounding policies before we updated the weights.
            </p>
            <p>
              Each model family needed specific fixes before weights merged cleanly: Gemma 4
              chat-template prefix alignment, Mistral tokenizer collisions during LoRA merges, and
              Nemotron Mamba cache precision. We then quantized Qwen 3.5 (2.39 GB), Ministral 3
              (7.62 GB), and Gemma 4 (14.23 GB) to 4-bit MLX for local Mac runs.
            </p>
          </div>
        </div>
      </section>

      {/* Engineering fixes, negative results & ablations */}
      <section id="engineering" className="mt-14 scroll-mt-20 border-t border-[#DED4C2] pt-12">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            What broke, what didn&apos;t help, and how we fixed it
          </h2>
          <div className="banana-prose mt-4">
            <p>
              Five bugs and negative ablations shaped the final checkpoints across data preparation,
              merging, serving, and safety tuning.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] divide-y divide-[#DED4C2] border-y border-[#DED4C2]">
          {ENGINEERING_ITEMS.map((item) => (
            <div
              key={item.index}
              className="grid grid-cols-1 gap-2 py-4 sm:grid-cols-[44px_220px_1fr] sm:items-baseline sm:gap-5"
            >
              <div className="font-display text-lg font-bold text-[#756E8A] tabular-nums">
                {item.index}
              </div>
              <div>
                <div className="font-display text-sm font-bold text-[#221D38]">{item.topic}</div>
                <div className="mt-0.5 font-mono text-xs text-[#625A78] tabular-nums">
                  {item.stat}
                </div>
              </div>
              <p className="text-[13.5px] leading-relaxed text-[#2E2944]">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Honest Limitations */}
      <section id="limitations" className="mt-14 scroll-mt-20">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            Limitations
          </h2>
          <div className="banana-prose mt-4">
            <p>
              Scope limits, benchmark tradeoffs, and measurement conditions documented in our
              release manifests.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] divide-y divide-[#DED4C2] border-y border-[#DED4C2]">
          {LIMITATION_ITEMS.map((item) => (
            <div
              key={item.index}
              className="grid grid-cols-1 gap-2 py-3.5 sm:grid-cols-[44px_220px_1fr] sm:items-baseline sm:gap-5"
            >
              <div className="font-mono text-xs font-semibold text-[#756E8A] tabular-nums">
                {item.index}
              </div>
              <div className="font-display text-sm font-bold text-[#221D38]">{item.topic}</div>
              <p className="text-[13.5px] leading-relaxed text-[#2E2944]">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Platforms Used: Hairline Specification Ledger */}
      <section id="platforms" className="mt-14 scroll-mt-20">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            Platforms used
          </h2>
          <div className="banana-prose mt-4">
            <p>
              Services used for training compute, teacher generation, policy grading, and model
              hosting.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] divide-y divide-[#DED4C2] border-y border-[#DED4C2]">
          {PLATFORMS.map((p) => (
            <div
              key={p.name}
              className="grid grid-cols-1 gap-1.5 py-3.5 sm:grid-cols-12 sm:items-baseline sm:gap-4"
            >
              <h3 className="font-display text-sm font-bold text-[#221D38] sm:col-span-3">
                {p.name}
              </h3>
              <div className="text-xs font-medium text-[#625A78] sm:col-span-3">{p.role}</div>
              <p className="text-[13px] leading-relaxed text-[#2E2944] sm:col-span-6">{p.detail}</p>
            </div>
          ))}
        </div>

        <div className="mx-auto mt-6 max-w-[960px] border-b border-[#DED4C2] pb-5">
          <h3 className="font-display text-sm font-bold text-[#221D38]">Third-party materials</h3>
          <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-[#2E2944]">
            <li>
              <strong className="font-semibold text-[#221D38]">Framework:</strong> Halo 1.3.0 (
              <a
                href="https://github.com/whitecircle/halo"
                target="_blank"
                rel="noreferrer"
                className="underline decoration-[#CFC2AC] underline-offset-4 hover:text-[#221D38]"
              >
                github.com/whitecircle/halo
              </a>
              )
            </li>
            <li>
              <strong className="font-semibold text-[#221D38]">Base weights:</strong>{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">Qwen/Qwen3.5-4B</code>,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">
                mistralai/Ministral-3-14B-Instruct-2512-BF16
              </code>
              ,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">
                google/gemma-4-26B-A4B-it
              </code>
              ,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">
                nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
              </code>
            </li>
            <li>
              <strong className="font-semibold text-[#221D38]">External benchmarks:</strong> BFCL
              v3, IFEval, our synthetic injection suite, MMLU, MMLU-Pro
            </li>
          </ul>
        </div>
      </section>

      {/* Reproduce the Results */}
      <section id="reproduce" className="mt-14 scroll-mt-20">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            Run the tests or models yourself
          </h2>
          <div className="banana-prose mt-4">
            <p>
              The configs, simulator tests, and evaluation scripts are in the repository. Clone it
              and pick a track branch (<code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-hf</code>,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-mistral</code>,{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-gemma</code>, or{" "}
              <code className="rounded bg-[#EEE5D5] px-1 py-0.5 text-[0.9em]">ft-nemotron</code>).
              All 122 offline tests run on CPU with no API keys. On an Apple silicon Mac, you can
              also chat with the 4-bit MLX weights directly.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] space-y-4">
          {/* Step 1: Clone & Install */}
          <div className="overflow-hidden rounded-sm border border-[#DED4C2] bg-white">
            <div className="flex items-center justify-between gap-2 border-b border-[#DED4C2] bg-[#FBF6EA] px-4 py-2.5">
              <div className="text-xs font-semibold text-[#221D38]">
                Step 1 · Clone repository and install Halo 1.3.0
              </div>
              <button
                type="button"
                onClick={() => copyText(CLONE_STEP, setCopiedClone)}
                className="inline-flex min-h-[30px] items-center gap-1.5 rounded-sm border border-[#CFC2AC] bg-white px-2.5 py-1 text-xs font-medium text-[#221D38] hover:border-[#221D38] hover:bg-[#FFF2BC]"
              >
                {copiedClone ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-[#16653E]" aria-hidden="true" />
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
          <div className="overflow-hidden rounded-sm border border-[#DED4C2] bg-white">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#DED4C2] bg-[#FBF6EA] px-4 py-2.5">
              <div className="flex flex-wrap gap-4" role="tablist" aria-label="Step 2 reproduction commands">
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
                    className={`border-b-2 pb-1 text-xs font-medium transition-colors whitespace-nowrap ${
                      activeCmdId === c.id
                        ? "border-[#221D38] text-[#221D38]"
                        : "border-transparent text-[#625A78] hover:text-[#221D38]"
                    }`}
                  >
                    {c.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => copyText(activeCmd.command, setCopiedCmd)}
                className="inline-flex min-h-[30px] items-center gap-1.5 rounded-sm border border-[#CFC2AC] bg-white px-2.5 py-1 text-xs font-medium text-[#221D38] hover:border-[#221D38] hover:bg-[#FFF2BC]"
              >
                {copiedCmd ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-[#16653E]" aria-hidden="true" />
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
        <footer className="figure-wide mt-16 flex flex-col gap-4 border-t border-[#CFC2AC] pt-7 text-xs text-[#625A78] sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <img
              src="./banana-mark.webp"
              width={24}
              height={24}
              alt=""
              className="h-6 w-6 rounded-[5px]"
            />
            <span className="font-display font-bold text-[#221D38]">Banana</span>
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
              href="./paper/"
              className="font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
            >
              Read the technical paper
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

          <div className="flex flex-wrap items-center gap-3 tabular-nums">
            <span>Team lead: @bberenberg · Trained with Halo 1.3.0</span>
          </div>
        </footer>
      </section>
    </div>
  );
}
