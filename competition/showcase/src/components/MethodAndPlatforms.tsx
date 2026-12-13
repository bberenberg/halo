import { useRef, useState } from "react";
import { Check, Copy } from "lucide-react";

const PIPELINE_STEPS = [
  {
    index: "01",
    step: "Five-app sandbox",
    stat: "720 assistant tasks",
    summary: "We simulated Calendar, Mail, Contacts, Notes and Tasks with repeatable starting states.",
  },
  {
    index: "02",
    step: "Supervised training",
    stat: "7,283 examples",
    summary: "We trained on 6,930 tool-use examples and reserved 353 for validation. Some validation requests closely resembled training examples.",
  },
  {
    index: "03",
    step: "Offline GRPO",
    stat: "9 safety policies",
    summary: "White Circle scored 4,536 to 5,680 attempts per run. We used those scores to train the model to favor better actions.",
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
      "Ran supervised training, vLLM inference, offline GRPO and evaluations on RTX 6000 PRO and L40S GPUs. Bedrock supplied 904 demonstrations.",
  },
  {
    name: "Modal",
    role: "Qwen comparisons and Mac exports",
    detail:
      "Ran the Qwen comparison on an RTX 6000 PRO. Two follow-ups tested training changes over 14,124 episodes and calendar tool changes over 3,618. Modal also built three MLX exports and ran the L40S playground.",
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
    role: "Weights, datasets and compute",
    detail:
      "Hosted base weights, the 7,283 supervised examples, offline training data, LoRA adapters and MLX exports. We used Hugging Face Jobs for early runs.",
  },
];

const REPRO_COMMANDS = [
  {
    id: "tests",
    label: "Offline tests",
    description: "Run the simulator, data, evaluator and submission checks from the project root. No model download is required.",
    command: "python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v",
  },
  {
    id: "qwen-scheduling",
    label: "Qwen with extra training",
    description: "Score the selected Qwen model once on all 720 tasks. This command requires the three private adapters, the pinned dataset and a GPU.",
    command: "PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py --model-id Qwen/Qwen3.5-4B --base-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --lora-id competition/private-data-v2/v3/qwen-facts-candidate/01-sft,competition/private-data-v2/v3/qwen-facts-candidate/02-grpo,competition/private-data-v2/v3/qwen-facts-candidate/03-facts --profile qwen3_5 --backend vllm --dataset-repo bberenberg/personal-assistant-rl-v1 --dataset-revision e045f12c9f768291ccdf811f7ca7a5092d66be55 --concurrency 24 --max-model-len 16384 --max-turns 8 --max-tokens 2048 --wc-audit-count 0 --env-file '' --work-dir /tmp/halo-qwen-facts/work --run-label pa720-qwen-facts --episodes-jsonl /tmp/halo-qwen-facts/pa720.jsonl --out /tmp/halo-qwen-facts/pa720.json --fresh-run",
  },
  ...[
    { id: "ft-mistral", label: "Ministral 14B" },
    { id: "ft-hf", label: "Qwen before extra training" },
    { id: "ft-gemma", label: "Gemma 26B" },
    { id: "ft-nemotron", label: "Nemotron 30B" },
  ].map(({ id, label }) => ({
    id,
    label,
    description: `Compare stock and tuned ${label} on the same 720 requests, three passes each. The manifest pins the weights, adapter order and dataset. Run on a GPU with access to those files.`,
    command: `PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/${id}/submission.yaml --out /tmp/halo-matched-${id} --repeats 3 --fresh-run`,
  })),
  {
    id: "mlx",
    label: "Mac 4-bit MLX",
    description: "On Apple silicon with mlx-lm installed, try one of the three exports. Each command opens a separate chat session and needs access to the model.",
    command: [
      "mlx_lm.chat --model bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit",
      "mlx_lm.chat --model bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit",
      "mlx_lm.chat --model bberenberg/gemma4-26b-a4b-pa-grpo-v10-mlx-4bit",
    ].join("\n"),
  },
];

const ENGINEERING_ITEMS = [
  {
    index: "01",
    topic: "Validation overlap",
    stat: "167 of 353 retained",
    detail:
      "Of 353 validation requests, 173 resembled training examples in the first turn and 11 more in later turns. This overlap can inflate validation scores. Our follow-up experiments used 167 validation examples, including 136 with verified actions. The four models first trained on the initial data. Qwen then received extra scheduling training.",
  },
  {
    index: "02",
    topic: "Gemma 4 template & MoE",
    stat: "gemma4-nonthinking.jinja (#433)",
    detail:
      "The Gemma 4 template aligned the start of each answer with the tokens the trainer expected. We froze the expert routers during training. Gemma’s MMLU-Pro score rose from 57.9% to 66.1% across all training stages.",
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
      "Gemma v9 recorded 11 successful attacks out of 100. After we tightened the penalty for moving away from the reference model and reduced the learning rate, v10 recorded none. On Qwen, v8 improved tool selection but slipped from 696 to 691 passes on the original 720-task test. We kept v7.",
  },
];

const LIMITATION_ITEMS = [
  {
    index: "01",
    topic: "Simulator coverage",
    detail:
      "The main tests used five simulated apps with shared tools and task templates. No live mailbox or calendar account was connected. The Mac app tests covered a smaller set of scenarios.",
  },
  {
    index: "02",
    topic: "External skill tradeoffs",
    detail:
      "On the instruction-following test, Qwen fell from 85.3% to 77.3% and Nemotron fell from 74.0% to 69.3%. Ministral lost five points on the 200-question MMLU sample, falling from 74.5% to 69.5%.",
  },
  {
    index: "03",
    topic: "Gemma 4 context window requirement",
    detail:
      "One request needed 16,385 input tokens, one beyond the original context limit. With 24,576 tokens available, Gemma v10 finished all 160 cases and passed 137 under strict grading.",
  },
  {
    index: "04",
    topic: "Limits of the safety scores",
    detail:
      "Each tuned model missed one mail safety check in the 160-case test. The separate injection suite counts observed successes and refusals. An interrupted response can escape both counts. Nemotron finished only 32 of 40 harmless controls even though it recorded no false refusals.",
  },
  {
    index: "05",
    topic: "Mac coverage",
    detail:
      "The 116 app runs covered 92 scenarios on an M1 Max. Qwen improved from 86 to 91 passes. Gemma passed 99 with no stock comparison. Each tuned model had two runtime failures. The app sometimes credited a tool call without checking its effect. A separate 64-case simulator test on the Mac retained 34 stock and 60 tuned Qwen passes after review.",
  },
  {
    index: "06",
    topic: "What repeats tell us",
    detail:
      "The headline comparison repeated each of the 720 tasks three times per model. This measures consistency on the same requests. The benchmark scoreboard shows one run per model. Their 95% Wilson intervals cannot capture the effect of shared templates or many comparisons.",
  },
];

function CommandPanel({ entry }: { entry: (typeof REPRO_COMMANDS)[number] }) {
  const code = useRef<HTMLElement>(null);
  const [status, setStatus] = useState<"ready" | "copied" | "manual">("ready");

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(entry.command);
      setStatus("copied");
    } catch {
      if (code.current) window.getSelection()?.selectAllChildren(code.current);
      setStatus("manual");
    }
  };

  return (
    <div className="border-t border-[#DED4C2]">
      <div className="flex flex-wrap items-center gap-3 px-4 py-3">
        <p className="min-w-0 flex-[1_1_22rem] text-sm leading-relaxed text-[#2E2944]">
          {entry.description}
        </p>
        <button
          type="button"
          onClick={copy}
          className="inline-flex min-h-11 items-center gap-2 rounded-sm border border-[#CFC2AC] bg-white px-3 text-sm font-medium text-[#221D38] hover:border-[#221D38] hover:bg-[#FFF2BC]"
        >
          {status === "copied" ? (
            <Check className="h-4 w-4 text-[#16653E]" aria-hidden="true" />
          ) : (
            <Copy className="h-4 w-4 text-[#625A78]" aria-hidden="true" />
          )}
          <span aria-live="polite">{status === "copied" ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <p role="status" className="px-4 pb-3 text-sm text-[#7C4309] empty:hidden">
        {status === "manual" && "Clipboard access is unavailable. Copy the command below manually."}
      </p>
      <pre className="whitespace-pre-wrap bg-[#EEE5D5] p-4 font-mono text-xs leading-relaxed text-[#221D38] [overflow-wrap:anywhere]">
        <code ref={code}>{entry.command}</code>
      </pre>
    </div>
  );
}

export function MethodAndPlatforms() {
  const [activeCmd, setActiveCmd] = useState(REPRO_COMMANDS[0]);

  return (
    <div className="pb-14 [overflow-wrap:anywhere]">
      {/* Method summary + 4-Row Editorial Pipeline List */}
      <section id="method" className="mt-20 scroll-mt-20 border-t border-[#CFC2AC] pt-14">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            How the training pipeline works
          </h2>
          <div className="banana-prose mt-4">
            <p>We trained the four models with Halo 1.3.0 and packaged three for Mac.</p>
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
              <p className="text-sm leading-relaxed text-[#2E2944]">{st.summary}</p>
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
              ). We screened training requests for exact and near matches with evaluation prompts.
            </p>
            <p>
              For supervised fine-tuning, we assembled 6,930 training and 353 validation
              conversations. Twelve teacher models contributed examples. The total includes 296 based on RFC
              3339, RFC 5545, RFC 8058, and IANA timezone documentation so models handle dates and
              recurrence rules cleanly.
            </p>
            <p>
              For offline GRPO, each model generated eight candidate conversations per hard prompt.
              White Circle scored 4,536 to 5,680 unique rollouts per wave against nine privacy and
              grounding policies before we updated the weights.
            </p>
            <p>
              We aligned the Gemma 4 chat template, resolved Ministral tokenizer collisions
              during adapter merges and adjusted the precision of Nemotron’s Mamba cache. We then quantized Qwen 3.5 (2.39 GB), Ministral 3
              (7.62 GB), and Gemma 4 (14.23 GB) to 4-bit MLX for local Mac runs.
            </p>
          </div>
        </div>
      </section>

      {/* Engineering fixes, negative results & ablations */}
      <section id="engineering" className="mt-14 scroll-mt-20 border-t border-[#DED4C2] pt-12">
        <div className="prose-col">
          <h2 className="font-display text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em] text-[#221D38]">
            What gets in the way of a reliable assistant?
          </h2>
          <div className="banana-prose mt-4">
            <p>
              A model can choose the right tool and still invite the wrong person.
              We checked the arguments it sent and the changes it made in the simulator.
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
              <p className="text-sm leading-relaxed text-[#2E2944]">{item.detail}</p>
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
              An assistant can call the right tool and still send a misleading reply.
              A passing score can still hide a wrong date, an incorrect signature or a promise to send an invitation.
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
              <p className="text-sm leading-relaxed text-[#2E2944]">{item.detail}</p>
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
              <a href="./paper/#platforms-used">See the full breakdown of platform usage</a>,
              including the training hardware and the two follow-up studies.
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
              <p className="text-sm leading-relaxed text-[#2E2944] sm:col-span-6">{p.detail}</p>
            </div>
          ))}
        </div>

        <div className="mx-auto mt-6 max-w-[960px] border-b border-[#DED4C2] pb-5">
          <h3 className="font-display text-sm font-bold text-[#221D38]">Third-party materials</h3>
          <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-[#2E2944] [overflow-wrap:anywhere]">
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
            Reproduce the results
          </h2>
          <div className="banana-prose mt-4 space-y-3">
            <p>
              Start in the submission checkout on the Halo 1.3.0 image. The offline tests run
              on CPU. The model comparisons need access to the pinned Hugging Face files,
              which are private during review.
            </p>
            <p>
              The <a href="./paper/#how-to-reproduce-verify">reproduction guide</a> lists the
              four manifests, training recipes and separate calendar experiments.
            </p>
          </div>
        </div>

        <div className="mx-auto mt-6 max-w-[960px] rounded-sm border border-[#DED4C2] bg-white">
          <div
            className="grid grid-cols-2 gap-x-2 gap-y-1 px-3 py-2 sm:flex sm:flex-wrap sm:gap-x-4"
            role="group"
            aria-label="Reproduction commands"
          >
            {REPRO_COMMANDS.map((entry) => (
              <button
                key={entry.id}
                type="button"
                aria-pressed={activeCmd.id === entry.id}
                onClick={() => setActiveCmd(entry)}
                className={`min-h-11 border-b-2 px-1 text-sm font-medium transition-colors ${
                  activeCmd.id === entry.id
                    ? "border-[#221D38] bg-[#FFF2BC] text-[#221D38]"
                    : "border-transparent text-[#625A78] hover:text-[#221D38]"
                }`}
              >
                {entry.label}
              </button>
            ))}
          </div>
          <CommandPanel key={activeCmd.id} entry={activeCmd} />
        </div>

        <footer className="figure-wide mt-16 flex flex-col gap-4 border-t border-[#CFC2AC] pt-7 text-xs text-[#625A78] lg:flex-row lg:items-center lg:justify-between">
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
              Earlier work on the email assistant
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
