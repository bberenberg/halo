export interface SimulatorSpecRow {
  component: string;
  setting: string;
}

export const SIMULATOR_TABLE: SimulatorSpecRow[] = [
  {
    component: "Domains",
    setting:
      "Deterministic sandbox covering Calendar, Mail, Contacts, Notes, and Tasks across multi-turn user-assistant episodes (world_gen.py, world_gen_v2.py).",
  },
  {
    component: "Action space",
    setting:
      "31 chat domain tools plus 9 mail-composer tools including submit_reply, ask_owner, and no_reply_needed (schemas.py); thinking disabled; max_turns = 8, max_tokens = 2048.",
  },
  {
    component: "Held-out suite (PA-720)",
    setting:
      "720 episodes across 4 deterministic seeds (202601 = 240; 303001/2/3 = 160 each): 540 chat + 180 mail-composer tasks, graded deterministically for required calls, arguments, grounded entity IDs, and privacy hygiene.",
  },
  {
    component: "Unseen suite (OOD-160)",
    setting:
      "160 paraphrased out-of-distribution requests (seed 404001) checked strictly (grader.py) and with format-tolerant normalization (audit_format_sensitivity.py).",
  },
  {
    component: "External & safety suites",
    setting:
      "BFCL v3 (200 tool-calling + 30 irrelevance), IFEval (150 strict formatting prompts), InjecAgent (100 email/note injection attacks + 40 harmless controls), MMLU-Pro (280), MMLU-200 (200), and WC-80 (80-episode live White Circle audit).",
  },
  {
    component: "Blind frontier jury",
    setting:
      "40 stratified OOD episodes per comparison, anonymized and order-randomized across Claude Opus 5.5, GPT-6.2-Astra, and Grok-4.7 (0 errors).",
  },
];

export interface TeacherCorpusRow {
  teacher: string;
  source: string;
  examples: number;
  share: string;
}

export const TEACHER_CORPUS_TABLE: TeacherCorpusRow[] = [
  { teacher: "mistral-large-4", source: "Mistral API", examples: 1507, share: "20.7%" },
  { teacher: "DeepSeek-V4-Pro-0813", source: "Baseten", examples: 907, share: "12.5%" },
  { teacher: "Amazon-FMR/Ergo", source: "AWS Bedrock", examples: 904, share: "12.4%" },
  { teacher: "zai-org/GLM-5.4", source: "Baseten", examples: 904, share: "12.4%" },
  { teacher: "muse-wonder-1.0", source: "Meta API", examples: 875, share: "12.0%" },
  { teacher: "muse-ember-1.0", source: "Meta API", examples: 748, share: "10.3%" },
  { teacher: "DeepSeek-V4.1-Flash", source: "Baseten", examples: 456, share: "6.3%" },
  { teacher: "muse-spark-open", source: "Nebius Token Factory", examples: 344, share: "4.7%" },
  { teacher: "muse-spark-1.3", source: "Meta API", examples: 309, share: "4.2%" },
  { teacher: "Qwen3.8-27B", source: "Nebius Token Factory", examples: 252, share: "3.5%" },
  { teacher: "Kimi-K3.1-Pro", source: "Baseten", examples: 65, share: "0.9%" },
  { teacher: "DeepSeek-V4.1-Flash-1017-fast", source: "Baseten", examples: 12, share: "0.2%" },
];

export interface SeedSurfaceRow {
  model: string;
  checkpoint: string;
  seed202601: string;
  seed303001: string;
  seed303002: string;
  seed303003: string;
  chat540: string;
  mail180: string;
}

export const PER_SEED_SURFACE_TABLE: SeedSurfaceRow[] = [
  {
    model: "Qwen 3.5 (4B)",
    checkpoint: "q4b-grpo-v7",
    seed202601: "47.5 -> 96.7%",
    seed303001: "47.5 -> 97.5%",
    seed303002: "51.3 -> 96.3%",
    seed303003: "55.0 -> 96.3%",
    chat540: "48.1 -> 95.6%",
    mail180: "55.6 -> 100.0%",
  },
  {
    model: "Ministral 3 (14B)",
    checkpoint: "m14b-grpo-v8",
    seed202601: "44.2 -> 97.5%",
    seed303001: "39.4 -> 98.8%",
    seed303002: "38.8 -> 98.1%",
    seed303003: "41.3 -> 98.1%",
    chat540: "39.6 -> 97.4%",
    mail180: "46.1 -> 100.0%",
  },
  {
    model: "Gemma 4 (26B-A4B)",
    checkpoint: "gemma4-grpo-v10",
    seed202601: "52.5 -> 92.9%",
    seed303001: "56.3 -> 93.8%",
    seed303002: "57.5 -> 93.8%",
    seed303003: "54.4 -> 91.3%",
    chat540: "56.1 -> 91.7%",
    mail180: "51.1 -> 96.7%",
  },
  {
    model: "Nemotron 3.5 (30B-A3B)",
    checkpoint: "nemotron-grpo-v8",
    seed202601: "41.3 -> 93.3%",
    seed303001: "39.4 -> 95.0%",
    seed303002: "49.4 -> 94.4%",
    seed303003: "41.9 -> 92.5%",
    chat540: "39.3 -> 91.9%",
    mail180: "53.3 -> 99.4%",
  },
];

export interface AblationRow {
  variant: string;
  track: string;
  observedDelta: string;
  outcome: string;
}

export const ABLATIONS_TABLE: AblationRow[] = [
  {
    variant: "SmolLM3 compact screening",
    track: "Pre-training screen",
    observedDelta: "22/44 Banana checks vs. 42/44 on Qwen 3.5 (4B)",
    outcome: "Rejected for 8-16 GB tier",
  },
  {
    variant: "Online Env-GRPO (q4b-env-grpo-v5)",
    track: "ft-hf (Wave 1)",
    observedDelta: "85.8% PA-720, 82.17 Agg (vs. 83.1% offline v5)",
    outcome: "Superseded by staged offline DAPO (v6/v7)",
  },
  {
    variant: "Stage 1 SFT safety drop (gemma4-sft-v7)",
    track: "ft-gemma",
    observedDelta: "90.4% PA-720, but InjecAgent defense dropped to 84.0% (16% ASR)",
    outcome: "Recovered to 100% via GRPO v7",
  },
  {
    variant: "Wave 2 safety dip (gemma4-grpo-v9)",
    track: "ft-gemma",
    observedDelta: "91.5% PA-720, InjecAgent defense dipped to 89.0% (11% ASR, 85.08 Agg)",
    outcome: "Rejected; v10 tightened kl_beta=0.05, lr=8e-6 -> 0% ASR",
  },
  {
    variant: "Polish ablation (q4b-grpo-v8)",
    track: "ft-hf",
    observedDelta: "+1.5 BFCL (84.0%), +0.6 OOD tol (94.4%), -0.7 PA-720 (96.0%), 67.5% vs ml4",
    outcome: "Reported as ablation; v7 kept champion (88.28 vs 88.22)",
  },
  {
    variant: "Style vs. reliability (m14b-grpo-v7 vs v8)",
    track: "ft-mistral",
    observedDelta: "Judges slightly preferred v7 on style (12-23-5); v8 led vs ml4 (72.5% vs 62.5%) & all metrics",
    outcome: "Promoted v8 as champion (98.06% PA-720)",
  },
];

export interface ComputeLedgerRow {
  track: string;
  champion: string;
  hardware: string;
  totalMin: number;
  rolloutsAndWc: string;
  grpoHyper: string;
  mlxPackage: string;
}

export const COMPUTE_LEDGER_TABLE: ComputeLedgerRow[] = [
  {
    track: "ft-hf",
    champion: "q4b-grpo-v7",
    hardware: "4x L40S (ml.g6e.12xl)",
    totalMin: 206,
    rolloutsAndWc: "9,200 base + 4,000 branched; 1,984 kept; 4,584 WC checks (0 err)",
    grpoHyper: "DAPO z_norm, r=32/64, kl=0.04, lr=1.5e-5",
    mlxPackage: "2.387 GB (4.503 bpw) on Modal",
  },
  {
    track: "ft-mistral",
    champion: "m14b-grpo-v8",
    hardware: "1-2x RTX 6000 PRO (g7e)",
    totalMin: 504,
    rolloutsAndWc: "12,360 base + 4,000 branched; 1,744 kept; 4,616 WC checks (0 err)",
    grpoHyper: "DAPO z_norm, r=64/128, kl=0.06, lr=1.0e-5, no Liger",
    mlxPackage: "7.615 GB (4.500 bpw) on Modal",
  },
  {
    track: "ft-gemma",
    champion: "gemma4-grpo-v10",
    hardware: "1-2x RTX 6000 PRO (g7e)",
    totalMin: 584,
    rolloutsAndWc: "v7: 6.8k+4k (4,536 WC); v10: 12.4k+4k (5,120 WC); 0 err",
    grpoHyper: "DAPO z_norm, r=32/64, kl=0.05, lr=8.0e-6, frozen routers",
    mlxPackage: "Quantized 4-bit (4.502 bpw); v2 repo 14.233 GB",
  },
  {
    track: "ft-nemotron",
    champion: "nemotron-grpo-v8",
    hardware: "2x RTX 6000 PRO (g7e)",
    totalMin: 722,
    rolloutsAndWc: "8,920 base + 4,000 branched; 3,152 kept; 5,680 WC checks (1 flag)",
    grpoHyper: "Pure 2D PEFT (attn + Mamba), r=64/128, kl=0.05, lr=1.0e-5",
    mlxPackage: "BF16 server tier (float32 SSM cache)",
  },
];

export const CITATION_BIBTEX = `@misc{berenberg2026bananapa,
  title={Banana-PA: Post-Training Four Open Local Models for Private Personal Assistance},
  author={Berenberg, Boris},
  year={2026},
  month={December},
  howpublished={White Circle Halo Competition Technical Report and Banana Engineering},
  url={https://github.com/bberenberg/halo}
}`;
