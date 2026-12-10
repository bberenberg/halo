import { formatRunName } from "./aggregate";

export interface ProportionCI {
  k: number;
  n: number;
  rate: number;
  lower: number;
  upper: number;
}

export interface ModelFootprint {
  track: "ft-hf" | "ft-mistral" | "ft-gemma" | "ft-nemotron";
  name: string;
  params: string;
  macTier: string;
  residentRamGb: number;
  ramCapacityGb: number;
  mlxGb: number | null;
  mlxNote: string;
}

export const MODEL_FOOTPRINTS: Record<ModelFootprint["track"], ModelFootprint> = {
  "ft-hf": {
    track: "ft-hf",
    name: "Qwen 3.5 (4B)",
    params: "4B dense",
    macTier: "8-16 GB Mac",
    residentRamGb: 4.0,
    ramCapacityGb: 16,
    mlxGb: 2.39,
    mlxNote: "2.387 GB 4-bit MLX (4.503 bpw)",
  },
  "ft-mistral": {
    track: "ft-mistral",
    name: "Ministral 3 (14B)",
    params: "14B dense",
    macTier: "16-24 GB Mac",
    residentRamGb: 9.2,
    ramCapacityGb: 24,
    mlxGb: 7.62,
    mlxNote: "7.615 GB 4-bit MLX (4.500 bpw)",
  },
  "ft-gemma": {
    track: "ft-gemma",
    name: "Gemma 4 (26B)",
    params: "26B MoE (4B active)",
    macTier: "32 GB+ Mac",
    residentRamGb: 15.4,
    ramCapacityGb: 32,
    mlxGb: 14.23,
    mlxNote: "Quantized 4-bit (4.502 bpw; v2 repo 14.233 GB)",
  },
  "ft-nemotron": {
    track: "ft-nemotron",
    name: "Nemotron 3.5 (30B)",
    params: "30B Hybrid (3B active)",
    macTier: "32 GB+ Mac",
    residentRamGb: 17.5,
    ramCapacityGb: 32,
    mlxGb: null,
    mlxNote: "BF16 server tier (Bolt 9B on 24 GB Macs)",
  },
};

const DEFAULT_Z_95 = 1.959963984540054;

/** Compute two-sided Wilson score confidence interval (returned in 0-100 percentages). */
export function wilsonInterval(
  k: number,
  n: number,
  z = DEFAULT_Z_95
): ProportionCI {
  if (!Number.isFinite(n) || n <= 0) {
    return { k: 0, n: 0, rate: 0, lower: 0, upper: 0 };
  }
  const safeN = Math.max(0, n);
  const safeK = Math.max(0, Math.min(safeN, Number.isFinite(k) ? k : 0));
  const p = safeK / safeN;
  const z2 = z * z;
  const denom = 1 + z2 / safeN;
  const center = (p + z2 / (2 * safeN)) / denom;
  const halfWidth =
    (z * Math.sqrt((p * (1 - p)) / safeN + z2 / (4 * safeN * safeN))) / denom;
  const lowerFrac = safeK === 0 ? 0 : Math.max(0, center - halfWidth);
  const upperFrac = safeK === safeN ? 1 : Math.min(1, center + halfWidth);
  return {
    k: safeK,
    n: safeN,
    rate: 100 * p,
    lower: 100 * lowerFrac,
    upper: 100 * upperFrac,
  };
}

/** Format a Wilson confidence interval as "[lo, hi]%". */
export function formatWilsonBracket(ci: ProportionCI, decimals = 1): string {
  return `[${ci.lower.toFixed(decimals)}, ${ci.upper.toFixed(decimals)}]%`;
}

/** Format exact fraction, percentage, and 95% Wilson CI together. */
export function formatCountAndCI(k: number, n: number, decimals = 1): string {
  const ci = wilsonInterval(k, n);
  return `${ci.k}/${ci.n} (${ci.rate.toFixed(decimals)}%, 95% CI ${ci.lower.toFixed(decimals)}-${ci.upper.toFixed(decimals)}%)`;
}

/** Parse "W-T-L" summary strings into counts and total pairs. */
export function parseWtlCounts(wtl: string): {
  w: number;
  t: number;
  l: number;
  total: number;
} {
  const parts = String(wtl ?? "")
    .split("-")
    .map((x) => {
      const n = Number(x.trim());
      return Number.isFinite(n) ? n : 0;
    });
  const w = parts[0] ?? 0;
  const t = parts[1] ?? 0;
  const l = parts[2] ?? 0;
  return { w, t, l, total: w + t + l };
}

export interface SingleJudgeStat {
  judge: string;
  w: number;
  t: number;
  l: number;
  nl: string;
}

export function parsePerJudgeSummary(summary: string): SingleJudgeStat[] {
  return String(summary ?? "")
    .split("|")
    .map((chunk) => chunk.trim())
    .map((chunk) => {
      const m = chunk.match(/^([^:]+):\s*(\d+)-(\d+)-(\d+)\s*\(([^)]+)\)$/);
      if (!m) return null;
      return {
        judge: m[1].trim(),
        w: Number(m[2]),
        t: Number(m[3]),
        l: Number(m[4]),
        nl: m[5].trim(),
      };
    })
    .filter((x): x is SingleJudgeStat => x !== null);
}

export function parseJudgeAxes(axes: string): Array<{ label: string; score: string }> {
  const parts = String(axes ?? "")
    .split("·")
    .map((s) => s.trim());
  const labels = ["Task", "Tools", "Clarity", "Safety"];
  if (parts.length !== 4) return [];
  return labels.map((label, idx) => ({ label, score: parts[idx] }));
}

export function formatMatchupTitle(name: string): string {
  const parts = String(name ?? "").split(" vs ");
  if (parts.length !== 2) return name;
  return `${formatRunName(parts[0])} vs. ${formatRunName(parts[1])}`;
}
