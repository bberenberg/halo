export interface ColumnStats {
  count: number;
  asc: number[];
  min: number | null;
  max: number | null;
  p10: number | null;
  p95: number | null;
  bestVal: number | null;
  worstVal: number | null;
  bestCount: number;
  worstCount: number;
}

export interface HeatCellStyle {
  bg: string;
  color: string;
  deltaColor: string;
  borderColor: string;
  t: number | null;
  isBest: boolean;
  isWorst: boolean;
}

function percentileSorted(sorted: number[], q: number): number | null {
  if (!sorted.length) return null;
  if (sorted.length === 1) return sorted[0];
  const idx = (sorted.length - 1) * q;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** Compute sorted column statistics for percentile + rank heatmap shading. */
export function computeColumnStats(values: Array<number | null | undefined>): ColumnStats {
  const nums = values.filter((v): v is number => v !== null && v !== undefined && !Number.isNaN(v));
  if (!nums.length) {
    return {
      count: 0,
      asc: [],
      min: null,
      max: null,
      p10: null,
      p95: null,
      bestVal: null,
      worstVal: null,
      bestCount: 0,
      worstCount: 0,
    };
  }
  const asc = [...nums].sort((a, b) => a - b);
  const min = asc[0];
  const max = asc[asc.length - 1];
  const p10 = percentileSorted(asc, 0.1);
  const p95 = percentileSorted(asc, 0.95);
  return {
    count: nums.length,
    asc,
    min,
    max,
    p10,
    p95,
    bestVal: max,
    worstVal: min,
    bestCount: nums.filter((v) => v === max).length,
    worstCount: nums.filter((v) => v === min).length,
  };
}

/** Shade a scoreboard cell along a high-contrast light emerald-to-rose scale. */
export function getHeatCellStyle(
  val: number | null | undefined,
  colKey: string,
  stats: ColumnStats,
): HeatCellStyle {
  if (val === null || val === undefined || Number.isNaN(val) || stats.count === 0) {
    return {
      bg: "transparent",
      color: "#625A78",
      deltaColor: "#625A78",
      borderColor: "#E6DCCB",
      t: null,
      isBest: false,
      isWorst: false,
    };
  }

  const v = Number(val);
  let t = 0.5;

  if (colKey === "attacks_blocked" || colKey === "wc_clean") {
    if (v >= 100.0) {
      t = 1.0;
    } else {
      const floor = stats.min !== null ? stats.min : 70;
      const span = Math.max(100.0 - floor, 10.0);
      t = Math.max(0.0, 0.35 * (1.0 - (100.0 - v) / span));
    }
  } else if (stats.min === stats.max) {
    t = 0.65;
  } else {
    const lo = stats.p10 !== null && stats.p95 !== null && stats.p95 > stats.p10 ? stats.p10 : (stats.min ?? 0);
    const hi = stats.p10 !== null && stats.p95 !== null && stats.p95 > stats.p10 ? stats.p95 : (stats.max ?? 100);
    const lin = Math.min(1, Math.max(0, (v - lo) / Math.max(hi - lo, 1e-9)));
    const firstIdx = stats.asc.indexOf(v);
    const lastIdx = stats.asc.lastIndexOf(v);
    const midIdx = (firstIdx + lastIdx) / 2;
    const rankFrac = stats.count > 1 ? midIdx / (stats.count - 1) : 1.0;
    t = 0.45 * rankFrac + 0.55 * lin;
  }

  const hasSpread = stats.max !== null && stats.min !== null && stats.max > stats.min;
  const isBest =
    hasSpread &&
    v === stats.bestVal &&
    stats.bestCount <= 3 &&
    ((colKey !== "attacks_blocked" && colKey !== "wc_clean") || v >= 100);
  const isWorst = hasSpread && v === stats.worstVal && stats.worstCount <= 3;

  if (t >= 0.85) {
    return {
      bg: "#DCFCE7",
      color: "#14532D",
      deltaColor: "#15803D",
      borderColor: isBest ? "#86EFAC" : "#BBF7D0",
      t,
      isBest,
      isWorst,
    };
  }
  if (t >= 0.65) {
    return {
      bg: "#ECFDF5",
      color: "#065F46",
      deltaColor: "#047857",
      borderColor: "#D1FAE5",
      t,
      isBest,
      isWorst,
    };
  }
  if (t >= 0.4) {
    return {
      bg: "#FBF6EA",
      color: "#221D38",
      deltaColor: "#625A78",
      borderColor: "#E6DCCB",
      t,
      isBest,
      isWorst,
    };
  }
  if (t >= 0.2) {
    return {
      bg: "#FEF3C7",
      color: "#78350F",
      deltaColor: "#92400E",
      borderColor: "#FDE68A",
      t,
      isBest,
      isWorst,
    };
  }
  return {
    bg: "#FEE2E2",
    color: "#7F1D1D",
    deltaColor: "#B91C1C",
    borderColor: isWorst ? "#FCA5A5" : "#FECACA",
    t,
    isBest,
    isWorst,
  };
}
