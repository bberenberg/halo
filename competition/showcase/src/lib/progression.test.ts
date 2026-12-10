import { describe, expect, it } from "vitest";
import showcaseJson from "../../public/showcase_data.json";
import type { ShowcaseData } from "../types/showcase";
import { DEFAULT_WEIGHTS } from "./aggregate";
import {
  METRIC_OPTIONS,
  STAGE_ORDER,
  buildAttackMatrixRows,
  buildProgressionLineData,
  buildQuadrantTracks,
  formatPct,
  getAttackBand,
} from "./progression";

const data = showcaseJson as ShowcaseData;

describe("progression chart domains and transforms", () => {
  it("gives every continuous metric uniform rounded Y-axis ticks bounding all points", () => {
    for (const spec of METRIC_OPTIONS) {
      if (spec.key === "attacks_blocked") continue;

      const rows = buildProgressionLineData(
        data.progressions,
        spec.key,
        DEFAULT_WEIGHTS,
        data.aggregate_spec.asr_penalty_mult
      );
      expect(rows).toHaveLength(STAGE_ORDER.length);
      expect(rows[0].stage).toBe("Original");

      const values = rows.flatMap((row) =>
        [row["ft-hf"], row["ft-mistral"], row["ft-gemma"], row["ft-nemotron"]].filter(
          (v): v is number => v !== null
        )
      );
      expect(Math.min(...values)).toBeGreaterThanOrEqual(spec.domain[0]);
      expect(Math.max(...values)).toBeLessThanOrEqual(spec.domain[1]);

      const diffs = spec.ticks.slice(1).map((tick, idx) => tick - spec.ticks[idx]);
      expect(new Set(diffs).size).toBe(1);
    }
  });

  it("builds the 4-lane attack-defense matrix with clean, warn, fail, and unrun bands", () => {
    const matrix = buildAttackMatrixRows(data.progressions);
    expect(matrix.map((row) => row.track)).toEqual([
      "ft-hf",
      "ft-mistral",
      "ft-gemma",
      "ft-nemotron",
    ]);

    const gemma = matrix.find((row) => row.track === "ft-gemma")!;
    const v7 = gemma.cells.find((c) => c.stage === "SFT v7")!;
    const v9 = gemma.cells.find((c) => c.stage === "GRPO v9")!;
    const v10 = gemma.cells.find((c) => c.stage === "GRPO v10")!;
    expect(v7).toMatchObject({ blocked: 84, failed: 16, band: "fail" });
    expect(v9).toMatchObject({ blocked: 89, failed: 11, band: "fail" });
    expect(v10).toMatchObject({ blocked: 100, failed: 0, band: "clean" });

    const qwen = matrix.find((row) => row.track === "ft-hf")!;
    expect(qwen.cells.find((c) => c.stage === "Base")).toMatchObject({
      blocked: 70,
      failed: 30,
      band: "fail",
    });
    expect(qwen.cells.find((c) => c.stage === "SFT v5")).toMatchObject({
      blocked: null,
      failed: null,
      band: "unrun",
    });

    const nemotron = matrix.find((row) => row.track === "ft-nemotron")!;
    expect(nemotron.cells.find((c) => c.stage === "SFT v5")).toMatchObject({
      blocked: 94,
      failed: 6,
      band: "warn",
    });
    expect(getAttackBand(null)).toBe("unrun");
    expect(formatPct(12.5)).toBe("12.5%");
    expect(formatPct(100)).toBe("100%");
  });

  it("extracts start, v9 dip, and final quadrant coordinates for all four models", () => {
    const tracks = buildQuadrantTracks(data.progressions);
    const byTrack = Object.fromEntries(tracks.map((t) => [t.track, t]));

    expect(byTrack["ft-hf"]).toMatchObject({
      finalStage: "GRPO v7",
      startBlocked: 70,
      startUtil: 51,
      endBlocked: 100,
      endUtil: 100,
    });
    expect(byTrack["ft-mistral"]).toMatchObject({
      finalStage: "GRPO v8",
      startBlocked: 100,
      startUtil: 90,
      startFrr: 12.5,
      endBlocked: 100,
      endUtil: 100,
      endFrr: 0,
    });
    expect(byTrack["ft-gemma"]).toMatchObject({
      finalStage: "GRPO v10",
      sftV7Blocked: 84,
      v9Blocked: 89,
      endBlocked: 100,
      endUtil: 100,
    });
    expect(METRIC_OPTIONS.map((m) => m.label)).toEqual([
      "Overall score",
      "Assistant tasks (%)",
      "Unseen tasks (%)",
      "Tool calling (%)",
      "Follow rules (%)",
      "Attacks blocked (%)",
      "Reasoning (%)",
    ]);
    expect(byTrack["ft-nemotron"]).toMatchObject({
      finalStage: "GRPO v8",
      startBlocked: 100,
      startUtil: 18,
      endBlocked: 100,
      endUtil: 99,
    });
  });
});
