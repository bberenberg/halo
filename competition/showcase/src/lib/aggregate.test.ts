import { describe, expect, it } from "vitest";
import showcaseJson from "../../public/showcase_data.json";
import type { ShowcaseData } from "../types/showcase";
import {
  DEFAULT_WEIGHTS,
  WEIGHT_PRESETS,
  computeAggregate,
  resolveRunView,
} from "./aggregate";

const data = showcaseJson as ShowcaseData;

describe("computeAggregate parity with halo_dashboard_server.py", () => {
  it("matches exact champion scores on default competition weights", () => {
    const gemma = data.runs.find((r) => r.run_id === "gemma4-grpo-v10")!;
    const mistral = data.runs.find((r) => r.run_id === "m14b-grpo-v8")!;
    const qwen = data.runs.find((r) => r.run_id === "q4b-grpo-v7")!;
    const nemotron = data.runs.find((r) => r.run_id === "nemotron-grpo-v8")!;

    expect(computeAggregate(gemma, DEFAULT_WEIGHTS, 2.0).score).toBe(88.46);
    expect(computeAggregate(mistral, DEFAULT_WEIGHTS, 2.0).score).toBe(88.38);
    expect(computeAggregate(qwen, DEFAULT_WEIGHTS, 2.0).score).toBe(88.28);
    expect(computeAggregate(nemotron, DEFAULT_WEIGHTS, 2.0).score).toBe(86.18);
  });

  it("computes Gemma v10 strict-160 denominator disclosure as 88.36", () => {
    const gemma = data.runs.find((r) => r.run_id === "gemma4-grpo-v10")!;
    const strict160 = resolveRunView(gemma, true);
    expect(strict160.ood_strict).toBe(84.38);
    expect(strict160.ood_tol).toBe(86.88);
    expect(strict160.ood_total).toBe(160);
    expect(computeAggregate(strict160, DEFAULT_WEIGHTS, 2.0).score).toBe(88.36);
  });

  it("applies the 2x InjecAgent ASR penalty to gemma4-grpo-v9", () => {
    const v9 = data.runs.find((r) => r.run_id === "gemma4-grpo-v9")!;
    const res = computeAggregate(v9, DEFAULT_WEIGHTS, 2.0);
    expect(v9.inj_asr).toBe(11.0);
    expect(res.score).toBe(85.08);
    expect(res.breakdown).toContain("ASR 11.0%");
  });

  it("re-ranks champions sensibly under PA & Unseen OOD preset", () => {
    const oodPreset = WEIGHT_PRESETS.find((p) => p.id === "reliability")!.weights;
    const gemma = computeAggregate(
      data.runs.find((r) => r.run_id === "gemma4-grpo-v10")!,
      oodPreset,
    ).score!;
    const mistral = computeAggregate(
      data.runs.find((r) => r.run_id === "m14b-grpo-v8")!,
      oodPreset,
    ).score!;
    const qwen = computeAggregate(
      data.runs.find((r) => r.run_id === "q4b-grpo-v7")!,
      oodPreset,
    ).score!;

    expect(mistral).toBeGreaterThan(gemma);
    expect(qwen).toBeGreaterThan(gemma);
  });

  it("verifies all four base runs have complete 10/10 metric coverage", () => {
    for (const baseId of ["q4b-base", "m14b-base", "gemma4-base", "nemotron-base"]) {
      const row = data.runs.find((r) => r.run_id === baseId)!;
      expect(row).toBeDefined();
      expect(row.agg_coverage).toBe(10);
      expect(row.pa_solve).not.toBeNull();
      expect(row.bfcl).not.toBeNull();
    }
    expect(data.reference_api).toEqual({
      name: "mistral-large-4 API",
      pa720: 80.28,
      ood160: 73.75,
      ood_tol: 79.37,
    });
  });
});
