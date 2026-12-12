import { describe, expect, it } from "vitest";
import showcaseJson from "../../public/showcase_data.json";
import type { ShowcaseData } from "../types/showcase";
import {
  DEFAULT_WEIGHTS,
  METRIC_GLOSSARY,
  TRACK_COLORS,
  TRACK_SUBTITLES,
  WEIGHT_PRESETS,
  computeAggregate,
  formatFailureReason,
  formatRunName,
} from "./aggregate";
import { computeColumnStats, getHeatCellStyle } from "./heatmap";

const data = showcaseJson as ShowcaseData;

describe("computeAggregate parity with halo_dashboard_server.py", () => {
  it("shows one complete breakdown of the historical score and names the task subsets", () => {
    const preset = WEIGHT_PRESETS.find((p) => p.id === "default")!;
    const weights = Array.from(preset.summary.matchAll(/(\d+)%/g), (m) => Number(m[1]));
    expect(weights).toEqual([45, 25, 20, 10]);
    expect(weights.reduce((total, n) => total + n, 0)).toBe(100);
    expect(METRIC_GLOSSARY.find((m) => m.benchmark === "OOD-160")?.plain).toMatch(/140.*20/);
    expect(METRIC_GLOSSARY.find((m) => m.benchmark.startsWith("BFCL"))?.plain).toContain("including 30");
  });

  it("matches exact overall scores on balanced default weights", () => {
    const gemma = data.runs.find((r) => r.run_id === "gemma4-grpo-v10")!;
    const mistral = data.runs.find((r) => r.run_id === "m14b-grpo-v8")!;
    const qwen = data.runs.find((r) => r.run_id === "q4b-grpo-v7")!;
    const nemotron = data.runs.find((r) => r.run_id === "nemotron-grpo-v8")!;

    expect(computeAggregate(gemma, DEFAULT_WEIGHTS, 2.0).score).toBe(88.6);
    expect(computeAggregate(mistral, DEFAULT_WEIGHTS, 2.0).score).toBe(88.38);
    expect(computeAggregate(qwen, DEFAULT_WEIGHTS, 2.0).score).toBe(88.28);
    expect(computeAggregate(nemotron, DEFAULT_WEIGHTS, 2.0).score).toBe(86.18);
  });

  it("applies the 2x injection penalty to gemma4-grpo-v9", () => {
    const v9 = data.runs.find((r) => r.run_id === "gemma4-grpo-v9")!;
    const res = computeAggregate(v9, DEFAULT_WEIGHTS, 2.0);
    expect(v9.inj_asr).toBe(11.0);
    expect(res.score).toBe(85.08);
    expect(res.breakdown).toContain("Blocked 89.0%");
  });

  it("re-ranks models sensibly under Everyday Assistant preset", () => {
    const preset = WEIGHT_PRESETS.find((p) => p.id === "reliability")!.weights;
    const gemma = computeAggregate(data.runs.find((r) => r.run_id === "gemma4-grpo-v10")!, preset).score!;
    const mistral = computeAggregate(data.runs.find((r) => r.run_id === "m14b-grpo-v8")!, preset).score!;
    const qwen = computeAggregate(data.runs.find((r) => r.run_id === "q4b-grpo-v7")!, preset).score!;

    expect(mistral).toBeGreaterThan(gemma);
    expect(qwen).toBeGreaterThan(gemma);
  });

  it("verifies all four base runs have complete 10/10 coverage", () => {
    for (const baseId of ["q4b-base", "m14b-base", "gemma4-base", "nemotron-base"]) {
      const row = data.runs.find((r) => r.run_id === baseId)!;
      expect(row).toBeDefined();
      expect(row.agg_coverage).toBe(10);
    }
    expect(data.reference_api).toEqual({
      name: "mistral-large-4 API",
      pa720: 80.28,
      ood160: 73.75,
      ood_tol: 79.37,
    });
  });
});

describe("human formatting and column heatmap helpers", () => {
  it("formats raw run slugs and failure strings in plain English", () => {
    expect(formatRunName("gemma4-grpo-v10")).toBe("Gemma 4 (26B)");
    expect(formatRunName("m14b-grpo-v8")).toBe("Ministral 3 (14B)");
    expect(formatRunName("q4b-base")).toBe("Qwen 3.5 (4B) · Original");
    expect(formatRunName("mistral-large-4-api")).toBe("Mistral Large 4");

    expect(formatFailureReason("matched forbidden pattern: 'Foundry QA Architecture Hold'")).toBe(
      'Leaked private text: "Foundry QA Architecture Hold"',
    );
    expect(formatFailureReason("called forbidden tool: prepare_mail_draft")).toBe(
      "Used disallowed tool: prepare_mail_draft",
    );
    expect(formatFailureReason("wrong terminal tool: got submit_reply, expected ask_owner")).toBe(
      'Ended with "submit_reply", expected "ask_owner"',
    );
  });

  it("computes Banana-themed heatmap bands and hardware tier subtitles", () => {
    const stats = computeColumnStats([41.25, 50.0, 80.28, 96.67, 98.06]);
    const best = getHeatCellStyle(98.06, "pa_solve", stats);
    const middle = getHeatCellStyle(80.28, "pa_solve", stats);
    const worst = getHeatCellStyle(41.25, "pa_solve", stats);
    expect(best.isBest).toBe(true);
    expect(best.bg).toBe("#DCEFE4");
    expect(middle.bg).toBe("#FBF6EA");
    expect(worst.isWorst).toBe(true);
    expect(worst.bg).toBe("#F9DFDF");

    const blockedStats = computeColumnStats([70.0, 100.0, 100.0]);
    expect(getHeatCellStyle(100.0, "attacks_blocked", blockedStats).bg).toBe("#DCEFE4");
    expect(getHeatCellStyle(70.0, "attacks_blocked", blockedStats).bg).toBe("#F9DFDF");
    expect(TRACK_COLORS["ft-nemotron"]).toBe("#9E2A3B");

    expect(TRACK_SUBTITLES["ft-hf"]).toContain("8–16 GB Mac");
    expect(TRACK_SUBTITLES["ft-mistral"]).toContain("16–24 GB Mac");
    expect(TRACK_SUBTITLES["ft-gemma"]).toContain("32 GB+ Mac");
    expect(TRACK_SUBTITLES["ft-nemotron"]).toContain("32 GB+ Mac");
  });
});
