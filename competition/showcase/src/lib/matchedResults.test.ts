import { describe, expect, it } from "vitest";
import gemma from "../../../tracks/ft-gemma/artifacts/trace-audit-v2.json";
import qwen from "../../../tracks/ft-hf/artifacts/rtx-comparison.json";
import ministral from "../../../tracks/ft-mistral/artifacts/trace-audit-v2.json";
import nemotron from "../../../tracks/ft-nemotron/artifacts/trace-audit-v2.json";
import { matchedResults, meanSuccess, tasksPerPass } from "./matchedResults";

const artifacts = {
  "ft-gemma": gemma.matched_pa,
  "ft-hf": qwen.comparison,
  "ft-mistral": ministral.matched_pa,
  "ft-nemotron": nemotron.matched_pa,
};

describe("Matched comparison", () => {
  it("includes all four measured tracks once", () => {
    expect(matchedResults.map((r) => r.track).sort()).toEqual(Object.keys(artifacts).sort());
  });

  it.each(matchedResults)("reproduces all 12 counts for $track", (row) => {
    const experiment = artifacts[row.track];
    expect(experiment.repeats).toBe(3);
    expect(experiment.case_order).toEqual(qwen.comparison.case_order);
    expect(experiment.case_order).toHaveLength(tasksPerPass);
    for (const side of ["stock", "final"] as const) {
      const runs = experiment.sides[side].runs;
      expect(runs).toHaveLength(3);
      expect(runs.every((run) => run.total === tasksPerPass)).toBe(true);
      expect(row.original[side]).toEqual(runs.map((run) => run.historical_pass));
      expect(row.audited[side]).toEqual(runs.map((run) => run.audited_pass));
    }
  });

  it("rounds after averaging the full three passes", () => {
    expect(meanSuccess([704, 705, 702]).toFixed(2)).toBe("97.73");
    expect(meanSuccess([700, 700, 697]).toFixed(2)).toBe("97.08");
    expect(meanSuccess([695, 694, 694]).toFixed(2)).toBe("96.44");
  });
});
