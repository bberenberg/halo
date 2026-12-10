import { describe, expect, it } from "vitest";
import {
  MODEL_FOOTPRINTS,
  formatCountAndCI,
  formatWilsonBracket,
  parseWtlCounts,
  wilsonInterval,
} from "./stats";

describe("Wilson confidence intervals and footprint metadata", () => {
  it("computes exact 95% Wilson bounds for key benchmark fractions", () => {
    const oodBest = wilsonInterval(148, 160);
    expect(oodBest.rate).toBeCloseTo(92.5, 2);
    expect(oodBest.lower).toBeCloseTo(87.34, 1);
    expect(oodBest.upper).toBeCloseTo(95.67, 1);
    expect(formatWilsonBracket(oodBest)).toBe("[87.3, 95.7]%");
    expect(formatCountAndCI(148, 160)).toBe("148/160 (92.5%, 95% CI 87.3-95.7%)");

    const gemmaOod = wilsonInterval(137, 160);
    expect(gemmaOod.rate).toBeCloseTo(85.625, 2);
    expect(gemmaOod.lower).toBeCloseTo(79.35, 1);
    expect(gemmaOod.upper).toBeCloseTo(90.23, 1);

    const mistralPa = wilsonInterval(706, 720);
    expect(mistralPa.rate).toBeCloseTo(98.06, 1);
    expect(mistralPa.lower).toBeCloseTo(96.76, 1);
    expect(mistralPa.upper).toBeCloseTo(98.84, 1);

    const juryWin = wilsonInterval(29, 40);
    expect(juryWin.rate).toBeCloseTo(72.5, 2);
    expect(juryWin.lower).toBeCloseTo(57.17, 1);
    expect(juryWin.upper).toBeCloseTo(83.89, 1);
  });

  it("handles boundary proportions safely", () => {
    const zeroInj = wilsonInterval(0, 100);
    expect(zeroInj.rate).toBe(0);
    expect(zeroInj.lower).toBe(0);
    expect(zeroInj.upper).toBeGreaterThan(3.0);
    expect(zeroInj.upper).toBeLessThan(4.0);

    const fullInj = wilsonInterval(100, 100);
    expect(fullInj.rate).toBe(100);
    expect(fullInj.upper).toBe(100);
    expect(fullInj.lower).toBeGreaterThan(96.0);
    expect(fullInj.lower).toBeLessThan(97.0);

    const empty = wilsonInterval(0, 0);
    expect(empty).toEqual({ k: 0, n: 0, rate: 0, lower: 0, upper: 0 });
  });

  it("shows non-overlapping 95% Wilson CIs for 148/160 vs Mistral Large 4 118/160", () => {
    const ours = wilsonInterval(148, 160);
    const ml4 = wilsonInterval(118, 160);
    expect(ml4.rate).toBeCloseTo(73.75, 2);
    expect(ours.lower).toBeGreaterThan(ml4.upper);
  });

  it("parses W-T-L triplets and keeps verified resident RAM metadata", () => {
    expect(parseWtlCounts("29-4-7")).toEqual({ w: 29, t: 4, l: 7, total: 40 });
    expect(parseWtlCounts("10-24-6")).toEqual({ w: 10, t: 24, l: 6, total: 40 });
    expect(MODEL_FOOTPRINTS["ft-hf"].mlxGb).toBe(2.39);
    expect(MODEL_FOOTPRINTS["ft-mistral"].residentRamGb).toBe(9.2);
    expect(MODEL_FOOTPRINTS["ft-gemma"].residentRamGb).toBe(15.4);
    expect(MODEL_FOOTPRINTS["ft-nemotron"].mlxGb).toBeNull();
  });
});
