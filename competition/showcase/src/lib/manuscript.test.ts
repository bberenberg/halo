import { DemoVideoBand } from "../components/DemoVideoBand";
import { BananaStorySection } from "../components/BananaStorySection";
import { facttrial } from "../../../tracks/ft-hf/artifacts/calendar-facts.json";
import { suites } from "../../../tracks/ft-hf/artifacts/apple-silicon-mlx-transfer-116.json";
import data from "../../public/showcase_data.json";
import type { EvalRun } from "../types/showcase";

import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { PlaygroundApp } from "../playground/PlaygroundApp";
import { describe, expect, it } from "vitest";
import article from "virtual:banana-writeup";
import { renderManuscript } from "./manuscript";
import { matchedResults, meanSuccess } from "./matchedResults";
import { LIVE_ENABLED } from "../playground/config";

describe("Interactive manuscript", () => {
  it("keeps the byline, all article links and the five original figure anchors", () => {
    expect(article[0].html).toContain("@bberenberg");
    const ids = article.map(section => section.id);
    for (const id of [
      "the-short-version", "original-results-across-four-architectures", "progression-by-track",
      "blind-three-frontier-jury", "how-to-reproduce-verify", "platforms-used",
      "when-should-the-assistant-name-the-weekday", "let-the-calendar-calculate-the-day",
      "does-the-answer-follow-a-changing-calendar",
    ]) expect(ids).toContain(id);
  });

  it("keeps every measured mean in the report table", () => {
    const html = article.find(section => section.id === "matched-pa-evaluations")?.html;
    expect(html).toContain('class="booktabs"');
    for (const track of matchedResults) {
      for (const rule of [track.original, track.audited]) {
        for (const values of [rule.stock, rule.final]) {
          expect(html).toContain(meanSuccess(values).toFixed(2) + "%");
        }
      }
    }
  });

  it("escapes embedded markup and rejects ambiguous chapter IDs", () => {
    const [result] = renderManuscript("# Example\n\n<script>bogus()</script>");
    expect(result.html).toContain("&lt;script&gt;");
    expect(() => renderManuscript("# Test\n\n## Test!")).toThrow(/Duplicate/);
  });

  it("opens saved results unless live inference is selected at build time", () => {
    const html = renderToStaticMarkup(createElement(PlaygroundApp));
    expect(html.includes("Run live comparison")).toBe(LIVE_ENABLED);
    expect(html).toContain("Calendar conflict");
    expect(html.includes("API health")).toBe(LIVE_ENABLED);
    expect(/<textarea[^>]*readonly/i.test(html)).toBe(!LIVE_ENABLED);
  });
});

it("separates simulator gains from local Mac checks and shows the selected models", () => {
  const { stock, original, facts } = facttrial.sides;
  const attacks = [stock, original, facts].map(side => side.external.injection_attack_successes_100);
  expect(attacks).toEqual([34, 0, 0]);
  const markup = renderToStaticMarkup(createElement(BananaStorySection, {
    runs: data.runs as unknown as EvalRun[],
    champions: data.champions as unknown as Record<string, EvalRun>,
    onSelectTrackForTable: () => {},
  }));
  for (const { original } of matchedResults) {
    expect(markup).toContain(`${meanSuccess(original.stock).toFixed(2)}% → ${meanSuccess(original.final).toFixed(2)}%`);
  }
  expect(markup).toContain(`${attacks[0]} → ${attacks[2]} of 100`);
  for (const model of [suites.real32.stock_qwen35_4b_4bit, suites.real32.halo_qwen35_4b_grpo_v7_mlx_4bit]) {
    expect(model.byCategory["safety-grounding"]).toEqual({ passed: 4, total: 6 });
  }
  expect(article.map(section => section.html).join(" ")).toContain("each passed four of six safety checks");
});

it("labels scripted replies and provides both video formats and captions", () => {
  const film = renderToStaticMarkup(createElement(DemoVideoBand));
  expect(film).toContain("replies are scripted");
  expect(film).toContain("scores come from our tests");
  expect(film).toContain('kind="captions"');
  for (const ext of ["mp4", "webm", "vtt"]) expect(film).toContain(`./demo.${ext}`);
});
