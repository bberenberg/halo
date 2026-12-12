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
    expect(html.includes("API health")).toBe(LIVE_ENABLED);
    expect(/<textarea[^>]*readonly/i.test(html)).toBe(!LIVE_ENABLED);
  });
});
