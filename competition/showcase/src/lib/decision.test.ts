import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelDecision, outcomes } from "../components/ModelDecision";

describe("Qwen consistency study", () => {
  it("counts each task exactly once under either rule", () => {
    expect(outcomes(false)).toEqual({before: 666, after: 694, both: 657, gained: 37, lost: 9, neither: 17});
    expect(outcomes(true)).toEqual({before: 661, after: 691, both: 649, gained: 42, lost: 12, neither: 17});
  });

  it("separates individual attempts from distinct tasks", () => {
    const html = renderToStaticMarkup(createElement(ModelDecision));
    expect(html.split('class="decision-grid"')[1].split("</div>")[0].match(/<i class=/g)).toHaveLength(720);
    expect(html).toContain("our general assistant, <strong>Qwen v7</strong>");
    expect(html).toContain("<strong>Facts</strong>, the version we trained further on scheduling");
    expect(html).toContain("2,080 passes in 2,160 attempts");
    expect(html).toContain("2,079");
    expect(html).toContain("694 of 720");
  });
});
