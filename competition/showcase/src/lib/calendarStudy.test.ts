import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CalendarStudy } from "../components/CalendarStudy";
import { sides } from "../../../tracks/ft-hf/artifacts/calendar-context.json";
import { facttrial } from "../../../tracks/ft-hf/artifacts/calendar-facts.json";

describe("Interactive calendar experiments", () => {
  const markup = renderToStaticMarkup(createElement(CalendarStudy));
  const text = markup.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

  it("reports success on both replies separately from busy-only replies", () => {
    const before = facttrial.sides.original.confirmation.paired;
    const after = facttrial.sides.facts.confirmation.paired;
    expect(text).toContain(`Both replies correct ${before.both} to ${after.both} of ${after.pairs}`);
    expect(text).toContain(`On the ${after.pairs} busy calendars, correct replies rose from ${before.busy} to ${after.busy}`);
  });

  it("draws one square per new request and labels both groups", () => {
    const { raw, context } = sides.facts;
    expect(text).toContain(`Complete agendas ${raw.weekday.strict_pass} to ${context.weekday.strict_pass} of ${context.weekday.total}`);
    expect(markup.match(/data-complete=/g)).toHaveLength(context.weekday.total);
    expect(markup.match(/data-complete="true"/g)).toHaveLength(context.weekday.strict_pass);
    expect(text).toContain("Weekday required 62/64");
    expect(text).toContain("Weekday optional 63/64");
    expect(text).toContain("General chat slipped from 460 to 458 of 475");
  });

  it("offers independent keyboard controls and announces each change", () => {
    expect(markup.match(/type="radio"/g)).toHaveLength(4);
    expect(markup.match(/name="calendar-availability"/g)).toHaveLength(2);
    expect(markup.match(/name="calendar-context"/g)).toHaveLength(2);
    expect(markup.match(/role="status"/g)).toHaveLength(2);
  });
});
