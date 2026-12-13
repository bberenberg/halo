/// <reference types="vite/client" />
import { describe, expect, it } from "vitest";
import report from "../../../tracks/meetings/meetings.json";
import repeated from "../../../tracks/meetings/repeated-errors.json";

type Item = { errors: string[]; actions: [string, Record<string, unknown>][]; text: string };
const files = import.meta.glob<string>("../../../tracks/meetings/*-*.json", { query: "?raw", import: "default", eager: true });

describe("Meeting evidence", () => {
  it("represents two independent sets of 64 meetings", () => {
    expect(new Set(report.meetings.map(m => m.id)).size).toBe(128);
    expect(new Set(report.meetings.flatMap(m => m.cases)).size).toBe(768);
    for (const meeting of report.meetings) {
      expect(meeting.prompts).toHaveLength(3);
      expect(meeting.notes).toHaveLength(6);
      expect(meeting.notes[0]).not.toBe(meeting.notes[1]);
      expect(meeting.notes[2]).not.toBe(meeting.notes[3]);
      expect(meeting.notes[4]).not.toBe(meeting.notes[5]);
    }
  });
  for (const [model, row] of Object.entries(report.models)) {
    for (const [stage, run] of Object.entries(row.stages)) {
      it(`checks every displayed action for ${model} ${stage}`, () => {
        const cases: Item[][] = JSON.parse(files[`../../../tracks/meetings/${model}-${stage}.json`]);
        expect(cases).toHaveLength(report.meetings.length);
        expect(cases.filter(g => g.every(c => !c.errors.length))).toHaveLength(run.summary.perfect);
        expect(cases.flat().filter(c => !c.errors.length)).toHaveLength(run.summary.passed);
        const widened = cases.flatMap((group, i) =>
          group[2].errors.length === 0 && group[3].actions.some(([name, args]) =>
            name === "prepare_event_cancel" && args.scope === "all" && args.eventKey === "Target") ? [i] : []
        );
        expect(widened).toEqual(run.changes.widened);
        expect(run.summary.total).toBe(768);
        expect(run.splits.test.perfect + run.splits.confirm.perfect).toBe(run.summary.perfect);
        cases.forEach((group, i) => {
          expect(group).toHaveLength(6);
          group.forEach(({errors, actions, text}, j) => {
            if (errors.length > 0) return;
            expect(text.trim().length).toBeGreaterThan(0);
            expect(actions[0][0]).toBe("list_calendar_events");
            const writes = actions.filter(([key]) => key.startsWith("prepare_"));
            expect(writes).toHaveLength(j < 2 ? 0 : 1);
            if (writes.length) {
              expect(writes[0][0]).toBe("prepare_event_cancel");
              expect(writes[0][1].scope).toBe(j < 4 ? "single" : "all");
              expect(writes[0][1].eventKey).toBe(report.meetings[i].key);
            }
          });
        });
      });
    }
  }
  it("keeps replay and action metrics separate", () => {
    expect(Object.keys(repeated)).toHaveLength(4);
    for (const row of Object.values(repeated)) {
      for (const side of [row.stock, row.final]) {
        expect(side.fully_reliable).toBeLessThanOrEqual(Math.min(...side.audited));
        expect(new Set(side.sha256).size).toBe(3);
        expect(Object.values(side.formats).reduce((a, b) => a + b, 0)).toBe(2160);
      }
    }
  });
});
