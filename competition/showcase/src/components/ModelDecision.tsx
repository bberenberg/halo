import { useState } from "react";
import { facttrial } from "../../../tracks/ft-hf/artifacts/calendar-facts.json";
import "./decision.css";

const { original, facts } = facttrial.sides;
const changes = facttrial.comparisons.find(row => row.before === "original" && row.after === "facts")!.changes;
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const tasks = sum(Object.values(original.pa720.pass_frequency));
const attempts = tasks * facttrial.repeats;

export function outcomes(unanimous: boolean) {
  const { gained, lost, same } = unanimous ? changes.pa_all_passes : changes.pa_majority;
  const key = unanimous ? "all_passes" : "audited_majority";
  const before = original.pa720[key];
  const after = facts.pa720[key];
  const both = before - lost;
  const neither = same - both;
  if (both + gained !== after || same + gained + lost !== tasks || Math.min(both, neither) < 0) {
    throw new Error("Inconsistent Qwen task counts");
  }
  return { before, after, both, gained, lost, neither };
}

export function ModelDecision() {
  const [unanimous, setUnanimous] = useState(false);
  const { before, after, both, gained, lost, neither } = outcomes(unanimous);
  const groups = [
    { name: "Both solved", count: both, style: "shared" },
    { name: "Newly solved", count: gained, style: "gained" },
    { name: "Lost after training", count: lost, style: "lost" },
    { name: "Neither solved", count: neither, style: "missed" },
  ];
  return (
    <section id="decision" className="scroll-mt-20 mt-14">
      <div className="prose-col banana-prose">
        <h2 className="text-2xl sm:text-[1.85rem] font-bold tracking-tight">Why keep the original Qwen?</h2>
        <p className="mt-4">
          We ran the same {tasks} tasks three times on each version of Qwen, without the weekday
          helper. The original grader gave our first model {sum(original.pa720.historical_grader).toLocaleString("en-US")} passes
          in {attempts.toLocaleString("en-US")} attempts. After extra training it gave us {sum(facts.pa720.historical_grader).toLocaleString("en-US")}.
          That difference of one pass hid dozens of changes.
        </p>
      </div>
      <figure className="decision-figure">
        <figcaption>
          <h3 className="font-bold">How often did each model succeed?</h3>
          <p>We checked the actions and drafts more strictly. Each square represents one task, grouped by outcome.</p>
        </figcaption>
        <fieldset className="cal-picker">
          <legend className="sr-only">Number of successful runs needed to count as solved</legend>
          {["At least 2 of 3", "All 3 runs"].map((title, i) => (
            <label key={title}>
              <input className="sr-only" type="radio" name="required-runs" checked={unanimous === Boolean(i)} onChange={() => setUnanimous(Boolean(i))} />
              <span>{title}</span>
            </label>
          ))}
        </fieldset>
        <div className="decision-grid" aria-hidden="true">
          {groups.map(group => Array.from({length: group.count}, (_, i) =>
            <i key={group.style + i} className={group.style} />
          ))}
        </div>
        <div className="decision-counts" role="status" aria-atomic="true">
          <ul>
            {groups.map(group => (
              <li key={group.style}><i className={group.style} /><b>{group.count}</b> {group.name}</li>
            ))}
          </ul>
          <p>
            Under this rule the retrained model solved <strong>{after} of {tasks}</strong>, up from {before}.
            It gained {gained} tasks and lost {lost}.
          </p>
        </div>
      </figure>
      <div className="prose-col post-bridge">
        <p>
          The tradeoff showed up outside scheduling, too. On a separate instruction-following
          test, Qwen slipped from {original.external.ifeval_150} to {facts.external.ifeval_150} correct
          answers out of 150. We kept the original model for scoring and reported the scheduling
          experiment separately.
        </p>
        <a href="./paper/#when-should-the-assistant-name-the-weekday">Read the training study</a>
      </div>
    </section>
  );
}
