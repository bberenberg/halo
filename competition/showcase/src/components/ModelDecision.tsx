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
    { name: "Solved only after", count: gained, style: "gained" },
    { name: "Solved only before", count: lost, style: "lost" },
    { name: "Neither solved", count: neither, style: "missed" },
  ];
  return (
    <section id="decision" className="scroll-mt-20 mt-14">
      <div className="prose-col banana-prose">
        <h2 className="text-2xl sm:text-[1.85rem] font-bold tracking-tight">Did better scheduling make a better assistant?</h2>
        <p className="mt-4">
          We tested Banana’s assistant on the same {tasks} tasks before and after the extra
          scheduling training. We ran each task three times. In both tests, the assistant
          had to work out weekdays on its own.
        </p>
        <p className="mt-4">
          Before the extra training, Qwen earned {sum(original.pa720.historical_grader).toLocaleString("en-US")} passes in {attempts.toLocaleString("en-US")} attempts.
          Afterward it earned {sum(facts.pa720.historical_grader).toLocaleString("en-US")}. That looks like a tie.
          But a draft can pass a basic check and still promise a meeting the assistant never booked.
        </p>
        <p className="mt-4">
          With extra checks on actions and replies, Qwen went from <strong>92.55% to 96.25%</strong>.
          Across 540 email drafts, unsupported calendar promises fell from 21 to zero.
        </p>
      </div>
      <figure className="decision-figure">
        <figcaption>
          <h3 className="font-bold">How often did each model succeed?</h3>
          <p>Each square represents one task. A pass requires the right action, the right details and an accurate reply.</p>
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
            Qwen solved {before} tasks before the extra training and <strong>{after} of {tasks}</strong> afterward.
            It gained {gained} tasks and lost {lost}.
          </p>
        </div>
      </figure>
      <div className="prose-col post-bridge">
        <p>
          The extra training helped Qwen find meeting times but hurt its ability to follow
          instructions on a separate test. It got {original.external.ifeval_150} of 150 questions right before
          the extra training and {facts.external.ifeval_150} afterward. We chose the version with extra training because
          its suggestions matched the calendar more often and its drafts made fewer promises it couldn’t keep.
        </p>
        <a href="./paper/index.html#when-should-the-assistant-name-the-weekday">Read the training study</a>
      </div>
    </section>
  );
}
