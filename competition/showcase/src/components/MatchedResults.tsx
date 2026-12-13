import { useState, type CSSProperties } from "react";
import { ChevronDown } from "lucide-react";
import { TRACK_COLORS, TRACK_NAMES } from "../lib/aggregate";
import { matchedResults, meanSuccess, tasksPerPass, type Grading } from "../lib/matchedResults";
import "./matched-results.css";

const graders = [
  { key: "original", label: "Task grader" },
  { key: "audited", label: "Extra action checks" },
] as const;

function ModelResult({
  model,
  grading,
}: {
  model: (typeof matchedResults)[number];
  grading: Grading;
}) {
  const { stock, final } = model[grading];
  const before = meanSuccess(stock);
  const after = meanSuccess(final);
  const name = TRACK_NAMES[model.track];
  const style = {
    "--model": TRACK_COLORS[model.track],
    "--before": `${before}%`,
    "--after": `${after}%`,
  } as CSSProperties;

  return (
    <details className="mr-model" style={style}>
      <summary>
        <span className="mr-name">{name}</span>
        <span className="mr-track">
          <span className="mr-band" />
          <span className="mr-before">
            <span className="sr-only">Before training </span>
            {before.toFixed(2)}%
          </span>
          <span className="mr-after">
            <span className="sr-only">After training </span>
            {after.toFixed(2)}%
          </span>
        </span>
        <span className="sr-only">Pass counts</span>
        <ChevronDown aria-hidden="true" size={18} />
      </summary>
      <div className="mr-drilldown">
        <p>
          <strong>+{(after - before).toFixed(2)} points</strong>
          <span>Tasks solved out of {tasksPerPass} in each pass</span>
        </p>
        <table>
          <caption className="sr-only">{name} tasks solved per pass</caption>
          <thead>
            <tr>
              <td />
              {stock.map((_, i) => <th scope="col" key={i}>Pass {i + 1}</th>)}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Before</th>
              {stock.map((value, i) => <td key={i}>{value}</td>)}
            </tr>
            <tr>
              <th scope="row">After</th>
              {final.map((value, i) => <td key={i}>{value}</td>)}
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  );
}

export function MatchedResults() {
  const [grading, setGrading] = useState<Grading>("original");
  return (
    <section id="results" className="mr-figure" aria-labelledby="mr-heading">
      <div className="mr-header">
        <div>
          <h2 id="mr-heading">Assistant tasks solved</h2>
          <p className="mr-legend">
            <span>Before training</span>
            <span>After training</span>
          </p>
        </div>
        <div className="mr-controls" role="group" aria-label="Grading method">
          {graders.map(({ key, label }) => (
            <button
              key={key}
              type="button"
              aria-pressed={grading === key}
              onClick={() => setGrading(key)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="mr-axis" aria-hidden="true">
        {[0, 25, 50, 75, 100].map((tick) => (
          <span key={tick} style={{ left: `${tick}%` }}>{tick}%</span>
        ))}
      </div>
      {matchedResults.map((model) => <ModelResult key={model.track} model={model} grading={grading} />)}
      <p className="mr-note" aria-live="polite">
        Each score averages three passes over the same {tasksPerPass} tasks. The trained Qwen includes extra scheduling practice.{" "}
        {grading === "audited"
          ? "A reply must also pass checks on tool arguments, recipients and draft content."
          : "Open a model to see how many tasks it solved on each pass."}
      </p>
    </section>
  );
}
