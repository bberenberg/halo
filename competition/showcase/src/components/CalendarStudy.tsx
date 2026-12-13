import { useState } from "react";
import { ArrowRight, Check, LockKeyhole } from "lucide-react";
import { facttrial } from "../../../tracks/ft-hf/artifacts/calendar-facts.json";
import { sides } from "../../../tracks/ft-hf/artifacts/calendar-context.json";
import "./calendar-study.css";

const { original, facts } = facttrial.sides;
const { raw, context } = sides.facts;

function Comparison({ before, after, total }: { before: number; after: number; total: number }) {
  return (
    <div className="cal-comparison">
      {before}
      <ArrowRight size={25} aria-hidden="true" />
      <span className="sr-only">to</span>
      <strong>{after}</strong>
      <span className="cal-total">of {total}</span>
    </div>
  );
}

function SwitchPair({
  name,
  legend,
  options,
  second,
  onSwitch,
}: {
  name: string;
  legend: string;
  options: [string, string];
  second: boolean;
  onSwitch: (second: boolean) => void;
}) {
  return (
    <fieldset className="cal-picker">
      <legend className="sr-only">{legend}</legend>
      {options.map((option, index) => (
        <label key={option}>
          <input
            type="radio"
            name={name}
            value={option}
            checked={second === (index === 1)}
            onChange={() => onSwitch(index === 1)}
            className="sr-only"
          />
          <span>{option}</span>
        </label>
      ))}
    </fieldset>
  );
}

function ScheduleExperiment() {
  const [busy, setBusy] = useState(true);
  const condition = busy ? "busy" : "free";
  const before = original.confirmation.paired;
  const after = facts.confirmation.paired;

  return (
    <figure className="cal-experiment">
      <figcaption>
        <h3>Both replies correct</h3>
        <Comparison before={before.both} after={after.both} total={after.pairs} />
        <p>
          We gave Qwen each request twice, once with the hour free and once with it busy.
          It got both replies right on {before.both} requests before the extra training and {after.both} afterward.
        </p>
      </figcaption>
      <SwitchPair
        name="calendar-availability"
        legend="Availability at ten in the example calendar"
        options={["10 am free", "10 am busy"]}
        second={busy}
        onSwitch={setBusy}
      />
      <div className="cal-visual" aria-hidden="true">
        <div className="cal-hours">
          <span>10 am</span><span>11 am</span><span>Noon</span><span>1 pm</span>
        </div>
        <div className="cal-timeline" data-busy={busy}>
          <span className="cal-event">
            {busy && <LockKeyhole size={13} />}
            {busy ? "Private event" : "Free"}
          </span>
          <span className="cal-proposal">Offer</span>
        </div>
      </div>
      <div className="cal-outcome" role="status" aria-atomic="true">
        <strong>
          <Check size={16} aria-hidden="true" />
          {busy ? "Example offer · 11:30 am to 12:30 pm" : "Example offer · 10 to 11 am"}
        </strong>
        <p>
          On the {after.pairs} {condition} calendars, correct replies rose from{" "}
          <b>{before[condition]}</b> to <b>{after[condition]}</b>.
        </p>
      </div>
      <p className="cal-note">
        In another test we kept the conflict in place and moved the only opening. Qwen got
        both replies right {facts.transfer.paired.both} times out of {facts.transfer.paired.pairs},
        up from {original.transfer.paired.both} before retraining.
      </p>
    </figure>
  );
}

function AgendaGrid({ label, result }: {
  label: string;
  result: { strict_pass: number; total: number };
}) {
  return (
    <div>
      <div className="cal-grid-label">
        <span>{label}</span>
        <b>{result.strict_pass}/{result.total}</b>
      </div>
      <div className="cal-units" aria-hidden="true">
        {Array.from({ length: result.total }, (_, i) => (
          <span key={i} data-complete={i < result.strict_pass} />
        ))}
      </div>
    </div>
  );
}

function WeekdayExperiment() {
  const [enriched, setEnriched] = useState(true);
  const { weekday } = enriched ? context : raw;

  return (
    <figure className="cal-experiment">
      <figcaption>
        <h3>Complete agendas</h3>
        <Comparison before={raw.weekday.strict_pass} after={context.weekday.strict_pass} total={context.weekday.total} />
        <p>
          Even after extra training, Qwen could find an event and still get the weekday wrong. On new
          requests, we let the calendar calculate the day from each event’s local time.
        </p>
      </figcaption>
      <SwitchPair
        name="calendar-context"
        legend="Information returned by the calendar"
        options={["Date only", "Date + weekday"]}
        second={enriched}
        onSwitch={setEnriched}
      />
      <div className="cal-visual cal-grids">
        <AgendaGrid label="Weekday required" result={weekday.explicit} />
        <AgendaGrid label="Weekday optional" result={weekday.neutral} />
      </div>
      <div className="cal-outcome" role="status" aria-atomic="true">
        <strong>{weekday.strict_pass} of {weekday.total} complete answers</strong>
        <p>
          For requests that required a weekday, complete answers rose from{" "}
          <b>{raw.weekday.explicit.strict_pass}</b> to <b>{context.weekday.explicit.strict_pass}</b>{" "}
          of {context.weekday.explicit.total}.
        </p>
      </div>
      <p className="cal-note">
        General chat slipped from {raw.breadth.audited_pass} to {context.breadth.audited_pass} of{" "}
        {context.breadth.total}. We ran each setting once, with dates alone first.
        We excluded this tool change from all model scores.
      </p>
    </figure>
  );
}

export function CalendarStudy() {
  return (
    <section id="calendar" aria-labelledby="calendar-heading" className="mt-14 scroll-mt-20">
      <div className="prose-col banana-prose">
        <h2 id="calendar-heading" className="text-[1.5rem] sm:text-[1.85rem] font-bold tracking-[-0.01em]">
          What happens when the calendar changes?
        </h2>
        <p className="mt-4">
          We trained Qwen 3.5 (4B), our smallest model, to use Banana’s calendar, mail,
          contacts, notes and tasks. Then we gave it extra practice with 1,996 examples
          of scheduling meetings and looking up events. How much did that practice help?
        </p>
      </div>
      <div className="cal-study mt-7">
        <ScheduleExperiment />
        <WeekdayExperiment />
      </div>
    </section>
  );
}
