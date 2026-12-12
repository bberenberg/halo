import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Check, Copy, List, Printer, X } from "lucide-react";
import chapters from "virtual:banana-writeup";
import type { ShowcaseData } from "../types/showcase";
import { PaperHeroFrontier } from "./PaperHeroFrontier";
import {
  PaperBlindJuryFigure,
  PaperSafetyComparisonFigure,
  PaperTrajectoryFigure,
  PaperWaveProgressionFigure,
} from "./PaperFigures";
import {
  ABLATIONS_TABLE,
  CITATION_BIBTEX,
  COMPUTE_LEDGER_TABLE,
  PER_SEED_SURFACE_TABLE,
  SIMULATOR_TABLE,
  TEACHER_CORPUS_TABLE,
} from "./paperData";

const [cover, ...sections] = chapters;

function Supplement<T extends object>({ title, labels, rows }: {
  title: string;
  labels: string[];
  rows: T[];
}) {
  return (
    <details className="paper-supplement">
      <summary>{title}</summary>
      <div className="paper-table" role="region" aria-label={title} tabIndex={0}>
        <table className="booktabs text-left">
          <thead><tr>{labels.map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>{Object.values(row).map((value, j) => <td key={j}>{value}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function ReportFigures({ id, data }: { id: string; data: ShowcaseData }) {
  const settings = {
    referenceApi: data.reference_api,
    weights: data.aggregate_spec.weights,
    asrPenaltyMult: data.aggregate_spec.asr_penalty_mult,
  };
  switch (id) {
    case "original-results-across-four-architectures":
      return <PaperHeroFrontier champions={Object.values(data.champions).filter(row => row !== null)} runs={data.runs} {...settings} />;
    case "progression-by-track":
      return (
        <>
          <PaperWaveProgressionFigure progressions={data.progressions} {...settings} />
          <PaperSafetyComparisonFigure progressions={data.progressions} />
        </>
      );
    case "blind-three-frontier-jury":
      return (
        <>
          <PaperBlindJuryFigure judges={data.judges} />
          <PaperTrajectoryFigure episodes={data.curated_ood_diffs} />
        </>
      );
    default:
      return null;
  }
}

const related: Record<string, [string, string]> = {
  "the-short-version": ["../#results", "Compare all four models"],
  "does-the-answer-follow-a-changing-calendar": ["../#calendar", "Try the calendar experiment"],
  "let-the-calendar-calculate-the-day": ["../#calendar", "Compare the tool responses"],
  "how-to-reproduce-verify": ["../#reproduce", "Copy the commands for each track"],
};

function ArticleTools() {
  const [open, setOpen] = useState(false);
  const control = useRef<HTMLButtonElement>(null);
  return (
    <header className="paper-tools no-print" onKeyDown={event => {
      if (open && event.key === "Escape") {
        setOpen(false);
        control.current?.focus();
      }
    }}>
      <div className="paper-wide">
        <a href="../"><ArrowLeft size={16} />Interactive post</a>
        <button ref={control} onClick={() => setOpen(!open)} aria-expanded={open} aria-controls="contents">
          {open ? <X size={16} /> : <List size={16} />} Contents
        </button>
        <button onClick={() => window.print()}><Printer size={16} />Print</button>
      </div>
      <nav hidden={!open} id="contents" aria-label="Report contents" onClick={() => setOpen(false)}>
        {sections.map(({id, title, level}) => (
          <a key={id} href={"#" + id} data-level={level}>{title}</a>
        ))}
        <a href="#supplement">Original experiment tables</a>
        <a href="#citation">Citation</a>
      </nav>
    </header>
  );
}

function Citation() {
  const [state, setState] = useState("Copy BibTeX");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(CITATION_BIBTEX);
      setState("Copied");
    } catch {
      setState("Select the citation to copy");
    }
  };
  return (
    <section className="paper-col" id="citation">
      <h2>Citation</h2>
      <button className="no-print flex items-center gap-2 text-sm font-sans min-h-11" onClick={copy} aria-live="polite">
        {state === "Copied" ? <Check size={15} /> : <Copy size={15} />}{state}
      </button>
      <pre className="select-all">{CITATION_BIBTEX}</pre>
    </section>
  );
}

export default function PaperApp() {
  const [data, setData] = useState<ShowcaseData | null>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    fetch("../showcase_data.json", { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error("Missing figures");
        return response.json();
      })
      .then(value => {
        if (!controller.signal.aborted) setData(value);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => {
    if (location.hash && (data || error)) {
      document.getElementById(location.hash.slice(1))?.scrollIntoView({ behavior: "instant" });
    }
  }, [data, error]);

  return (
    <>
      <ArticleTools />
      <main className="paper-wide paper-body px-4 pb-24">
        <header className="paper-col paper-cover">
          <p>Banana Engineering · White Circle Halo Competition · December 2026</p>
          <h1>{cover.title}</h1>
          <div dangerouslySetInnerHTML={{ __html: cover.html }} />
        </header>
        {error && (
          <div className="paper-col font-sans" role="alert">
            The interactive figures could not load.{" "}
            <button className="underline" onClick={() => {setError(false); setAttempt(n => n + 1);}}>Retry</button>
          </div>
        )}
        {sections.map(({ id, title, level, html }) => {
          const Heading = level === 2 ? "h2" : "h3";
          const link = related[id];
          return (
            <section id={id} key={id} aria-labelledby={id + "-title"}>
              <Heading className="paper-col" id={id + "-title"}>{title}</Heading>
              <div className="paper-text" dangerouslySetInnerHTML={{ __html: html }} />
              {link && <div className="paper-col no-print"><a className="paper-related" href={link[0]}>{link[1]} ↗</a></div>}
              {data && <ReportFigures id={id} data={data} />}
            </section>
          );
        })}
        <section id="supplement">
          <h2 className="paper-col">Original experiment tables</h2>
          <Supplement title="Simulator" labels={["Component", "Setting"]} rows={SIMULATOR_TABLE} />
          <Supplement title="Teacher corpus including validation" labels={["Teacher", "Source", "Examples", "Share"]} rows={TEACHER_CORPUS_TABLE} />
          <Supplement title="Per-seed results" labels={["Model", "Checkpoint", "202601", "303001", "303002", "303003", "Chat /540", "Mail /180"]} rows={PER_SEED_SURFACE_TABLE} />
          <Supplement title="Ablations" labels={["Variant", "Track", "Observed change", "Outcome"]} rows={ABLATIONS_TABLE} />
          <Supplement title="Training and hardware" labels={["Track", "Checkpoint", "Hardware", "Minutes", "Rollouts", "Settings", "MLX"]} rows={COMPUTE_LEDGER_TABLE} />
        </section>
        <Citation />
      </main>
    </>
  );
}
