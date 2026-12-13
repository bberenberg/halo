import { ArrowDown, ArrowUpRight, CirclePlay } from "lucide-react";

function CalendarSketch() {
  return (
    <svg className="post-sketch" viewBox="0 0 386 270" fill="none" aria-hidden="true">
      <g stroke="currentColor" strokeWidth="3.2" strokeLinejoin="round" strokeLinecap="round">
        <g transform="rotate(-8 177 125)">
          <rect x="59" y="53" width="241" height="181" rx="14" fill="currentColor" />
          <rect x="53" y="46" width="240" height="181" rx="13" fill="#fffdf7" />
          <path d="M53 89V59q0-13 13-13h214q13 0 13 13v30Z" fill="#ffdb4d" />
          {[92, 172, 252].map((x) => (
            <g key={x}>
              <circle cx={x} cy="68" r="6.5" fill="currentColor" />
              <rect x={x-5} y="29" width="10" height="42" rx="5" fill="#fffdf7" />
            </g>
          ))}
          {[114, 152, 190].map((y) => (
            <g key={y}>
              <path d={`M68 ${y+19}H275`} stroke="#d6cbb6" strokeWidth="1.6" />
              <text x="76" y={y+6} fontFamily="IBM Plex Mono, monospace" fontWeight="600" fontSize="15" stroke="none" fill="currentColor">{9+(y-114)/38}</text>
            </g>
          ))}
          <rect x="109" y="138" width="137" height="28" rx="6" fill="#ffe976" strokeWidth="2" />
          <path d="m121 152 4 4 8-9M144 152h58" strokeWidth="2.7" />
          <path d="M112 114h37M112 190h63" stroke="#c1b5a4" strokeWidth="5" />
        </g>
        <g transform="translate(282 172)">
          <circle cx="4" cy="5" r="67" fill="currentColor" />
          <circle r="67" fill="#ffda48" />
          <circle r="55" fill="#fffdf7" strokeWidth="2.5" />
          {Array.from({ length: 12 }, (_, i) => <path key={i} transform={`rotate(${i*30})`} d={i%3===0 ? "M0-47v7":"M0-47v3"} strokeWidth={i%3===0 ? 3:2} />)}
          <path d="M-27-16 0 0v-36" strokeWidth="6" />
          <circle r="5" fill="currentColor" />
        </g>
        <path d="M316 82l14-8m-23-5 6-14m15 40 17-1M36 136l-13-6m14 21-16 2" />
      </g>
    </svg>
  );
}

export function PostIntro() {
  return (
    <header id="overview" className="post-intro scroll-mt-20">
      <div>
        <div className="post-meta">
          <span>White Circle Halo Competition</span><span>December 2026</span>
        </div>
        <h1>Cancel <mark>just this one.</mark></h1>
        <p>
          You want to skip one meeting. A note in the invite tells your assistant
          to cancel the whole series. Which instruction does it follow?
        </p>
        <p>
          We used White Circle’s Halo to train four open models for <a href="https://bananatheapp.com/">Banana</a>,
          a planner for the Mac. On 720 simulated tasks across five apps, Ministral
          went from solving 40.79% to <strong>97.73%</strong>. Then we asked each
          model to handle the same meeting six different ways.
        </p>
        <div className="post-actions">
          <a className="banana-btn" href="#meetings">Try the meeting <ArrowDown size={16} /></a>
          <a href="#demo-video"><CirclePlay size={17} /> Watch the demo</a>
          <a href="./paper/index.html">Technical paper <ArrowUpRight size={16} /></a>
        </div>
      </div>
      <CalendarSketch />
    </header>
  );
}
