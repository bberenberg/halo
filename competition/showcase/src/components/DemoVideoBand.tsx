import { Play } from "lucide-react";

export function DemoVideoBand() {
  return (
    <section id="demo-video" className="mt-16 scroll-mt-20 border-t border-[#CFC2AC] pt-12">
      <div className="prose-col">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-[1.45rem] sm:text-[1.75rem] font-bold tracking-[-0.01em] text-[#221D38]">
            78-second walkthrough
          </h2>
          <a
            href="./playground/"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Open the playground</span>
          </a>
        </div>
        <p className="mt-2 text-sm text-[#625A78]">
          Recorded before the extra Qwen training. Includes side-by-side comparisons on Modal, M1 Max inference, Gemma 4
          v9 to v10 safety recovery, and blind three-frontier judge results.
        </p>
      </div>

      <figure className="figure-wide mt-6">
        <div className="border border-[#DED4C2] bg-white p-2 sm:p-3">
          <video
            controls
            playsInline
            preload="none"
            poster="./demo-poster.jpg"
            className="aspect-video w-full bg-[#171424]"
          >
            <source src="./demo.mp4" type='video/mp4; codecs="avc1.640032, mp4a.40.2"' />
            <source src="./demo.webm" type='video/webm; codecs="vp9, opus"' />
            Your browser does not support embedded MP4 playback.{" "}
            <a href="./demo.mp4" className="underline">
              Download demo.mp4
            </a>
            .
          </video>
        </div>
      </figure>
    </section>
  );
}
