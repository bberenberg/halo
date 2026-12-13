import { Play } from "lucide-react";

export function DemoVideoBand() {
  return (
    <section id="demo-video" className="mt-16 scroll-mt-20 border-t border-[#CFC2AC] pt-12">
      <div className="prose-col">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-[1.45rem] sm:text-[1.75rem] font-bold tracking-[-0.01em] text-[#221D38]">
            Four local tiers, one 38-second walkthrough
          </h2>
          <a
            href="./playground/index.html"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#221D38] underline decoration-[#CFC2AC] underline-offset-4 hover:decoration-[#221D38]"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Open the playground</span>
          </a>
        </div>
        <p className="mt-2 text-sm text-[#625A78]">
          The meeting example and replies are scripted. The scores come from our tests across all four models.
        </p>
      </div>

      <figure className="figure-wide mt-6">
        <div className="border border-[#DED4C2] bg-white p-2 sm:p-3">
          <video
            controls
            playsInline
            preload="none"
            poster="./demo-poster.jpg?v=5"
            className="aspect-video w-full bg-[#171424]"
          >
            <source src="./demo.mp4?v=5" type='video/mp4; codecs="avc1.640028, mp4a.40.2"' />
            <source src="./demo.webm?v=5" type='video/webm; codecs="vp9, opus"' />
            <track kind="captions" src="./demo.vtt?v=5" srcLang="en" label="English" />
            Your browser does not support embedded MP4 playback.{" "}
            <a href="./demo.mp4?v=5" className="underline">
              Download demo.mp4
            </a>
            .
          </video>
        </div>
      </figure>
    </section>
  );
}
