import { Menu, X, ArrowUpRight } from "lucide-react";
import { useState } from "react";

const NAV_LINKS = [
  { href: "#why-four-sizes", label: "Model sizes" },
  { href: "#example", label: "Calendar leak" },
  { href: "#leaderboard", label: "Scoreboard" },
  { href: "#progression", label: "Safety" },
  { href: "#jury", label: "Blind judges" },
  { href: "#trajectories", label: "Transcripts" },
  { href: "#reproduce", label: "Reproduce" },
];

export function TopNav() {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-30 border-b-2 border-[#E6DCCB] bg-[#FBF6EA]/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[1180px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <div className="flex shrink-0 items-center gap-2.5">
          <a
            href="#top"
            className="flex items-center gap-2.5 text-[#221D38] whitespace-nowrap"
          >
            <img
              src="./banana-mark.webp"
              width={32}
              height={32}
              alt=""
              className="h-8 w-8 rounded-[7px] shrink-0"
            />
            <span className="font-display text-[19px] font-bold tracking-[-0.03em]">Banana</span>
          </a>
          <span className="hidden sm:inline-block font-mono text-xs text-[#625A78] whitespace-nowrap">
            / Engineering
          </span>
        </div>

        <nav className="hidden xl:flex items-center gap-0.5" aria-label="Article sections">
          {NAV_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="rounded-md px-2 py-1.5 font-mono text-[12px] font-medium text-[#625A78] transition-colors hover:bg-[#F2EAD8] hover:text-[#221D38] whitespace-nowrap"
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-2">
          <a
            href="https://bananatheapp.com/"
            target="_blank"
            rel="noreferrer"
            className="hidden md:inline-flex items-center gap-1 rounded-md px-2 py-1.5 font-mono text-xs font-medium text-[#625A78] transition-colors hover:bg-[#F2EAD8] hover:text-[#221D38] whitespace-nowrap"
          >
            <span>bananatheapp.com</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>

          <a
            href="../"
            className="hidden sm:inline-flex items-center gap-1 rounded-md border-2 border-[#221D38] bg-[#FFD84A] px-3 py-1 font-mono text-xs font-semibold text-[#221D38] shadow-[2px_2px_0_#221D38] transition-transform hover:-translate-x-0.5 hover:-translate-y-0.5 whitespace-nowrap"
            title="Open the live SageMaker and evaluation monitor"
          >
            <span>Live Ops</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>

          <button
            type="button"
            className="inline-flex xl:hidden h-11 w-11 items-center justify-center rounded-md border border-[#CFC2AC] bg-white text-[#221D38] hover:bg-[#F2EAD8]"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-expanded={mobileOpen}
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <nav
          className="xl:hidden border-t border-[#E6DCCB] bg-[#FBF6EA] px-4 py-3"
          aria-label="Mobile section navigation"
        >
          <div className="flex flex-col gap-1">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="flex min-h-[44px] items-center rounded-md px-3 font-mono text-sm font-medium text-[#221D38] hover:bg-[#F2EAD8]"
              >
                {item.label}
              </a>
            ))}
            <a
              href="https://bananatheapp.com/"
              target="_blank"
              rel="noreferrer"
              className="mt-1 flex min-h-[44px] items-center justify-between rounded-md border border-[#E6DCCB] bg-white px-3 font-mono text-sm font-medium text-[#221D38]"
            >
              <span>bananatheapp.com</span>
              <ArrowUpRight className="h-4 w-4 text-[#625A78]" aria-hidden="true" />
            </a>
            <a
              href="../"
              className="flex min-h-[44px] items-center justify-between rounded-md border-2 border-[#221D38] bg-[#FFD84A] px-3 font-mono text-sm font-semibold text-[#221D38]"
            >
              <span>Live Ops Monitor</span>
              <ArrowUpRight className="h-4 w-4 text-[#221D38]" aria-hidden="true" />
            </a>
          </div>
        </nav>
      )}
    </header>
  );
}
