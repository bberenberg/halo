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
    <header className="sticky top-0 z-30 border-b border-[#DED4C2] bg-[#FBF6EA]">
      <div className="mx-auto flex h-16 max-w-[1180px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <div className="flex shrink-0 items-center gap-3">
          <a
            href="#top"
            className="flex items-center gap-2.5 text-[#221D38] whitespace-nowrap"
          >
            <img
              src="./banana-mark.webp"
              width={32}
              height={32}
              alt=""
              className="h-8 w-8 shrink-0 rounded-[7px]"
            />
            <span className="font-display text-[19px] font-bold tracking-[-0.01em]">
              Banana
            </span>
          </a>
          <span className="hidden sm:inline-block text-xs font-medium text-[#625A78] whitespace-nowrap">
            Engineering
          </span>
        </div>

        <nav className="hidden xl:flex items-center gap-1" aria-label="Article sections">
          {NAV_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="rounded-sm px-2.5 py-1.5 text-[13px] font-medium text-[#625A78] transition-colors hover:bg-[#F2EAD8] hover:text-[#221D38] whitespace-nowrap"
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-3">
          <a
            href="https://bananatheapp.com/"
            target="_blank"
            rel="noreferrer"
            className="hidden md:inline-flex items-center gap-1 rounded-sm px-2 py-1.5 text-[13px] font-medium text-[#625A78] transition-colors hover:bg-[#F2EAD8] hover:text-[#221D38] whitespace-nowrap"
          >
            <span>bananatheapp.com</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>

          <a
            href="../"
            className="banana-btn hidden sm:inline-flex px-3 py-1 text-xs whitespace-nowrap"
            title="Open the live evaluation and ops monitor"
          >
            <span>Live Ops</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>

          <button
            type="button"
            className="inline-flex xl:hidden h-11 w-11 items-center justify-center rounded-sm border border-[#CFC2AC] bg-white text-[#221D38] hover:bg-[#F2EAD8]"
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
          className="xl:hidden border-t border-[#DED4C2] bg-[#FBF6EA] px-4 py-3"
          aria-label="Mobile section navigation"
        >
          <div className="flex flex-col gap-1">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="flex min-h-[44px] items-center rounded-sm px-3 text-sm font-medium text-[#221D38] hover:bg-[#F2EAD8]"
              >
                {item.label}
              </a>
            ))}
            <a
              href="https://bananatheapp.com/"
              target="_blank"
              rel="noreferrer"
              className="mt-1 flex min-h-[44px] items-center justify-between rounded-sm border border-[#DED4C2] bg-white px-3 text-sm font-medium text-[#221D38]"
            >
              <span>bananatheapp.com</span>
              <ArrowUpRight className="h-4 w-4 text-[#625A78]" aria-hidden="true" />
            </a>
            <a
              href="../"
              className="banana-btn mt-1 flex min-h-[44px] justify-between px-3 py-2 text-sm"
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
