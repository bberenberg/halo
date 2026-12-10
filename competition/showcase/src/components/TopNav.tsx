import { Menu, X, ArrowUpRight, Lock } from "lucide-react";
import { useState } from "react";

interface TopNavProps {
  teamLead: string;
}

const NAV_LINKS = [
  { href: "#overview", label: "Overview" },
  { href: "#example", label: "Failure vs. Fix" },
  { href: "#leaderboard", label: "Leaderboard" },
  { href: "#progression", label: "Progression" },
  { href: "#jury", label: "Blind Jury" },
  { href: "#trajectories", label: "Trajectories" },
  { href: "#platforms", label: "Platforms" },
];

export function TopNav({ teamLead }: TopNavProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-30 border-b border-[#E2DFD7] bg-[#F8F7F4]">
      <div className="mx-auto flex h-14 max-w-[1320px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-6 min-w-0">
          <a
            href="#overview"
            className="flex items-center gap-2 text-sm font-semibold tracking-tight text-[#141517] whitespace-nowrap"
          >
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#1D4ED8]" aria-hidden="true" />
            <span>Halo Assistant Arena</span>
          </a>

          <nav className="hidden lg:flex items-center gap-1" aria-label="Section navigation">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                className="rounded-md px-2.5 py-1.5 text-[13px] font-medium text-[#43474F] transition-colors hover:bg-[#EFECE5] hover:text-[#141517] whitespace-nowrap"
              >
                {item.label}
              </a>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="hidden sm:inline-flex items-center gap-1.5 rounded-full border border-[#E2DFD7] bg-white px-2.5 py-1 text-xs font-medium text-[#43474F]">
            <Lock className="h-3 w-3 text-[#646973]" aria-hidden="true" />
            <span>Private Draft · {teamLead}</span>
          </span>

          <a
            href="../"
            className="hidden sm:inline-flex items-center gap-1 rounded-lg border border-[#E2DFD7] bg-white px-3 py-1.5 text-xs font-medium text-[#141517] transition-colors hover:bg-[#F1EFE9] whitespace-nowrap"
            title="Open the local SageMaker and eval live ops monitor"
          >
            <span>Live Ops</span>
            <ArrowUpRight className="h-3.5 w-3.5 text-[#646973]" aria-hidden="true" />
          </a>

          <button
            type="button"
            className="inline-flex lg:hidden h-11 w-11 items-center justify-center rounded-lg border border-[#E2DFD7] bg-white text-[#141517] hover:bg-[#F1EFE9]"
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
          className="lg:hidden border-t border-[#E2DFD7] bg-[#F8F7F4] px-4 py-3"
          aria-label="Mobile section navigation"
        >
          <div className="flex flex-col gap-1">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="flex min-h-[44px] items-center rounded-lg px-3 text-sm font-medium text-[#141517] hover:bg-[#EFECE5]"
              >
                {item.label}
              </a>
            ))}
            <a
              href="../"
              className="mt-1 flex min-h-[44px] items-center justify-between rounded-lg border border-[#E2DFD7] bg-white px-3 text-sm font-medium text-[#141517]"
            >
              <span>Live SageMaker Ops Monitor</span>
              <ArrowUpRight className="h-4 w-4 text-[#646973]" aria-hidden="true" />
            </a>
          </div>
        </nav>
      )}
    </header>
  );
}
