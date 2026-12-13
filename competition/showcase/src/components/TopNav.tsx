import { Menu, X, ArrowUpRight } from "lucide-react";
import { useEffect, useRef, useState } from "react";

const NAV_LINKS = [
  { href: "#results", label: "Results" },
  { href: "#why-four-sizes", label: "Tiers" },
  { href: "#demo-video", label: "Demo" },
  { href: "#meetings", label: "Meetings" },
  { href: "#leaderboard", label: "Scoreboard" },
  { href: "#trajectories", label: "Transcripts" },
  { href: "#reproduce", label: "Reproduce" },
  { href: "./playground/index.html", label: "Playground" },
];

export function TopNav() {
  const [mobileOpen, setMobileOpen] = useState(false);

  const menuButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!mobileOpen) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMobileOpen(false);
        menuButton.current?.focus();
      }
    };
    document.addEventListener("keydown", close);
    return () => document.removeEventListener("keydown", close);
  }, [mobileOpen]);

  return (
    <header className="sticky top-0 z-30 border-b border-[#DED4C2] bg-[#FBF6EA]">
      <div className="mx-auto flex h-16 max-w-[1180px] items-center justify-between gap-2 px-4 sm:px-6 lg:px-8">
        <div className="flex shrink-0 items-center gap-2">
          <a
            href="#top" aria-label="Banana" onClick={() => setMobileOpen(false)}
            className="flex items-center gap-2.5 text-[#221D38] whitespace-nowrap"
          >
            <img
              src="./banana-mark.webp"
              width={32}
              height={32}
              alt=""
              className="h-8 w-8 shrink-0 rounded-[7px]"
            />
            <span className="font-display max-[355px]:hidden text-[19px] font-bold tracking-[-0.01em]">
              Banana
            </span>
          </a>
          <span className="hidden sm:inline-block text-xs font-medium text-[#625A78] whitespace-nowrap">
            Engineering
          </span>
        </div>

        <nav className="hidden lg:flex items-center" aria-label="Article sections">
          {NAV_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="inline-flex min-h-11 items-center rounded-sm px-2.5 py-1.5 text-[13px] font-medium text-[#625A78] transition-colors hover:bg-[#F2EAD8] hover:text-[#221D38] whitespace-nowrap"
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-2">
          <a
            href="./paper/index.html"
            className="banana-btn min-h-10 px-3 text-xs whitespace-nowrap"
          >
            Full writeup <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
          </a>

          <button
            ref={menuButton}
            type="button"
            className="inline-flex lg:hidden h-11 w-11 items-center justify-center rounded-sm border border-[#CFC2AC] bg-white text-[#221D38] hover:bg-[#F2EAD8]"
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
          className="absolute w-full max-h-[calc(100dvh-4rem)] overflow-auto shadow-lg lg:hidden border-t border-[#DED4C2] bg-[#FBF6EA] px-4 py-3"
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
          </div>
        </nav>
      )}
    </header>
  );
}
