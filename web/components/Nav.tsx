"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";

const LINKS = [
  { href: "/", label: "Home" },
  { href: "/rankings", label: "Rankings" },
  { href: "/predict", label: "Predict" },
  { href: "/insights", label: "Insights" },
  { href: "/case-studies", label: "Case Studies" },
  { href: "/podcast", label: "Podcast" },
];

export function Nav() {
  const pathname = usePathname();
  return (
    <header className="sticky top-0 z-50 border-b border-white/5 bg-ink-950/70 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
        <Link href="/" className="group flex items-center gap-3">
          <div className="relative h-9 w-9 overflow-hidden rounded-xl bg-gradient-to-br from-court-500 to-court-600 shadow-glow">
            <div className="absolute inset-0 flex items-center justify-center text-[1.1rem] font-bold">
              ●
            </div>
          </div>
          <div className="flex flex-col leading-tight">
            <span className="font-display text-[0.95rem] font-semibold tracking-tight">
              Adapt or Fade
            </span>
            <span className="text-[0.65rem] uppercase tracking-[0.2em] text-white/40">
              NBA Longevity Model
            </span>
          </div>
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {LINKS.map((l) => {
            const active =
              l.href === "/" ? pathname === "/" : pathname?.startsWith(l.href);
            return (
              <Link
                key={l.href}
                href={l.href}
                className={cn(
                  "rounded-full px-4 py-2 text-sm font-medium transition",
                  active
                    ? "bg-white/10 text-white"
                    : "text-white/60 hover:bg-white/5 hover:text-white/90",
                )}
              >
                {l.label}
              </Link>
            );
          })}
        </nav>

        <Link href="/predict" className="btn-primary hidden md:inline-flex">
          Try the model
        </Link>
      </div>
    </header>
  );
}
