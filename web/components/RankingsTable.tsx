"use client";

import { useMemo, useState } from "react";
import { Search, Check, X } from "lucide-react";
import type { Ranking } from "@/lib/data";
import { TierBadge } from "./TierBadge";
import { cn, fmtPct, TIER_COLORS } from "@/lib/utils";

type SortKey = "probThrived" | "probSurvived" | "probFaded" | "player";
type TierFilter = "ALL" | "THRIVED" | "SURVIVED" | "FADED";
type CorrectFilter = "ALL" | "CORRECT" | "MISSED";

export function RankingsTable({ rankings }: { rankings: Ranking[] }) {
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("probThrived");
  const [tierFilter, setTierFilter] = useState<TierFilter>("ALL");
  const [correctFilter, setCorrectFilter] = useState<CorrectFilter>("ALL");

  const filtered = useMemo(() => {
    let out = [...rankings];
    if (query.trim()) {
      const q = query.toLowerCase();
      out = out.filter((r) => r.player.toLowerCase().includes(q));
    }
    if (tierFilter !== "ALL") out = out.filter((r) => r.predictedLabel === tierFilter);
    if (correctFilter === "CORRECT") out = out.filter((r) => r.correct);
    if (correctFilter === "MISSED") out = out.filter((r) => !r.correct);
    out.sort((a, b) => {
      if (sortKey === "player") return a.player.localeCompare(b.player);
      return (b[sortKey] as number) - (a[sortKey] as number);
    });
    return out;
  }, [rankings, query, sortKey, tierFilter, correctFilter]);

  const tierFilters: TierFilter[] = ["ALL", "THRIVED", "SURVIVED", "FADED"];

  return (
    <div className="space-y-6">
      {/* Controls */}
      <div className="card p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-[240px]">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-white/30" />
            <input
              type="text"
              placeholder="Search players…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="h-10 w-full rounded-full border border-white/10 bg-white/5 pl-10 pr-4 text-sm text-white placeholder:text-white/30 focus:border-court-500/60 focus:outline-none"
            />
          </div>

          <div className="flex items-center gap-1 rounded-full border border-white/10 bg-white/5 p-1">
            {tierFilters.map((t) => (
              <button
                key={t}
                onClick={() => setTierFilter(t)}
                className={cn(
                  "rounded-full px-3 py-1.5 text-xs font-semibold uppercase tracking-wider transition",
                  tierFilter === t ? "bg-white/15 text-white" : "text-white/50 hover:text-white/80",
                )}
              >
                {t}
              </button>
            ))}
          </div>

          <select
            value={correctFilter}
            onChange={(e) => setCorrectFilter(e.target.value as CorrectFilter)}
            className="h-10 rounded-full border border-white/10 bg-white/5 px-4 text-xs font-semibold uppercase tracking-wider text-white/70 focus:outline-none"
          >
            <option value="ALL">All outcomes</option>
            <option value="CORRECT">Correct only</option>
            <option value="MISSED">Misses only</option>
          </select>

          <select
            value={sortKey}
            onChange={(e) => setSortKey(e.target.value as SortKey)}
            className="h-10 rounded-full border border-white/10 bg-white/5 px-4 text-xs font-semibold uppercase tracking-wider text-white/70 focus:outline-none"
          >
            <option value="probThrived">Sort: Thrived prob</option>
            <option value="probSurvived">Sort: Survived prob</option>
            <option value="probFaded">Sort: Faded prob</option>
            <option value="player">Sort: A–Z</option>
          </select>
        </div>
        <div className="mt-3 text-xs text-white/40">
          Showing <span className="font-mono text-white/70">{filtered.length}</span> of {rankings.length} players
        </div>
      </div>

      {/* Table */}
      <div className="card overflow-hidden">
        <div className="overflow-x-auto scrollbar-thin">
          <table className="w-full">
            <thead>
              <tr className="border-b border-white/5 text-left text-[0.65rem] uppercase tracking-[0.14em] text-white/40">
                <th className="px-6 py-4 font-semibold">Player</th>
                <th className="px-4 py-4 font-semibold">Predicted</th>
                <th className="px-4 py-4 font-semibold">Actual</th>
                <th className="px-4 py-4 font-semibold">Faded</th>
                <th className="px-4 py-4 font-semibold">Survived</th>
                <th className="px-4 py-4 font-semibold">Thrived</th>
                <th className="px-4 py-4 font-semibold">Conf.</th>
                <th className="px-4 py-4 font-semibold">Result</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => {
                const max = Math.max(r.probFaded, r.probSurvived, r.probThrived);
                return (
                  <tr
                    key={r.player}
                    className="group border-b border-white/5 transition hover:bg-white/[0.02]"
                  >
                    <td className="px-6 py-3 font-medium text-white">{r.player}</td>
                    <td className="px-4 py-3">
                      <TierBadge tier={r.predictedLabel} size="sm" />
                    </td>
                    <td className="px-4 py-3">
                      <TierBadge tier={r.actualLabel} size="sm" />
                    </td>
                    <ProbCell p={r.probFaded} tier="FADED" isMax={r.probFaded === max} />
                    <ProbCell p={r.probSurvived} tier="SURVIVED" isMax={r.probSurvived === max} />
                    <ProbCell p={r.probThrived} tier="THRIVED" isMax={r.probThrived === max} />
                    <td className="px-4 py-3 font-mono text-xs text-white/60">{r.confidence}</td>
                    <td className="px-4 py-3">
                      {r.correct ? (
                        <Check className="h-4 w-4 text-thrived" />
                      ) : (
                        <X className="h-4 w-4 text-faded" />
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function ProbCell({
  p,
  tier,
  isMax,
}: {
  p: number;
  tier: "FADED" | "SURVIVED" | "THRIVED";
  isMax: boolean;
}) {
  const c = TIER_COLORS[tier];
  return (
    <td className="px-4 py-3">
      <div className="flex items-center gap-2">
        <div className="relative h-1.5 w-16 overflow-hidden rounded-full bg-white/5">
          <div
            className="absolute inset-y-0 left-0 rounded-full"
            style={{ width: `${p * 100}%`, background: c.hex }}
          />
        </div>
        <span className={cn("font-mono text-xs", isMax ? c.text : "text-white/50")}>
          {fmtPct(p, 0)}
        </span>
      </div>
    </td>
  );
}
