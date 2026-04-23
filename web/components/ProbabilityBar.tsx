import { fmtPct, TIER_COLORS, type TierLabel } from "@/lib/utils";

export function ProbabilityBar({
  probabilities,
}: {
  probabilities: Record<TierLabel, number>;
}) {
  const entries: TierLabel[] = ["FADED", "SURVIVED", "THRIVED"];
  return (
    <div className="space-y-3">
      {entries.map((tier) => {
        const p = probabilities[tier];
        const c = TIER_COLORS[tier];
        return (
          <div key={tier}>
            <div className="mb-1 flex items-baseline justify-between">
              <span className={`text-xs font-semibold uppercase tracking-[0.12em] ${c.text}`}>
                {tier}
              </span>
              <span className="font-mono text-sm text-white/80">{fmtPct(p, 1)}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-white/5">
              <div
                className="h-full rounded-full transition-all duration-700"
                style={{
                  width: `${p * 100}%`,
                  background: `linear-gradient(90deg, ${c.hex}cc, ${c.hex})`,
                  boxShadow: `0 0 20px ${c.hex}55`,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
