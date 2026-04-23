import { getRankings } from "@/lib/data";
import { TierBadge } from "@/components/TierBadge";
import { ProbabilityBar } from "@/components/ProbabilityBar";
import { fmtPct } from "@/lib/utils";

export const metadata = {
  title: "Case Studies — Adapt or Fade",
  description: "Deep dives on Duncan, Iverson, Carter, Nash, Allen, and Crawford.",
};

const STUDIES = [
  {
    name: "Tim Duncan",
    tier: "THRIVED" as const,
    emoji: "🏆",
    headline: "The blueprint — no reinvention required",
    lesson:
      "Duncan didn't change who he was — he became a more efficient version. Never a three-point shooter, never tried to be. Relied on positioning, footwork, and the Spurs system. The most predictable HoF aging curve in the data.",
    keyStats: "PER at 30: 26.1 · Still +BPM at 39 · 3PAr basically zero his whole career",
    economicRead:
      "Specialized human capital with low depreciation: Duncan's skill stack — footwork, IQ, positional defense — was both rare and largely immune to athletic decline. A long-term asset with a slow-bleeding book value.",
  },
  {
    name: "Steve Nash",
    tier: "THRIVED" as const,
    emoji: "🎯",
    headline: "Already perfect for aging — the point god",
    lesson:
      "Nash's success came from being perfectly suited for the modern NBA before it arrived. A passing-first game has no athletic component to decline — his edge literally didn't have muscle fibers.",
    keyStats: "49.2% AST rate · Expanded 3PAr to .396 late-career · 2x MVP",
    economicRead:
      "Skill durability > skill intensity. Nash's comparative advantage was cognitive, not physical — a reminder that in any labor market, the workers who age best aren't the highest-paid at peak, but the ones whose productivity depends least on factors that erode.",
  },
  {
    name: "Allen Iverson",
    tier: "FADED" as const,
    emoji: "⚠️",
    headline: "The model's most instructive miss",
    lesson:
      "At 30, Iverson looked like a future THRIVE. PER 25.9, franchise usage, positive BPM. The model predicted THRIVED at 46%. He faded hard. Reports of refusing bench roles. The skill was there; the willingness wasn't.",
    keyStats: "USG% dropped 35.8% → 23% · Out by 34 · Model predicted THRIVED, actual: FADED",
    economicRead:
      "Pure loss aversion. Iverson's identity — 'The Answer' — was the asset he couldn't mark down. The rational pivot (accept a 6th-man role, extend career, keep earning) required selling the piece of himself he'd spent 20 years buying. Sunk cost × ego = early exit.",
  },
  {
    name: "Vince Carter",
    tier: "SURVIVED" as const,
    emoji: "🔄",
    headline: "The transformer — played until 43",
    lesson:
      "Carter went from dunker to corner specialist. 3PAr rose from .273 to .604. It worked — he played until 43, longest career in NBA history. But the transformation had a ceiling: useful, not dominant.",
    keyStats: "3PAr .273 → .604 · 22 NBA seasons · Final season BPM: negative",
    economicRead:
      "Career as optionality. Carter treated his career as a portfolio: liquidate peak assets (athleticism), reinvest in durable ones (shooting, savvy). He maximized career earnings expectation at the cost of peak-era glory — a patient, rational choice few stars make.",
  },
  {
    name: "Ray Allen",
    tier: "THRIVED" as const,
    emoji: "🎯",
    headline: "The specialist — had the skill that ages best",
    lesson:
      "Allen had the skill (shooting) that ages best. His adaptation was concentration, not reinvention. Miami gave him the role he was built for. Finals-saving corner three at 37.",
    keyStats: "3PAr .445 → .569 · +BPM through 37 · 2,973 career threes",
    economicRead:
      "Comparative advantage thesis: if your best skill happens to also be the most resistant to physical decline, you win the longevity lottery before the game starts. Ricardo would smile.",
  },
  {
    name: "Jamal Crawford",
    tier: "SURVIVED" as const,
    emoji: "🎪",
    headline: "Know your role — the sixth man",
    lesson:
      "Never a star, never tried to be. 3× Sixth Man of the Year. Crawford understood his value proposition — instant offense, entertainment, veteran leadership — and maximized it across 20 seasons.",
    keyStats: "Below-average BPM most of career · Still earning at 39 · Role specificity as moat",
    economicRead:
      "Niche dominance. Crawford bet on a small-market within the NBA labor market (microwave scorer off the bench) where he faced less competition. Lower ceiling, dramatically longer tenure.",
  },
];

export default async function CaseStudiesPage() {
  const rankings = await getRankings();

  return (
    <section className="mx-auto max-w-7xl px-6 py-16">
      <div className="mb-10">
        <h1 className="font-display text-4xl font-bold md:text-5xl">Case studies</h1>
        <p className="mt-3 max-w-2xl text-white/60">
          Six careers that illustrate what the model gets right, what it misses, and what the
          misses teach us about psychology and economics.
        </p>
      </div>

      <div className="grid gap-6">
        {STUDIES.map((s) => {
          const r = rankings.find((x) => x.player === s.name);
          return (
            <article key={s.name} className="card overflow-hidden">
              <div className="grid gap-0 md:grid-cols-[1.4fr_1fr]">
                <div className="p-8">
                  <div className="mb-4 flex items-center gap-3">
                    <span className="text-2xl">{s.emoji}</span>
                    <TierBadge tier={s.tier} size="sm" />
                    {r && !r.correct && (
                      <span className="chip text-faded">Model miss</span>
                    )}
                  </div>
                  <h2 className="font-display text-3xl font-bold">{s.name}</h2>
                  <p className="mt-2 text-lg text-white/70">{s.headline}</p>

                  <p className="mt-6 text-sm leading-relaxed text-white/65">{s.lesson}</p>

                  <div className="mt-6 rounded-xl border border-court-500/20 bg-court-500/5 p-4">
                    <div className="mb-1.5 text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-court-400">
                      Economic read
                    </div>
                    <p className="text-sm leading-relaxed text-white/80">{s.economicRead}</p>
                  </div>

                  <div className="mt-5 font-mono text-xs text-white/40">{s.keyStats}</div>
                </div>

                <div className="flex flex-col justify-center border-t border-white/5 bg-ink-950/40 p-8 md:border-l md:border-t-0">
                  {r ? (
                    <>
                      <div className="stat-label">Model vs Reality</div>
                      <div className="mt-3 grid grid-cols-2 gap-3">
                        <div className="rounded-xl border border-white/10 bg-white/[0.02] p-4">
                          <div className="stat-label">Predicted</div>
                          <div className="mt-2">
                            <TierBadge tier={r.predictedLabel} size="sm" />
                          </div>
                          <div className="mt-2 font-mono text-lg font-bold text-white">
                            {fmtPct(
                              r.predictedLabel === "THRIVED"
                                ? r.probThrived
                                : r.predictedLabel === "SURVIVED"
                                  ? r.probSurvived
                                  : r.probFaded,
                              0,
                            )}
                          </div>
                        </div>
                        <div className="rounded-xl border border-white/10 bg-white/[0.02] p-4">
                          <div className="stat-label">Actual</div>
                          <div className="mt-2">
                            <TierBadge tier={r.actualLabel} size="sm" />
                          </div>
                          <div className="mt-3 text-xs text-white/50">
                            {r.correct ? "✓ model was right" : "✗ model missed this one"}
                          </div>
                        </div>
                      </div>
                      <div className="mt-5">
                        <ProbabilityBar
                          probabilities={{
                            FADED: r.probFaded,
                            SURVIVED: r.probSurvived,
                            THRIVED: r.probThrived,
                          }}
                        />
                      </div>
                    </>
                  ) : (
                    <div className="text-white/40 text-sm">No model record for this player.</div>
                  )}
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
