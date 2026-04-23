import Link from "next/link";
import { ArrowRight, BarChart3, Brain, Users } from "lucide-react";
import { getRankings, getMetadata } from "@/lib/data";
import { TierBadge } from "@/components/TierBadge";
import { fmtPct } from "@/lib/utils";
import { ProbabilityBar } from "@/components/ProbabilityBar";

export default async function Home() {
  const [rankings, meta] = await Promise.all([getRankings(), getMetadata()]);

  const thrived = rankings.filter((r) => r.actualLabel === "THRIVED").length;
  const survived = rankings.filter((r) => r.actualLabel === "SURVIVED").length;
  const faded = rankings.filter((r) => r.actualLabel === "FADED").length;

  const topPicks = rankings
    .filter((r) => r.predictedLabel === "THRIVED")
    .sort((a, b) => b.probThrived - a.probThrived)
    .slice(0, 4);

  return (
    <>
      {/* HERO */}
      <section className="relative overflow-hidden">
        <div className="absolute inset-0 grid-bg opacity-40" />
        <div className="pointer-events-none absolute left-1/2 top-[-200px] h-[500px] w-[800px] -translate-x-1/2 rounded-full bg-court-500/20 blur-[120px]" />

        <div className="relative mx-auto max-w-7xl px-6 pb-24 pt-24 md:pt-32">
          <div className="mx-auto max-w-3xl text-center">
            <div className="chip mx-auto animate-fade-up">
              <span className="h-1.5 w-1.5 rounded-full bg-court-500 shadow-glow" />
              <span>Random Forest · 78.8% test accuracy</span>
            </div>

            <h1 className="mt-6 font-display text-5xl font-bold leading-[1.05] tracking-tight md:text-7xl">
              <span className="bg-gradient-to-b from-white to-white/60 bg-clip-text text-transparent">
                Who survives
              </span>
              <br />
              <span className="bg-gradient-to-r from-court-400 via-court-500 to-rose-400 bg-clip-text text-transparent">
                age 35 in the NBA?
              </span>
            </h1>

            <p className="mx-auto mt-6 max-w-2xl text-lg leading-relaxed text-white/60">
              A machine-learning model trained on 162 players who turned 30 between 2005 and 2012.
              It watches their age 30–33 evolution, then predicts whether they will
              <span className="text-thrived"> thrive</span>,
              <span className="text-survived"> survive</span>, or
              <span className="text-faded"> fade</span>.
            </p>

            <div className="mt-10 flex flex-wrap items-center justify-center gap-3">
              <Link href="/predict" className="btn-primary">
                Try the model <ArrowRight className="h-4 w-4" />
              </Link>
              <Link href="/rankings" className="btn-ghost">
                See all 162 predictions
              </Link>
            </div>
          </div>

          {/* KEY METRICS STRIP */}
          <div className="mx-auto mt-20 grid max-w-5xl grid-cols-2 gap-3 md:grid-cols-4">
            <MetricCard label="Test accuracy" value={fmtPct(meta.testAccuracy, 1)} sub="held-out split" />
            <MetricCard label="F1 (weighted)" value={meta.f1Weighted.toFixed(3)} sub="class-balanced" />
            <MetricCard label="Players analyzed" value="162" sub="2005–2012 cohort" />
            <MetricCard label="Features" value={String(meta.featureColumns.length)} sub="stats · deltas · trends" />
          </div>
        </div>
      </section>

      {/* THREE TIERS */}
      <section className="relative mx-auto max-w-7xl px-6 py-20">
        <div className="mb-12 flex items-end justify-between">
          <div>
            <h2 className="font-display text-3xl font-semibold md:text-4xl">
              Three trajectories.
              <span className="text-white/40"> One cliff.</span>
            </h2>
            <p className="mt-2 max-w-xl text-white/55">
              85% of players who reach age 30 won&apos;t have a meaningful career after 35.
              The model is trying to explain the other 15%.
            </p>
          </div>
          <Link href="/case-studies" className="hidden text-sm text-court-400 hover:text-court-300 md:inline-flex">
            Case studies →
          </Link>
        </div>

        <div className="grid gap-5 md:grid-cols-3">
          <TierPanel
            tier="THRIVED"
            pct={(thrived / rankings.length) * 100}
            count={thrived}
            desc="Still starter-quality at 35+. Positive BPM, meaningful minutes."
            examples={["Tim Duncan", "Steve Nash", "Dirk Nowitzki"]}
          />
          <TierPanel
            tier="SURVIVED"
            pct={(survived / rankings.length) * 100}
            count={survived}
            desc="Adapted into a useful rotation role. Knew exactly what value they still had."
            examples={["Vince Carter", "Jamal Crawford", "Pau Gasol"]}
          />
          <TierPanel
            tier="FADED"
            pct={(faded / rankings.length) * 100}
            count={faded}
            desc="Out of the league by 35, or hanging on with negative impact."
            examples={["Allen Iverson", "Gilbert Arenas", "Mike Bibby"]}
          />
        </div>
      </section>

      {/* TOP PICKS */}
      <section className="relative mx-auto max-w-7xl px-6 py-20">
        <div className="mb-8 flex items-end justify-between">
          <div>
            <h2 className="font-display text-3xl font-semibold md:text-4xl">
              The model&apos;s top THRIVE picks
            </h2>
            <p className="mt-2 text-white/55">
              Highest THRIVED probability, sorted. Checkmark = prediction matched reality.
            </p>
          </div>
          <Link href="/rankings" className="text-sm text-court-400 hover:text-court-300">
            All 162 →
          </Link>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {topPicks.map((r) => (
            <div key={r.player} className="card p-5">
              <div className="flex items-start justify-between">
                <div>
                  <div className="stat-label">#{1 + topPicks.indexOf(r)} PROJECTION</div>
                  <div className="mt-1 font-display text-lg font-semibold">{r.player}</div>
                </div>
                <TierBadge tier={r.predictedLabel} size="sm" />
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

              <div className="mt-5 flex items-center justify-between border-t border-white/5 pt-4 text-xs">
                <span className="text-white/40">Actual: {r.actualLabel}</span>
                <span className={r.correct ? "text-thrived" : "text-faded"}>
                  {r.correct ? "✓ correct" : "✗ missed"}
                </span>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* WHY IT MATTERS */}
      <section className="relative mx-auto max-w-7xl px-6 py-20">
        <div className="grid gap-6 md:grid-cols-3">
          <InsightTile
            icon={<Brain className="h-5 w-5" />}
            title="Be great at 30"
            body="THRIVED PER at 30: 24.4. FADED PER at 30: 13.2. You can't adapt your way to longevity you never had."
          />
          <InsightTile
            icon={<BarChart3 className="h-5 w-5" />}
            title="The usage paradox"
            body="Higher usage at 30 is a bullish signal, not a bearish one. Stars have more value left to redistribute."
          />
          <InsightTile
            icon={<Users className="h-5 w-5" />}
            title="The three-point trap"
            body="Players who sharply increase 3PAr fade more, not less. Late-career range expansion is often panic, not strategy."
          />
        </div>
      </section>

      {/* CTA */}
      <section className="relative mx-auto my-20 max-w-5xl px-6">
        <div className="card overflow-hidden p-10 md:p-14">
          <div className="absolute inset-0 bg-gradient-to-br from-court-500/10 via-transparent to-rose-500/10" />
          <div className="relative flex flex-col items-start justify-between gap-6 md:flex-row md:items-center">
            <div>
              <h3 className="font-display text-2xl font-semibold md:text-3xl">
                Run any profile through the model.
              </h3>
              <p className="mt-2 max-w-xl text-white/60">
                Adjust 8 age-30 stats + adaptation deltas. See probability, similar historical players,
                and the factors moving the score.
              </p>
            </div>
            <Link href="/predict" className="btn-primary whitespace-nowrap">
              Launch predictor <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}

function MetricCard({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="card p-5">
      <div className="stat-label">{label}</div>
      <div className="mt-2 font-display text-2xl font-semibold md:text-3xl">{value}</div>
      <div className="mt-1 text-xs text-white/40">{sub}</div>
    </div>
  );
}

function TierPanel({
  tier,
  pct,
  count,
  desc,
  examples,
}: {
  tier: "THRIVED" | "SURVIVED" | "FADED";
  pct: number;
  count: number;
  desc: string;
  examples: string[];
}) {
  return (
    <div className="card group relative overflow-hidden p-6 transition hover:-translate-y-0.5">
      <div className="mb-4 flex items-center justify-between">
        <TierBadge tier={tier} size="lg" />
        <span className="font-mono text-xs text-white/40">n={count}</span>
      </div>
      <div className="font-display text-4xl font-bold">{pct.toFixed(1)}%</div>
      <p className="mt-3 text-sm leading-relaxed text-white/60">{desc}</p>
      <div className="mt-5 flex flex-wrap gap-1.5">
        {examples.map((e) => (
          <span key={e} className="chip">
            {e}
          </span>
        ))}
      </div>
    </div>
  );
}

function InsightTile({
  icon,
  title,
  body,
}: {
  icon: React.ReactNode;
  title: string;
  body: string;
}) {
  return (
    <div className="card p-6">
      <div className="mb-4 inline-flex h-9 w-9 items-center justify-center rounded-xl bg-court-500/15 text-court-400">
        {icon}
      </div>
      <div className="font-display text-lg font-semibold">{title}</div>
      <p className="mt-2 text-sm leading-relaxed text-white/60">{body}</p>
    </div>
  );
}
