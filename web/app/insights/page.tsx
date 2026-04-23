import { getFeatureImportances, getMetadata, getTrainingStats, getRankings } from "@/lib/data";
import { InsightsView } from "@/components/InsightsView";

export const metadata = {
  title: "Insights — Adapt or Fade",
  description: "What the model learned: feature importance, tier-level stats, and confusion.",
};

export default async function InsightsPage() {
  const [imp, meta, stats, rankings] = await Promise.all([
    getFeatureImportances(),
    getMetadata(),
    getTrainingStats(),
    getRankings(),
  ]);
  return (
    <section className="mx-auto max-w-7xl px-6 py-16">
      <div className="mb-10">
        <h1 className="font-display text-4xl font-bold md:text-5xl">Model insights</h1>
        <p className="mt-3 max-w-2xl text-white/60">
          What does a Random Forest actually see when it decides a 30-year-old will still be
          useful at 36? Not what you&apos;d think.
        </p>
      </div>
      <InsightsView
        importances={imp}
        metadata={meta}
        stats={stats}
        rankings={rankings}
      />
    </section>
  );
}
