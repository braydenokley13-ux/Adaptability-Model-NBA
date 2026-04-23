import { getTrainingStats, getFeatureImportances, getFeatures, getRankings } from "@/lib/data";
import { PredictWorkspace } from "@/components/PredictWorkspace";

export const metadata = {
  title: "Predict — Adapt or Fade",
  description: "Run a custom player profile through the NBA Adaptability model.",
};

export default async function PredictPage() {
  const [stats, importances, features, rankings] = await Promise.all([
    getTrainingStats(),
    getFeatureImportances(),
    getFeatures(),
    getRankings(),
  ]);
  return (
    <section className="mx-auto max-w-7xl px-6 py-16">
      <div className="mb-8">
        <h1 className="font-display text-4xl font-bold md:text-5xl">Custom predictor</h1>
        <p className="mt-3 max-w-2xl text-white/60">
          Load an existing player or dial in a custom age-30 profile. The prediction updates live —
          no page reload, no server round-trip.
        </p>
      </div>
      <PredictWorkspace
        stats={stats}
        importances={importances}
        features={features}
        rankings={rankings}
      />
    </section>
  );
}
