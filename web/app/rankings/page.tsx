import { getRankings } from "@/lib/data";
import { RankingsTable } from "@/components/RankingsTable";

export const metadata = {
  title: "Rankings — Adapt or Fade",
  description: "All 162 NBA players from the training cohort, ranked by model probability.",
};

export default async function RankingsPage() {
  const rankings = await getRankings();
  return (
    <section className="mx-auto max-w-7xl px-6 py-16">
      <div className="mb-10">
        <h1 className="font-display text-4xl font-bold md:text-5xl">All 162 predictions</h1>
        <p className="mt-3 max-w-2xl text-white/60">
          The full training cohort — players who turned 30 between 2005 and 2012 — with the model&apos;s
          probability for each tier and whether the top pick matched reality.
        </p>
      </div>
      <RankingsTable rankings={rankings} />
    </section>
  );
}
