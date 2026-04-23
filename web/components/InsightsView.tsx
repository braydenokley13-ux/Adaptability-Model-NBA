"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FeatureImportance, ModelMetadata, Ranking, TrainingStats } from "@/lib/data";
import { TIER_COLORS, fmtPct } from "@/lib/utils";

const CATEGORY_COLORS = ["#fb923c", "#f472b6", "#60a5fa", "#34d399"];

function categorize(feature: string): string {
  if (feature.startsWith("age30_")) return "Baseline (age 30)";
  if (feature.startsWith("delta_")) return "Change (30→33)";
  if (feature.startsWith("total_") || feature.startsWith("adaptation_velocity_"))
    return "Cumulative trend";
  return "Career context";
}

export function InsightsView({
  importances,
  metadata,
  stats,
  rankings,
}: {
  importances: FeatureImportance[];
  metadata: ModelMetadata;
  stats: TrainingStats;
  rankings: Ranking[];
}) {
  const topImportances = importances.slice(0, 15).map((f) => ({
    name: f.feature,
    value: f.importancePct,
  }));

  // category totals
  const categoryMap = new Map<string, number>();
  importances.forEach((f) => {
    const c = categorize(f.feature);
    categoryMap.set(c, (categoryMap.get(c) ?? 0) + f.importancePct);
  });
  const categoryData = Array.from(categoryMap.entries()).map(([name, value]) => ({
    name,
    value,
  }));

  // tier means for a few key features
  const tierCompareFeatures = ["age30_PER", "age30_BPM", "age30_WS_48", "age30_USGpct", "age30_MP", "age30_3PAr"];
  const tierCompareData = tierCompareFeatures.map((f) => ({
    feature: f.replace("age30_", "").replace("pct", "%").replace("_48", "/48"),
    FADED: stats.perTier.FADED[f] ?? 0,
    SURVIVED: stats.perTier.SURVIVED[f] ?? 0,
    THRIVED: stats.perTier.THRIVED[f] ?? 0,
  }));

  // confusion matrix from rankings
  const cm = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  rankings.forEach((r) => {
    cm[r.actualTier][r.predictedTier] += 1;
  });

  return (
    <div className="space-y-10">
      {/* Key findings */}
      <div className="grid gap-4 md:grid-cols-4">
        <FindingCard
          label="Test accuracy"
          value={fmtPct(metadata.testAccuracy, 1)}
          sub={`CV: ${fmtPct(metadata.cvMean, 1)} ± ${(metadata.cvStd * 100).toFixed(1)}pp`}
        />
        <FindingCard
          label="F1 weighted"
          value={metadata.f1Weighted.toFixed(3)}
          sub={`F1 macro: ${metadata.f1Macro.toFixed(3)}`}
        />
        <FindingCard label="Train / test" value={`${metadata.nTrain} / ${metadata.nTest}`} sub="80/20 split" />
        <FindingCard
          label="Best hyperparameters"
          value={`${metadata.bestParams["classifier__n_estimators"]} trees`}
          sub={`depth ${metadata.bestParams["classifier__max_depth"]}, min-leaf ${metadata.bestParams["classifier__min_samples_leaf"]}`}
        />
      </div>

      {/* Feature importance */}
      <div className="card p-6">
        <div className="mb-6 flex items-baseline justify-between">
          <div>
            <div className="font-display text-xl font-semibold">Top 15 features</div>
            <div className="text-sm text-white/50">Feature importance from the Random Forest</div>
          </div>
        </div>
        <div className="h-[520px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={topImportances} layout="vertical" margin={{ left: 50, right: 30 }}>
              <defs>
                <linearGradient id="impGrad" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#fb923c" stopOpacity={0.4} />
                  <stop offset="100%" stopColor="#f97316" stopOpacity={1} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" horizontal={false} />
              <XAxis type="number" stroke="#9ca3af" fontSize={11} />
              <YAxis
                type="category"
                dataKey="name"
                width={170}
                stroke="#9ca3af"
                fontSize={11}
                tick={{ fill: "#d1d5db" }}
              />
              <Tooltip
                contentStyle={{
                  background: "#0b0f17",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: "12px",
                }}
                formatter={(v: number) => [`${v.toFixed(2)}%`, "Importance"]}
              />
              <Bar dataKey="value" fill="url(#impGrad)" radius={[0, 8, 8, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Category breakdown + tier compare */}
      <div className="grid gap-6 lg:grid-cols-[1fr_1.4fr]">
        <div className="card p-6">
          <div className="mb-4">
            <div className="font-display text-xl font-semibold">Where does importance live?</div>
            <div className="text-sm text-white/50">Who-you-are-at-30 dominates</div>
          </div>
          <div className="h-[320px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={categoryData}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={60}
                  outerRadius={110}
                  paddingAngle={3}
                  stroke="#07090e"
                  strokeWidth={3}
                >
                  {categoryData.map((entry, idx) => (
                    <Cell key={idx} fill={CATEGORY_COLORS[idx % CATEGORY_COLORS.length]} />
                  ))}
                </Pie>
                <Legend
                  verticalAlign="bottom"
                  height={60}
                  formatter={(v) => <span style={{ color: "#d1d5db", fontSize: 12 }}>{v}</span>}
                />
                <Tooltip
                  contentStyle={{
                    background: "#0b0f17",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: "12px",
                  }}
                  formatter={(v: number) => [`${v.toFixed(1)}%`, "Share"]}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-6">
          <div className="mb-4">
            <div className="font-display text-xl font-semibold">Stats by tier, age 30</div>
            <div className="text-sm text-white/50">Who THRIVED looked different from who FADED — at 30.</div>
          </div>
          <div className="h-[320px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={tierCompareData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="feature" stroke="#9ca3af" fontSize={11} />
                <YAxis stroke="#9ca3af" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    background: "#0b0f17",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: "12px",
                  }}
                />
                <Legend formatter={(v) => <span style={{ color: "#d1d5db", fontSize: 12 }}>{v}</span>} />
                <Bar dataKey="FADED" fill={TIER_COLORS.FADED.hex} radius={[4, 4, 0, 0]} />
                <Bar dataKey="SURVIVED" fill={TIER_COLORS.SURVIVED.hex} radius={[4, 4, 0, 0]} />
                <Bar dataKey="THRIVED" fill={TIER_COLORS.THRIVED.hex} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Per-class performance */}
      <div className="card p-6">
        <div className="mb-6">
          <div className="font-display text-xl font-semibold">Per-class performance</div>
          <div className="text-sm text-white/50">The model is confident on FADE, uncertain on THRIVE</div>
        </div>
        <div className="grid gap-4 md:grid-cols-3">
          {(["FADED", "SURVIVED", "THRIVED"] as const).map((tier) => {
            const m = metadata.perClass[tier];
            return (
              <div key={tier} className="rounded-2xl border border-white/10 bg-white/[0.02] p-5">
                <div className="mb-4 flex items-center justify-between">
                  <span
                    className="text-sm font-bold uppercase tracking-widest"
                    style={{ color: TIER_COLORS[tier].hex }}
                  >
                    {tier}
                  </span>
                </div>
                <MetricLine label="Precision" value={m.precision} />
                <MetricLine label="Recall" value={m.recall} />
                <MetricLine label="F1" value={m.f1} />
              </div>
            );
          })}
        </div>
      </div>

      {/* Confusion matrix */}
      <div className="card p-6">
        <div className="mb-6">
          <div className="font-display text-xl font-semibold">Confusion matrix</div>
          <div className="text-sm text-white/50">
            All 162 training players — rows are actual, columns are predicted.
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="mx-auto">
            <thead>
              <tr>
                <th></th>
                {(["FADED", "SURVIVED", "THRIVED"] as const).map((t) => (
                  <th key={t} className="px-4 pb-3 text-center text-xs uppercase tracking-widest text-white/50">
                    pred {t}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(["FADED", "SURVIVED", "THRIVED"] as const).map((t, row) => {
                const total = cm[row].reduce((a, b) => a + b, 0) || 1;
                return (
                  <tr key={t}>
                    <th className="pr-4 text-right text-xs uppercase tracking-widest text-white/50">
                      actual {t}
                    </th>
                    {cm[row].map((val, col) => {
                      const intensity = val / total;
                      return (
                        <td key={col} className="p-1">
                          <div
                            className="flex h-16 w-24 flex-col items-center justify-center rounded-xl border border-white/5 font-mono"
                            style={{
                              background:
                                row === col
                                  ? `rgba(52, 211, 153, ${0.08 + intensity * 0.35})`
                                  : `rgba(248, 113, 113, ${0.08 + intensity * 0.35})`,
                            }}
                          >
                            <span className="text-2xl font-bold text-white">{val}</span>
                            <span className="text-[0.65rem] text-white/50">
                              {(intensity * 100).toFixed(0)}%
                            </span>
                          </div>
                        </td>
                      );
                    })}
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

function FindingCard({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="card p-5">
      <div className="stat-label">{label}</div>
      <div className="mt-2 font-display text-2xl font-bold">{value}</div>
      <div className="mt-1 text-xs text-white/40">{sub}</div>
    </div>
  );
}

function MetricLine({ label, value }: { label: string; value: number }) {
  return (
    <div className="mb-2 flex items-center justify-between text-sm">
      <span className="text-white/60">{label}</span>
      <span className="font-mono text-white">{value.toFixed(3)}</span>
    </div>
  );
}
