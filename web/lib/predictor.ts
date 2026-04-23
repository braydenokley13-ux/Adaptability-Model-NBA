import type { FeatureImportance, TrainingStats } from "./data";

/**
 * JS-side adaptability scorer.
 *
 * The real model is a Random Forest (scikit-learn). Its serialized .pkl is not
 * committed to the repo, so we approximate its behavior for custom inputs using
 * a transparent additive model:
 *
 *   score_tier = sum over features of
 *     importance(f) * direction(f, tier) * z(f, value)
 *
 * where direction(f, tier) is the sign of (mean_tier(f) - mean_overall(f)) — i.e.
 * features that the real model's training distribution associates with a tier
 * push toward that tier. Scores are then softmax'd into probabilities.
 *
 * This is deliberately simple, deterministic, and respects the training
 * distribution + RF importances. For the 162 training players we don't use this
 * path at all — we serve the true RF predictions from rankings.json.
 */

export type TierLabel = "FADED" | "SURVIVED" | "THRIVED";
export const TIERS: TierLabel[] = ["FADED", "SURVIVED", "THRIVED"];

export interface PredictionResult {
  probabilities: Record<TierLabel, number>;
  predictedLabel: TierLabel;
  confidence: "LOW" | "MEDIUM" | "HIGH";
  topPositive: { feature: string; contribution: number; description: string }[];
  topNegative: { feature: string; contribution: number; description: string }[];
  interpretation: string;
}

function zscore(value: number, mean: number, std: number): number {
  if (!Number.isFinite(std) || std === 0) return 0;
  return (value - mean) / std;
}

function softmax(xs: number[]): number[] {
  const max = Math.max(...xs);
  const exps = xs.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function describeFeature(name: string, value: number, mean: number, z: number): string {
  const dir = z > 0 ? "above" : "below";
  const mag = Math.abs(z) > 1.5 ? "significantly" : Math.abs(z) > 0.5 ? "moderately" : "slightly";
  if (name.startsWith("age30_")) {
    const stat = name.replace("age30_", "").replace("pct", "%").replace("_", "/");
    return `${stat} at age 30 is ${mag} ${dir} average (${value.toFixed(2)} vs ${mean.toFixed(2)})`;
  }
  if (name.startsWith("delta_")) {
    const [_, stat, age] = name.split("_");
    const chgDir = value > 0 ? "increased" : "decreased";
    return `${stat.replace("pct", "%")} ${chgDir} by ${Math.abs(value).toFixed(2)} by age ${age}`;
  }
  if (name.startsWith("total_")) {
    const stat = name.replace("total_", "").replace("_change", "").replace("pct", "%");
    const chgDir = value > 0 ? "increased" : "decreased";
    return `Total ${stat} ${chgDir} by ${Math.abs(value).toFixed(3)} from 30→33`;
  }
  if (name.startsWith("adaptation_velocity_")) {
    const stat = name.replace("adaptation_velocity_", "").replace("pct", "%");
    return `Adaptation rate for ${stat}: ${value.toFixed(3)}/yr`;
  }
  if (name === "seasons_at_30") return `${Math.round(value)} NBA seasons by age 30`;
  if (name === "career_high_USG") return `Career-high USG% of ${value.toFixed(1)}`;
  if (name === "career_avg_BPM") return `Career-average BPM of ${value.toFixed(2)} before 30`;
  return `${name}: ${value.toFixed(2)}`;
}

export function predict(
  features: Record<string, number | null>,
  stats: TrainingStats,
  importances: FeatureImportance[],
): PredictionResult {
  const contribByTier: Record<TierLabel, number> = {
    FADED: 0,
    SURVIVED: 0,
    THRIVED: 0,
  };

  const perFeatureContribution: Array<{
    feature: string;
    contribution: number; // contribution toward *predicted* tier; signed by tier-direction alignment
    directed: number; // signed importance toward THRIVED - FADED axis for display
    description: string;
  }> = [];

  for (const { feature, importance } of importances) {
    const v = features[feature];
    if (v === null || v === undefined || !Number.isFinite(v as number)) continue;
    const value = v as number;
    const mean = stats.mean[feature];
    const std = stats.std[feature];
    if (mean === null || std === null || std === undefined) continue;
    const z = zscore(value, mean, std);

    // per-tier push: importance * (tier_mean - overall_mean) / std, scaled by z
    for (const tier of TIERS) {
      const tm = stats.perTier[tier][feature];
      if (tm === null || tm === undefined) continue;
      const tierDelta = (tm - mean) / (std && std > 0 ? std : 1);
      contribByTier[tier] += importance * tierDelta * z;
    }

    // "THRIVED vs FADED" directional importance for narrative
    const thrivedM = stats.perTier.THRIVED[feature];
    const fadedM = stats.perTier.FADED[feature];
    if (thrivedM !== null && fadedM !== null) {
      const axis = (thrivedM - fadedM) / (std && std > 0 ? std : 1);
      const directed = importance * axis * z; // >0 means this feature/value pushes toward THRIVED
      perFeatureContribution.push({
        feature,
        contribution: directed,
        directed,
        description: describeFeature(feature, value, mean, z),
      });
    }
  }

  // Temperature dials softness; tuned so the output roughly matches observed
  // probability spread in rankings.json (rarely > 0.6, often ~0.4).
  const TEMPERATURE = 12;
  const logits = TIERS.map((t) => contribByTier[t] * TEMPERATURE);
  const probsArr = softmax(logits);
  const probabilities = {
    FADED: probsArr[0],
    SURVIVED: probsArr[1],
    THRIVED: probsArr[2],
  };

  const predictedLabel = (Object.entries(probabilities) as [TierLabel, number][]).reduce(
    (best, cur) => (cur[1] > best[1] ? cur : best),
  )[0];

  const maxP = Math.max(...Object.values(probabilities));
  const confidence: PredictionResult["confidence"] =
    maxP >= 0.6 ? "HIGH" : maxP >= 0.4 ? "MEDIUM" : "LOW";

  // For the shown factors, orient by the predicted label
  const orient = predictedLabel === "FADED" ? -1 : predictedLabel === "THRIVED" ? 1 : 0;
  const sorted = [...perFeatureContribution].sort(
    (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution),
  );

  const topPositive = sorted
    .filter((c) => (orient >= 0 ? c.directed > 0 : c.directed < 0))
    .slice(0, 5);
  const topNegative = sorted
    .filter((c) => (orient >= 0 ? c.directed < 0 : c.directed > 0))
    .slice(0, 5);

  const pctStr = `${(maxP * 100).toFixed(0)}%`;
  let opening: string;
  if (predictedLabel === "THRIVED") {
    opening = `The model projects this profile to THRIVE past age 35 (${pctStr} probability).`;
  } else if (predictedLabel === "SURVIVED") {
    opening = `The model projects a SURVIVE trajectory — a useful rotation player into the late 30s (${pctStr}).`;
  } else {
    opening = `The model projects this profile to FADE before age 35+ becomes productive (${pctStr}).`;
  }
  const interpretation =
    opening +
    (topPositive.length ? `  Key strength: ${topPositive[0].description}.` : "") +
    (topNegative.length ? `  Main concern: ${topNegative[0].description}.` : "");

  return {
    probabilities,
    predictedLabel,
    confidence,
    topPositive,
    topNegative,
    interpretation,
  };
}
