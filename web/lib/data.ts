import { promises as fs } from "node:fs";
import path from "node:path";

export interface Ranking {
  player: string;
  predictedTier: 0 | 1 | 2;
  predictedLabel: "FADED" | "SURVIVED" | "THRIVED";
  probFaded: number;
  probSurvived: number;
  probThrived: number;
  confidence: "LOW" | "MEDIUM" | "HIGH";
  actualTier: 0 | 1 | 2;
  actualLabel: "FADED" | "SURVIVED" | "THRIVED";
  correct: boolean;
}

export interface FeatureRow {
  player: string;
  tier: 0 | 1 | 2;
  [key: string]: number | string | null;
}

export interface FeatureImportance {
  feature: string;
  importance: number;
  importancePct: number;
  cumulativePct: number;
}

export interface TrainingStats {
  mean: Record<string, number | null>;
  std: Record<string, number | null>;
  perTier: Record<"FADED" | "SURVIVED" | "THRIVED", Record<string, number | null>>;
  tierCounts: Record<"FADED" | "SURVIVED" | "THRIVED", number>;
}

export interface ModelMetadata {
  testAccuracy: number;
  f1Weighted: number;
  f1Macro: number;
  perClass: Record<
    "FADED" | "SURVIVED" | "THRIVED",
    { precision: number; recall: number; f1: number }
  >;
  cvMean: number;
  cvStd: number;
  nTrain: number;
  nTest: number;
  featureColumns: string[];
  bestParams: Record<string, string | number>;
}

const DATA_DIR = path.join(process.cwd(), "public", "data");

async function readJson<T>(file: string): Promise<T> {
  const raw = await fs.readFile(path.join(DATA_DIR, file), "utf8");
  return JSON.parse(raw) as T;
}

export async function getRankings() {
  return readJson<Ranking[]>("rankings.json");
}
export async function getFeatures() {
  return readJson<FeatureRow[]>("features.json");
}
export async function getFeatureImportances() {
  return readJson<FeatureImportance[]>("feature_importances.json");
}
export async function getTrainingStats() {
  return readJson<TrainingStats>("training_stats.json");
}
export async function getMetadata() {
  return readJson<ModelMetadata>("metadata.json");
}
