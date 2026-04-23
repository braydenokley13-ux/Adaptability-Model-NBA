"""Build web-ready JSON from the repo's CSV artefacts.

Produces:
  web/public/data/rankings.json        # predictions for the 162 training players
  web/public/data/training_stats.json  # per-feature mean/std, plus per-tier means
  web/public/data/features.json        # raw feature values per player (for sliders pre-fill)
  web/public/data/feature_importances.json
  web/public/data/metadata.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "data"
OUT.mkdir(parents=True, exist_ok=True)

TIER_LABELS = {0: "FADED", 1: "SURVIVED", 2: "THRIVED"}


def _clean(v):
    if v is None:
        return None
    try:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
    except TypeError:
        pass
    return v


def main() -> None:
    rankings = pd.read_csv(ROOT / "outputs" / "adaptability_rankings.csv")
    training = pd.read_csv(ROOT / "data" / "processed" / "training_data.csv")
    importances = pd.read_csv(ROOT / "models" / "feature_importances.csv")
    metadata = json.loads((ROOT / "models" / "training_metadata.json").read_text())

    feature_cols = metadata["feature_columns"]

    # --- rankings.json (lightweight, for list views) ---
    rankings_records = []
    for _, row in rankings.iterrows():
        rankings_records.append(
            {
                "player": row["Player"],
                "predictedTier": int(row["Predicted_Tier"]),
                "predictedLabel": row["Predicted_Label"],
                "probFaded": float(row["Prob_FADED"]),
                "probSurvived": float(row["Prob_SURVIVED"]),
                "probThrived": float(row["Prob_THRIVED"]),
                "confidence": row["Confidence"],
                "actualTier": int(row["Actual_Tier"]),
                "actualLabel": row["Actual_Label"],
                "correct": bool(row["Correct"]),
            }
        )
    (OUT / "rankings.json").write_text(json.dumps(rankings_records, indent=2))

    # --- features.json (per-player feature values, for predict pre-fill) ---
    features_records = []
    for _, row in training.iterrows():
        rec = {"player": row["Player"], "tier": int(row["adaptability_tier"])}
        for col in feature_cols:
            rec[col] = _clean(row[col]) if col in row else None
        features_records.append(rec)
    (OUT / "features.json").write_text(json.dumps(features_records, indent=2))

    # --- training_stats.json (means/stds overall and per tier) ---
    overall_mean = training[feature_cols].mean(numeric_only=True)
    overall_std = training[feature_cols].std(numeric_only=True)

    per_tier = {}
    for tier, label in TIER_LABELS.items():
        sub = training[training["adaptability_tier"] == tier]
        per_tier[label] = {
            col: _clean(float(sub[col].mean())) for col in feature_cols
        }

    stats = {
        "mean": {col: _clean(float(overall_mean[col])) for col in feature_cols},
        "std": {col: _clean(float(overall_std[col])) for col in feature_cols},
        "perTier": per_tier,
        "tierCounts": {
            TIER_LABELS[int(t)]: int(c)
            for t, c in training["adaptability_tier"].value_counts().items()
        },
    }
    (OUT / "training_stats.json").write_text(json.dumps(stats, indent=2))

    # --- feature_importances.json ---
    imp_records = [
        {
            "feature": r["feature"],
            "importance": float(r["importance"]),
            "importancePct": float(r["importance_pct"]),
            "cumulativePct": float(r["cumulative_pct"]),
        }
        for _, r in importances.iterrows()
    ]
    (OUT / "feature_importances.json").write_text(json.dumps(imp_records, indent=2))

    # --- metadata.json (trimmed) ---
    meta_out = {
        "testAccuracy": metadata["test_results"]["accuracy"],
        "f1Weighted": metadata["test_results"]["f1_weighted"],
        "f1Macro": metadata["test_results"]["f1_macro"],
        "perClass": metadata["test_results"]["per_class"],
        "cvMean": metadata["baseline_cv"]["cv_mean"],
        "cvStd": metadata["baseline_cv"]["cv_std"],
        "nTrain": metadata["n_train"],
        "nTest": metadata["n_test"],
        "featureColumns": feature_cols,
        "bestParams": metadata["tuning_results"]["best_params"],
    }
    (OUT / "metadata.json").write_text(json.dumps(meta_out, indent=2))

    print(f"Wrote {OUT}")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
