"use client";

import { useMemo, useState, useEffect } from "react";
import { Sparkles, Shuffle, Info } from "lucide-react";
import type {
  FeatureImportance,
  FeatureRow,
  Ranking,
  TrainingStats,
} from "@/lib/data";
import { predict, TIERS } from "@/lib/predictor";
import { ProbabilityBar } from "./ProbabilityBar";
import { TierBadge } from "./TierBadge";
import { cn, fmtPct, TIER_COLORS } from "@/lib/utils";

interface SliderDef {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  hint?: string;
  format?: (v: number) => string;
}

const AGE30_SLIDERS: SliderDef[] = [
  { key: "age30_PER", label: "PER (Player Efficiency)", min: 5, max: 35, step: 0.1, default: 15, hint: "League avg ≈ 15" },
  { key: "age30_BPM", label: "BPM (Box Plus/Minus)", min: -6, max: 12, step: 0.1, default: 0 },
  { key: "age30_WS_48", label: "WS/48 (Win Shares / 48)", min: -0.05, max: 0.3, step: 0.005, default: 0.1, format: (v) => v.toFixed(3) },
  { key: "age30_USGpct", label: "USG% (Usage rate)", min: 8, max: 40, step: 0.1, default: 20 },
  { key: "age30_ASTpct", label: "AST% (Assist rate)", min: 2, max: 55, step: 0.5, default: 15 },
  { key: "age30_3PAr", label: "3PAr (3-pt attempt rate)", min: 0, max: 0.8, step: 0.01, default: 0.25, format: (v) => v.toFixed(2) },
  { key: "age30_TSpct", label: "TS% (True shooting)", min: 0.4, max: 0.7, step: 0.005, default: 0.55, format: (v) => (v * 100).toFixed(1) + "%" },
  { key: "age30_MP", label: "Minutes played", min: 200, max: 3500, step: 50, default: 2000, format: (v) => v.toFixed(0) },
];

const DELTA_SLIDERS: SliderDef[] = [
  { key: "delta_USGpct_33", label: "USG% change 30→33", min: -15, max: 10, step: 0.5, default: 0 },
  { key: "delta_ASTpct_33", label: "AST% change 30→33", min: -15, max: 15, step: 0.5, default: 0 },
  { key: "delta_3PAr_33", label: "3PAr change 30→33", min: -0.2, max: 0.3, step: 0.01, default: 0, format: (v) => v.toFixed(2) },
  { key: "delta_TSpct_33", label: "TS% change 30→33", min: -0.1, max: 0.1, step: 0.005, default: 0, format: (v) => v.toFixed(3) },
  { key: "delta_BPM_33", label: "BPM change 30→33", min: -8, max: 5, step: 0.1, default: 0 },
  { key: "delta_MP_33", label: "Minutes change 30→33", min: -2000, max: 500, step: 50, default: 0, format: (v) => v.toFixed(0) },
];

const CONTEXT_SLIDERS: SliderDef[] = [
  { key: "seasons_at_30", label: "Seasons by age 30", min: 1, max: 14, step: 1, default: 8 },
  { key: "career_high_USG", label: "Career-high USG%", min: 8, max: 45, step: 0.5, default: 25 },
];

function featuresFromSliders(values: Record<string, number>): Record<string, number | null> {
  const f: Record<string, number | null> = {};
  // Copy direct fields
  for (const k of Object.keys(values)) f[k] = values[k];

  // Interpolate deltas at 31, 32 as linear fractions of the 33 delta
  const frac = (x: number, step: number) => (values[x] ?? 0) * step;
  for (const stat of ["USGpct", "ASTpct", "3PAr", "TSpct", "BPM", "MP"]) {
    const k33 = `delta_${stat}_33`;
    const v33 = values[k33] ?? 0;
    f[`delta_${stat}_31`] = v33 / 3;
    f[`delta_${stat}_32`] = (v33 * 2) / 3;
    f[`delta_${stat}_33`] = v33;
  }
  f["delta_WS_48_31"] = 0;
  f["delta_WS_48_32"] = 0;
  f["delta_WS_48_33"] = 0;
  f["delta_PER_31"] = 0;
  f["delta_PER_32"] = 0;
  f["delta_PER_33"] = 0;

  // Trends
  f["total_USGpct_change"] = values["delta_USGpct_33"] ?? 0;
  f["total_ASTpct_change"] = values["delta_ASTpct_33"] ?? 0;
  f["total_3PAr_change"] = values["delta_3PAr_33"] ?? 0;
  f["total_TSpct_change"] = values["delta_TSpct_33"] ?? 0;
  f["adaptation_velocity_USG"] = (values["delta_USGpct_33"] ?? 0) / 3;
  f["adaptation_velocity_3PAr"] = (values["delta_3PAr_33"] ?? 0) / 3;

  // Career avg BPM: loosely tied to BPM at 30
  f["career_avg_BPM"] = (values["age30_BPM"] ?? 0) * 0.8;
  f["position_code"] = 3; // default to wing
  f["seasons_at_30"] = values["seasons_at_30"] ?? 8;
  f["career_high_USG"] = values["career_high_USG"] ?? values["age30_USGpct"] ?? 25;

  return f;
}

function defaultSliderValues(): Record<string, number> {
  const out: Record<string, number> = {};
  for (const s of [...AGE30_SLIDERS, ...DELTA_SLIDERS, ...CONTEXT_SLIDERS]) {
    out[s.key] = s.default;
  }
  return out;
}

export function PredictWorkspace({
  stats,
  importances,
  features,
  rankings,
}: {
  stats: TrainingStats;
  importances: FeatureImportance[];
  features: FeatureRow[];
  rankings: Ranking[];
}) {
  const [values, setValues] = useState<Record<string, number>>(defaultSliderValues());
  const [selectedPlayer, setSelectedPlayer] = useState<string | null>(null);
  const [playerQuery, setPlayerQuery] = useState("");
  const [showPlayerList, setShowPlayerList] = useState(false);
  const [useRealPrediction, setUseRealPrediction] = useState<boolean>(false);

  const loadPlayer = (name: string) => {
    const row = features.find((f) => f.player === name);
    if (!row) return;
    const fresh = defaultSliderValues();
    for (const s of [...AGE30_SLIDERS, ...DELTA_SLIDERS, ...CONTEXT_SLIDERS]) {
      const v = row[s.key];
      if (typeof v === "number" && Number.isFinite(v)) fresh[s.key] = v;
    }
    setValues(fresh);
    setSelectedPlayer(name);
    setUseRealPrediction(true);
    setPlayerQuery("");
    setShowPlayerList(false);
  };

  const randomize = () => {
    const pool = features.filter((f) => f.tier === 2 || f.tier === 1);
    const pick = pool[Math.floor(Math.random() * pool.length)];
    if (pick) loadPlayer(pick.player);
  };

  // When sliders are manually moved, drop the "real prediction" mode
  const setValue = (key: string, v: number) => {
    setValues((prev) => ({ ...prev, [key]: v }));
    setUseRealPrediction(false);
    setSelectedPlayer(null);
  };

  const realPred = useMemo(() => {
    if (!useRealPrediction || !selectedPlayer) return null;
    return rankings.find((r) => r.player === selectedPlayer) ?? null;
  }, [useRealPrediction, selectedPlayer, rankings]);

  const customPred = useMemo(() => {
    const f = featuresFromSliders(values);
    return predict(f, stats, importances);
  }, [values, stats, importances]);

  const displayProbs = realPred
    ? {
        FADED: realPred.probFaded,
        SURVIVED: realPred.probSurvived,
        THRIVED: realPred.probThrived,
      }
    : customPred.probabilities;

  const displayLabel = realPred ? realPred.predictedLabel : customPred.predictedLabel;
  const displayConfidence = realPred ? realPred.confidence : customPred.confidence;

  const playerSuggestions = useMemo(() => {
    if (!playerQuery) return features.slice(0, 6);
    const q = playerQuery.toLowerCase();
    return features.filter((f) => f.player.toLowerCase().includes(q)).slice(0, 8);
  }, [playerQuery, features]);

  return (
    <div className="grid gap-6 lg:grid-cols-[1.1fr_1fr]">
      {/* LEFT: controls */}
      <div className="space-y-6">
        <div className="card p-6">
          <div className="mb-5 flex items-center justify-between">
            <div>
              <div className="stat-label">Load existing player</div>
              <div className="mt-1 font-display text-lg font-semibold">
                {selectedPlayer ?? "Pick from the training set"}
              </div>
            </div>
            <button onClick={randomize} className="btn-ghost text-xs">
              <Shuffle className="h-3.5 w-3.5" /> Random
            </button>
          </div>
          <div className="relative">
            <input
              value={playerQuery}
              onChange={(e) => {
                setPlayerQuery(e.target.value);
                setShowPlayerList(true);
              }}
              onFocus={() => setShowPlayerList(true)}
              onBlur={() => setTimeout(() => setShowPlayerList(false), 160)}
              placeholder="Search 162 players…"
              className="h-11 w-full rounded-xl border border-white/10 bg-white/5 px-4 text-sm placeholder:text-white/30 focus:border-court-500/60 focus:outline-none"
            />
            {showPlayerList && (
              <div className="absolute z-20 mt-2 max-h-72 w-full overflow-y-auto rounded-xl border border-white/10 bg-ink-900/95 shadow-card backdrop-blur-xl scrollbar-thin">
                {playerSuggestions.map((p) => (
                  <button
                    key={p.player}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => loadPlayer(p.player)}
                    className="flex w-full items-center justify-between px-4 py-2.5 text-left text-sm transition hover:bg-white/5"
                  >
                    <span>{p.player}</span>
                    <TierBadge
                      tier={p.tier === 2 ? "THRIVED" : p.tier === 1 ? "SURVIVED" : "FADED"}
                      size="sm"
                    />
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        <SliderPanel
          title="Age-30 baseline"
          subtitle="Who were they when the clock started?"
          defs={AGE30_SLIDERS}
          values={values}
          setValue={setValue}
        />
        <SliderPanel
          title="Adaptation 30 → 33"
          subtitle="How did the game evolve in the 3 years after 30?"
          defs={DELTA_SLIDERS}
          values={values}
          setValue={setValue}
        />
        <SliderPanel
          title="Career context"
          subtitle="Baseline experience and peak"
          defs={CONTEXT_SLIDERS}
          values={values}
          setValue={setValue}
        />
      </div>

      {/* RIGHT: prediction */}
      <div className="space-y-6 lg:sticky lg:top-24 lg:self-start">
        <div className="card overflow-hidden">
          <div className="relative p-6">
            <div className="pointer-events-none absolute inset-0 bg-gradient-to-br from-court-500/5 via-transparent to-rose-500/5" />
            <div className="relative flex items-start justify-between">
              <div>
                <div className="stat-label flex items-center gap-1.5">
                  <Sparkles className="h-3 w-3" /> Live prediction
                </div>
                <div className="mt-2 flex items-center gap-3">
                  <TierBadge tier={displayLabel} size="lg" />
                  <span className="font-mono text-xs text-white/50">{displayConfidence}</span>
                </div>
                <div className="mt-1 font-display text-2xl font-semibold">
                  {selectedPlayer ?? "Custom profile"}
                </div>
              </div>
              <div className="text-right">
                <div
                  className="font-display text-4xl font-bold"
                  style={{ color: TIER_COLORS[displayLabel].hex }}
                >
                  {fmtPct(displayProbs[displayLabel], 0)}
                </div>
                <div className="stat-label">prob. · top tier</div>
              </div>
            </div>

            <div className="relative mt-6">
              <ProbabilityBar probabilities={displayProbs} />
            </div>

            {realPred && (
              <div className="relative mt-5 flex items-center justify-between rounded-xl border border-white/5 bg-white/[0.02] px-4 py-3 text-xs">
                <span className="text-white/50">Actual historical outcome</span>
                <div className="flex items-center gap-2">
                  <TierBadge tier={realPred.actualLabel} size="sm" />
                  <span className={realPred.correct ? "text-thrived" : "text-faded"}>
                    {realPred.correct ? "✓ matched" : "✗ missed"}
                  </span>
                </div>
              </div>
            )}

            {!realPred && (
              <div className="relative mt-5 flex items-start gap-2 rounded-xl border border-court-500/20 bg-court-500/5 px-4 py-3 text-xs text-white/60">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-court-400" />
                <span>
                  This custom probability is a transparent importance-weighted z-score scorer.
                  The saved Random Forest (.pkl) isn&apos;t bundled with the web build — see README.
                </span>
              </div>
            )}
          </div>

          {/* factors */}
          <div className="border-t border-white/5 bg-ink-950/40 p-6">
            <div className="mb-3 stat-label">Interpretation</div>
            <p className="text-sm leading-relaxed text-white/75">{customPred.interpretation}</p>
          </div>
        </div>

        <div className="card p-6">
          <div className="stat-label mb-4">What&apos;s moving the score</div>
          <div className="grid gap-3">
            {customPred.topPositive.slice(0, 4).map((f) => (
              <FactorRow key={f.feature} description={f.description} positive />
            ))}
            {customPred.topNegative.slice(0, 3).map((f) => (
              <FactorRow key={f.feature} description={f.description} positive={false} />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function SliderPanel({
  title,
  subtitle,
  defs,
  values,
  setValue,
}: {
  title: string;
  subtitle: string;
  defs: SliderDef[];
  values: Record<string, number>;
  setValue: (k: string, v: number) => void;
}) {
  return (
    <div className="card p-6">
      <div className="mb-5">
        <div className="font-display text-lg font-semibold">{title}</div>
        <div className="text-xs text-white/45">{subtitle}</div>
      </div>
      <div className="grid gap-5 md:grid-cols-2">
        {defs.map((def) => (
          <SliderRow key={def.key} def={def} value={values[def.key]} onChange={(v) => setValue(def.key, v)} />
        ))}
      </div>
    </div>
  );
}

function SliderRow({
  def,
  value,
  onChange,
}: {
  def: SliderDef;
  value: number;
  onChange: (v: number) => void;
}) {
  const fmt = def.format ?? ((v: number) => v.toFixed(1));
  return (
    <label className="block">
      <div className="mb-1.5 flex items-baseline justify-between">
        <span className="text-xs font-medium text-white/70">{def.label}</span>
        <span className="font-mono text-sm text-white">{fmt(value ?? def.default)}</span>
      </div>
      <input
        type="range"
        min={def.min}
        max={def.max}
        step={def.step}
        value={value ?? def.default}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full"
      />
      {def.hint && <div className="mt-1 text-[0.7rem] text-white/35">{def.hint}</div>}
    </label>
  );
}

function FactorRow({ description, positive }: { description: string; positive: boolean }) {
  return (
    <div
      className={cn(
        "rounded-xl border px-4 py-2.5 text-sm",
        positive
          ? "border-thrived/25 bg-thrived/5 text-white/80"
          : "border-faded/25 bg-faded/5 text-white/80",
      )}
    >
      <span className={cn("mr-2 font-mono text-xs", positive ? "text-thrived" : "text-faded")}>
        {positive ? "+" : "−"}
      </span>
      {description}
    </div>
  );
}
