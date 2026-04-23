import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
}

export const TIER_COLORS = {
  THRIVED: {
    text: "text-thrived",
    bg: "bg-thrived/15",
    border: "border-thrived/30",
    ring: "ring-thrived/40",
    hex: "#34d399",
  },
  SURVIVED: {
    text: "text-survived",
    bg: "bg-survived/15",
    border: "border-survived/30",
    ring: "ring-survived/40",
    hex: "#fbbf24",
  },
  FADED: {
    text: "text-faded",
    bg: "bg-faded/15",
    border: "border-faded/30",
    ring: "ring-faded/40",
    hex: "#f87171",
  },
} as const;

export type TierLabel = keyof typeof TIER_COLORS;

export function fmtPct(p: number, digits = 1) {
  return `${(p * 100).toFixed(digits)}%`;
}
