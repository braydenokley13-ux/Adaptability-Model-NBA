import { cn, TIER_COLORS, type TierLabel } from "@/lib/utils";

export function TierBadge({
  tier,
  size = "md",
  className,
}: {
  tier: TierLabel;
  size?: "sm" | "md" | "lg";
  className?: string;
}) {
  const c = TIER_COLORS[tier];
  const sizes = {
    sm: "px-2 py-0.5 text-[0.65rem]",
    md: "px-2.5 py-1 text-xs",
    lg: "px-3 py-1.5 text-sm",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border font-semibold uppercase tracking-[0.12em]",
        c.bg,
        c.text,
        c.border,
        sizes[size],
        className,
      )}
    >
      <span className={cn("h-1.5 w-1.5 rounded-full", c.text.replace("text-", "bg-"))} />
      {tier}
    </span>
  );
}
