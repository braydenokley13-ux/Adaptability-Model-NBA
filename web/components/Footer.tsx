export function Footer() {
  return (
    <footer className="mt-24 border-t border-white/5 bg-ink-950/60">
      <div className="mx-auto max-w-7xl px-6 py-10">
        <div className="flex flex-col items-start justify-between gap-6 md:flex-row md:items-center">
          <div>
            <div className="font-display text-lg font-semibold">Adapt or Fade</div>
            <p className="mt-1 text-sm text-white/50">
              A Random Forest on 162 players (2005–2012 cohort), 42 features, 78.8% test accuracy.
            </p>
          </div>
          <div className="flex gap-6 text-sm text-white/50">
            <a
              href="https://github.com/braydenokley13-ux/adaptability-model-nba"
              className="hover:text-white/90"
              target="_blank"
              rel="noreferrer"
            >
              GitHub
            </a>
            <a href="/podcast" className="hover:text-white/90">
              Podcast
            </a>
            <a href="/insights" className="hover:text-white/90">
              Methods
            </a>
          </div>
        </div>
        <div className="mt-6 text-xs text-white/30">
          Data: Basketball-Reference via Kaggle (1950–2017). This is a research artefact, not betting advice.
        </div>
      </div>
    </footer>
  );
}
