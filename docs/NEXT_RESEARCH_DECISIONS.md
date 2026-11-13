# Next technical decisions after v0.16

The project is already substantial and does **not** need publication to be valuable. Avoid expanding into another sequence of small weekly features without a clear scientific objective.

1. **Independent mathematical review (highest priority):** ask a numerical analysis / mathematical finance researcher to scrutinise the continuum projection lemma, sign conventions and quantisation-to-lifted capacity tangents, exact rational Gaussian tail bounds, and assumptions behind weak-dual price enclosures. Mark each proof as checked externally only when review actually occurs.
2. **Code-quality closure:** consider CI in GitHub Actions, a pinned environment / lock file, API docstrings, deterministic benchmark data and hardware metadata, and an explicit license if sharing publicly.
3. **True authors' algorithm comparison:** obtain the published Tang et al. article version and, if available, implementation; benchmark their 800-state data against ours with matched relaxation and entropy parameters. Until then, do not claim to reproduce their published speedups.
4. **Polish the final report:** reorganise appendices so that every theorem explicitly states assumptions and supports the exact implementation; preserve failed/stalled solver cases. The v0.16 report is a 20-page consolidated working draft, not peer-reviewed.
5. **Optional financial extension only:** actual option chains with arbitrage repair, bid/ask uncertainty and disciplined data licensing. Do not let data collection displace mathematical validation.

User intervention is only needed for optional supervisor proof review, sharing the repository, and sourcing licensed market data. No user action was needed for v0.16 computational implementation.
