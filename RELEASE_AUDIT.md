# v1.0 release audit — 13 November 2026

**Release purpose:** portfolio consolidation and reproducibility, not scientific novelty or publication.

## Provenance and scope

The starting point is the complete archived `entropic_mot_week16_portfolio_research_v0_16.zip` (Weeks 1–16). The v1.0 pass reorganised the README and added release documentation, packaging metadata, a consolidated 28-page report, a two-page brief and a reproducibility workflow. It did **not** change the numerical solver source or historical rational certificate data.

## Checks completed in this finalisation environment

- [x] v0.16 archive extracted cleanly.
- [x] Full original regression suite: **335 passed** on this machine.
- [x] Standalone Week 11 normal/lognormal input rational verifier completed successfully.
- [x] Standalone Week 12 lifted lognormal verifier completed successfully.
- [x] Standalone Week 13 cellwise verifier completed successfully.
- [x] Week 14 and Week 16 standalone rational certificate verifiers completed successfully.
- [x] v1.0 LaTeX research report compiles: **28 pages** (A4), with table of contents.
- [x] Scientific limitations, residual definitions, prior art and negative results included in report.
- [ ] External theorem/proof scrutiny: explicitly **deferred at the user's request**.
- [ ] Author sign-off on GitHub identity, licensing, assistance disclosure and dissemination policy.

The exact final state and code hash checks are recorded in a machine-generated verification log and release manifest. Do not interpret a checked code test as independent proof review.

## Known scientific limitations

1. Continuous outer enclosures may be conservative; exact continuous MOT extrema were not identified.
2. Rational verification relies on the correctness of the analytical capacity/projection derivations and exact coefficient routines; no proof assistant or external referee was used.
3. Tang's SNS code reproduction and 800-state paper speedup were not established.
4. Solver speed comparisons are small/synthetic and platform-specific; negative cases are retained.
5. No actual bid/ask option surface, hedging costs, or profitability study is included.
6. Some published papers were reviewed through accessible versions rather than an exhaustive published-version line-by-line check.

## Files intended for public-facing portfolio

- `paper/portfolio_research_report_v1_0.pdf`
- `portfolio/portfolio_research_brief_v1_0.pdf`
- `portfolio/CV_ENTRY.md`
- `README.md`
- `REPRODUCE.md`
- `src/mot_finance/`, `tests/`, `experiments/` and `results/`

Keep the release private until the owner approves the author identity and usage licence.
