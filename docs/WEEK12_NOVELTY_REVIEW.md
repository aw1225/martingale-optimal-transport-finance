# Week 12 literature / novelty assessment — scope and provenance

**Source audit date: 12 November 2026.** This is an internal research-positioning assessment, not a systematic or exhaustive novelty search.

Established work:
- Guo & Obłój (2019, Annals of Applied Probability, DOI 10.1214/19-AAP1481): discrete approximations, relaxed martingale constraints, convergence of price bounds, entropic regularisation.
- Eckstein, Guo, Lim & Obłój (2021, SIAM Journal on Financial Mathematics, DOI 10.1137/19M1286256): robust pricing/hedging numerics and additional marginal constraints.
- Beiglböck & Juillet (2021, Trans AMS, DOI 10.1090/tran/8380): shadow couplings and the structural geometry of martingale couplings.
- Tang et al. (2026, DOI 10.1007/s40687-026-00637-8): efficient entropic algorithms under martingale-type constraints.

Claims responsibly supported by this repository:
- A specific implementable, auditable combination of *rational Gaussian bin enclosures*, *rounded-barycentre-safe terminal cell capacities*, and *exact-fraction corrected LP dual bounds*.
- Measured reduction in width of rigorously defended outer price enclosures under fixed financial input assumptions.
- Independent standard-library re-verification of all coefficients, weak dual bounds and displayed rounded endpoints.

Claims **not** established:
- That cellwise lifted capacity inequalities have never been used elsewhere.
- That rational verification of robust option prices is novel.
- Any publishable theorem or new computational-complexity bound.
- Strict global efficiency over existing solvers.

**Next serious paper milestone:** ask a mathematical-finance researcher to assess related extended-formulation work; compare against direct semi-infinite dual methods and high-quality interval-LP solvers; test a second marginal model and more exotic payoffs. Until then label this a *research working note* or an *independent computational financial mathematics project*, not a submitted paper.
