# Week 15 release notes (13 Nov 2026)

## Scope

A source-level technical audit of Tang et al., arXiv:2508.17641v1 (2025) / *Research in Mathematical Sciences* 13:59 (2026), and a **finite-dimensional formulation-level reproduction**. No claims of reproducing Sinkhorn-Newton-Sparse or improving it.

## New files

- `docs/WEEK15_TANG_DEEP_TECHNICAL_AUDIT.{md,pdf}` — seven-to-eight-page paper study, proof assumptions, dual derivation, method comparison, precise research acceptance criteria.
- `docs/WEEK15_NEXT_RESEARCH_PLAN.md` — recommended work to complete a substantial and defensible portfolio project.
- `src/mot_finance/tang_reference.py` — independent finite relaxed martingale LP and Tang dual evaluator, analytic gradient/Hessian action.
- `experiments/15_tang_overlap_and_relaxation.py` — deterministic finite LP and small entropy-dual diagnostic.
- `tests/test_week15_tang_reference.py` — independent LP parity, monotonicity, relaxed counterexample, derivative checks.
- `results/week15_relaxation_vs_exact.csv`, `results/week15_tang_dual_small_case.csv`, `results/week15_relaxation_effect.png` — deterministic results (timing columns machine dependent).

## Source interpretation

Our earlier exact entropic solver has a different objective from Tang's positive-budget relaxed entropy-slack formulation. The main paper theorem is about regularisation penalty as the inverse entropy parameter grows; its SNS performance claims are empirical. The new reference implementation validates overlapping LP models but is NOT SNS.

## Verified commands

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python experiments/15_tang_overlap_and_relaxation.py
python -O -S scripts/verify_week14_certificates.py
```

The full test suite and the Week 14 certificate verifier were run in the authoring environment. Verification should be rerun after any edit to the exact-rational certificate code.

## Current limitations

- An exact source/version diff against the 2026 publication was not performed.
- No implementation or runtime benchmark of Tang's Algorithms 1–2 (SNS) yet.
- We have not externally peer-reviewed the project's lifted/cellwise continuous-price enclosure proofs.
- The numerical LP and entropic diagnostics are floating-point, while prior rational continuous-price certificates are separately verified.
