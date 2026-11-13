# Reproducibility guide — v1.0

## What is fixed and what is not

The repository contains deterministic synthetic input configurations and saved results. CSV values and exact arithmetic price certificates are the reproducibility targets. Wall-clock timing values vary with CPU, operating system, Python, BLAS implementation and SciPy's HiGHS version. Iteration counts may also shift across solver implementations. Scientific claims must be checked against independent physical residuals and signed objectives rather than raw solver status flags.

The specific environment used for this release is recorded in [`ENVIRONMENT_TESTED.json`](ENVIRONMENT_TESTED.json). The source tree has not been re-engineered into a new numerical method during the portfolio finalisation stage.

## 1. Installation

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -e ".[dev]"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
py -m pytest -q
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
```

Editable-install packaging requires online access to obtain missing dependencies. For an offline machine with dependencies already installed, set `PYTHONPATH=src` and run scripts from the repository root.

## 2. Fast exact certificate check

The following checker runs under Python's `-S` option, avoiding third-party site-package imports, and under `-O`, so all security-relevant checks must use explicit exceptions rather than assertions:

```bash
python -O -S scripts/verify_week16_certificates.py
```

It rebuilds the normal marginal enclosures and LP certificate inputs and checks all eight Week 16 rational outer intervals. An altered source hash, multiplier or price value is rejected.

## 3. Full historical exact checks

Run independently; the more expensive large rational lognormal cases can take significantly longer than the quick tests:

```bash
python -O -S scripts/verify_week11_certificates.py
python -O -S scripts/verify_week12_certificates.py
python -O -S scripts/verify_week13_certificates.py
python -O -S scripts/verify_week14_certificates.py
python -O -S scripts/verify_week16_certificates.py
```

Each checker prints its verification status. Do not mark a release checked unless the relevant command exits successfully in the actual release archive.

## 4. Representative numerical experiments

```bash
python experiments/01_toy_bounds.py
python experiments/02_newton_vs_lbfgs.py
python experiments/03_scaling_matrixfree.py
python experiments/06_continuous_marginals.py
python experiments/16_tang_and_bachelier.py
```

The complete historical suite also contains the 7–14 continuous certificate-generation and lifted LP experiments. These are more CPU-expensive than checking stored certificates. Re-running generators overwrites corresponding result CSVs/PNGs; consider doing so in a fresh working copy to preserve the released reference data.

## 5. Rebuilding PDFs

With TeX Live/LaTeX installed:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error portfolio_research_report_v1_0.tex
pdflatex -interaction=nonstopmode -halt-on-error portfolio_research_report_v1_0.tex
cd ../portfolio
pdflatex -interaction=nonstopmode -halt-on-error portfolio_research_brief_v1_0.tex
```

The PDF should render correctly and should be inspected after editing or re-generating embedded figures.

## 6. Reading objective and error records correctly

- `gradient_inf`: stationarity residual, **not** a financial certificate.
- `marginal_inf` / `column_inf`: independent marginal constraint residuals.
- `martingale_conditional_inf`: worst conditional first-moment discrepancy over source bins.
- `drift_budget_excess`: excess beyond the deliberately relaxed finite martingale budget.
- `uncertified_objective_difference`: **not** a primal–dual gap if the current entropy candidate is infeasible.
- `verified_lower` / `verified_upper`: conservative outer endpoints after rational weak duality and projection-error allowances, **not** exact optimal continuous prices.

## 7. Failure protocol

Record the exact command, CPU/time limit, installed package versions, traceback and output file; avoid altering tolerance and claiming the original result. A new machine-specific outcome should be stored separately rather than silently replacing the benchmark. Check `RELEASE_AUDIT.md` for the reported verification on the packaging machine.
