# Design-Induced Selection in Simulated Rating Overrides: Cross-Domain Evidence and a Discriminatory-Power Law

> Replication code for a manuscript under anonymous peer review.
> Author and affiliation information has been removed for double-blind review.

This repository reproduces every figure and table of the study. It extends an
earlier, single-dataset analysis into a quantitative law: the spurious
"upgrade-risk" gap manufactured by circular override simulations is, to first
order, the product of the system model's discriminatory power and the outcome
variance.

## Headline result

For a simulated two-stage rating system in which upgrade probability is keyed to
the system grade (the naive design), the upgrade-minus-none default-rate gap
obeys

```
gap  ~  C * Gini * p_bar * (1 - p_bar)        with  C ~ 1  for the paper's schedule
```

equivalently gap ~ Gini * Var(Y). The closed-form constant
`C = sqrt(3) * rho(pi,DR) * sigma_pi / (rho(m,U) * pi_bar)` is validated across
four upgrade schedules and five datasets (twenty schedule-dataset cells; mean
absolute relative error of C under 3 percent). When the upgrade rule is decoupled
from the system-estimated default probability, the gap collapses to within
sampling error of zero in every dataset and every decision domain. The mechanism
also reproduces when the system grade is a real, observed lender grade rather than
a simulated model score.

## Repository layout

```
.
├── data/              # public datasets (not committed; see "Data" below)
├── notebooks/         # one self-contained notebook per analysis stage
├── analysis/          # standalone scripts for the extended experiments
├── results/
│   ├── figures/       # grayscale PNG + PDF, 600 dpi, no embedded captions
│   └── tables/        # CSV result tables and intermediate score files
├── requirements.txt
└── README.md
```

## Notebooks (run in order)

| #  | Notebook | Produces |
|----|----------|----------|
| 00 | `00_data_prep` | dataset size / class-balance summary |
| 01 | `01_system_model_grades` | L2-logistic out-of-fold PD, Gini, 7-grade quantiles |
| 02 | `02_dgm_replication` | three DGMs; 500-replication gap and grade_diff odds ratio |
| 03 | `03_gap_vs_gini_law` | the Gap-vs-Gini and Gap-vs-(Gini*Var) law figure |
| 04 | `04_theory_verification` | backbone identity, sigma_DR, closed-form C, multi-schedule, general-G |
| 05 | `05_parameter_sensitivity` | gap over an override-rate x upgrade-spread grid |
| 06 | `06_leakage_aware_validation` | XGBoost nested feature sets, fold balance, SHAP |
| 07 | `07_credit_risk_real_vs_sim_grade` | real loan grade vs simulated system grade |
| 08 | `08_corporate_split_rating` | appendix: inter-agency rating disagreement |

Each notebook is a single executable cell with English comments. Notebooks 02-08
read the per-row score files written by notebook 01, so run the notebooks in the
order above.

## Extended experiments (`analysis/`)

These standalone scripts reproduce the extended results added during revision.
Each takes the dataset directory (and, where relevant, the score-table directory)
as command-line arguments and writes its result tables to `results/tables/`.

| Script | Produces |
|--------|----------|
| `m4_real_grade_law.py` | real-grade test: the law and its collapse under decoupling using the real A-G lender grade |
| `m4_figure.py` | figure for the real-grade result (default rate by real grade; gap vs predicted line) |
| `m3_ecl_materiality.py` | IFRS 9 12-month ECL impact of a mis-read design-induced gap |
| `r_reanalysis.py` | C-residual distribution across the twenty cells; real-grade shape-factor decomposition; grade-level Cov_w for the decoupled design |
| `p1_p2_experiments.py` | two-stage diagnostic band and the override-rate invariance check down to 0.05 |
| `conv_check.py` | convergence check for the odds-ratio logistic regressions |
| `repro_check.py` | reproduces the per-dataset AUC / Gini of the system model |

Run, for example:

```bash
python analysis/m4_real_grade_law.py data/
python analysis/r_reanalysis.py results/tables/ data/
```

## Data

All datasets are public. Place the raw files in `data/` under the names expected
by the notebooks:

| File in `data/` | Public source |
|-----------------|----------------|
| `telco_churn.csv` | Telco customer churn (IBM sample dataset) |
| `adult.parquet` | Adult / Census Income (UCI ML Repository) |
| `credit_risk.csv` | Credit-risk loan dataset (public Kaggle dataset) |
| `gmsc.parquet` | Give Me Some Credit (public Kaggle competition) |
| `taiwan.parquet` | Default of Credit Card Clients (UCI ML Repository) |
| `corporate_rating.csv` | Corporate credit ratings (public Kaggle dataset) |

The `credit_risk.csv` file carries a real seven-point lender grade (A-G) together
with a realised default outcome; this is the dataset used for the real-grade test.
The Polish Companies Bankruptcy dataset (UCI ML Repository, id 365) is used as a
corporate-credit anchor point from the earlier study; its summary statistics are
embedded in notebook 03 and the raw file is not required to reproduce the law.

Raw data and generated score files are intentionally excluded from version
control (see `.gitignore`).

## Reproducing

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/00_data_prep.ipynb
# ... repeat for 01 through 08, in order
# then the extended experiments:
python analysis/m4_real_grade_law.py data/
python analysis/r_reanalysis.py results/tables/ data/
python analysis/p1_p2_experiments.py results/tables/ data/
python analysis/m3_ecl_materiality.py data/
```

All results are deterministic under fixed seeds. Figures are written to
`results/figures/` as 600-dpi grayscale PNG and PDF; tables to `results/tables/`.

## Notes on validity

The override step is simulated, not observed. All findings are statements about
simulation designs and about models fitted to simulated overrides, not direct
evidence about real evaluator behaviour. The datasets labelled "non-credit"
(income, churn) are included to test whether the design-induced selection effect
generalizes to model-conditioned human-adjustment settings beyond credit; they are
not credit-override analyses.

The real-grade test (`m4_real_grade_law.py`) uses the one public dataset that
pairs a real external grade with a realised default outcome. It shows that the
mechanism is not an artifact of quantile binning, but the wholesale and corporate
internal-ratings settings, where overrides matter most, have no comparable public
data; application there is an extrapolation. The ECL figures in
`m3_ecl_materiality.py` are an order-of-magnitude illustration under a 12-month,
fixed-stage, foundation-LGD assumption, not a provisioning calculation.
