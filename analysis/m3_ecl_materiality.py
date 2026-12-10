# M3: Financial materiality of a design-induced upgrade-risk gap.
# A validator who (wrongly) treats the fabricated gap as a real evaluator effect
# would mis-estimate the PD applied to upgraded exposures. Translate the gap into
# IFRS 9 12-month ECL and a simple Basel-style capital proxy.
#
# Standard identities (illustrative, transparent inputs):
#   ECL  = EAD * LGD * PD                       (IFRS 9, 12-month)
#   dECL = EAD_up * LGD * dPD,  dPD = gap (pp)   mis-attributed to the override
# We use the credit_risk portfolio's own scale to keep the example grounded.
import sys, numpy as np, pandas as pd
from pathlib import Path
DATA=Path(sys.argv[1])
df=pd.read_csv(DATA/"credit_risk.csv")
# Portfolio exposure proxy = sum of loan_amnt
EAD_total = df["loan_amnt"].sum()
N = len(df)
# Share of exposure that would be "upgraded" under a 35% override, 0.10-0.80 schedule mean
OVR=0.35; upgrade_share = OVR*0.45   # approx expected upgrade incidence (schedule mean ~0.45)
EAD_up = EAD_total*upgrade_share
LGD = 0.45   # Basel foundation-IRB unsecured senior default
gap_pp_real = 9.68/100   # M4 real-grade naive gap
gap_pp_anchor = 2.6/100  # corporate anchor example from the paper
# dECL from mis-attributing the gap as a real incremental PD on upgraded exposure
for lab, gap in [("real-grade credit_risk portfolio", gap_pp_real),
                 ("corporate anchor (Gini .56, base 4.8%)", gap_pp_anchor)]:
    dECL = EAD_up*LGD*gap
    print(f"[{lab}]")
    print(f"  EAD_total        = {EAD_total:,.0f}")
    print(f"  EAD_upgraded(~{100*upgrade_share:.0f}%) = {EAD_up:,.0f}")
    print(f"  mis-attributed dPD = {100*gap:.2f} pp,  LGD={LGD}")
    print(f"  spurious 12m dECL  = {dECL:,.0f}  ({100*dECL/EAD_total:.3f}% of total EAD)")
    print()
# Expressed per 1 bn currency units of upgraded exposure (scale-free, for the manuscript)
for lab, gap in [("real-grade", gap_pp_real), ("anchor", gap_pp_anchor)]:
    dECL_per_bn = 1e9*LGD*gap
    print(f"per 1,000,000,000 of upgraded EAD ({lab}, LGD {LGD}): spurious dECL = {dECL_per_bn:,.0f}")
