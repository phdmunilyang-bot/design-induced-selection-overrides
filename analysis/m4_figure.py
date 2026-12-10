# Figure: real-grade design-induced selection.
# Left: default rate by REAL loan grade (A..G) with the naive-upgrade region.
# Right: naive gap vs law prediction (Gini*Var) for the REAL grade, plus decoupled point at zero.
import sys, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import seaborn as sns; sns.set_theme(style="whitegrid", context="paper")
except Exception: pass
plt.rcParams.update({"axes.grid":True,"grid.alpha":0.25,"font.size":11,"savefig.dpi":600})
DATA=Path(sys.argv[1]); OUT=Path(sys.argv[2])
df=pd.read_csv(DATA/"credit_risk.csv")
order={g:i for i,g in enumerate(["A","B","C","D","E","F","G"])}
real=df["loan_grade"].map(order).values; y=df["loan_status"].astype(int).values
G=7; DR=np.array([y[real==k].mean()*100 for k in range(G)])
letters=["A","B","C","D","E","F","G"]

fig,axes=plt.subplots(1,2,figsize=(12,4.6))
ax=axes[0]
ax.bar(range(G), DR, color="0.35", edgecolor="k", linewidth=0.5)
ax.set_xticks(range(G)); ax.set_xticklabels(letters)
ax.set_xlabel("real lender grade (A best .. G worst)"); ax.set_ylabel("Default rate (%)")
ax.set_title("")

ax=axes[1]
# values from m4 experiment
gini_real=0.4464; var_y=0.1706
naive_gap=9.681; naive_lo=7.679; naive_hi=11.654
pred=gini_real*var_y*100     # 7.615
b1_gap=-0.636; b1_lo=-1.822; b1_hi=0.603
x=np.array([pred]); 
# predicted line through origin slope 1
xs=np.linspace(0, pred*1.4, 50)
ax.plot(xs, xs, color="0.1", lw=1.3, ls="-", label="gap = Gini x Var(Y)")
ax.errorbar([pred],[naive_gap], yerr=[[naive_gap-naive_lo],[naive_hi-naive_gap]],
            fmt="*", color="0.0", ms=16, capsize=3, label="naive (real grade)")
ax.errorbar([pred],[b1_gap], yerr=[[b1_gap-b1_lo],[b1_hi-b1_gap]],
            fmt="x", color="0.55", ms=10, capsize=3, label="decoupled (real grade)")
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.annotate("ratio gap/pred = 1.27", (pred, naive_gap), textcoords="offset points",
            xytext=(8,-4), fontsize=8)
ax.set_xlabel("Gini x base rate x (1 - base rate)  (pp)")
ax.set_ylabel("Upgrade - none gap (pp)")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT/"fig09_real_grade_law.pdf", bbox_inches="tight")
fig.savefig(OUT/"fig09_real_grade_law.png", dpi=600, bbox_inches="tight")
print("saved fig09_real_grade_law.{pdf,png}")
