import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
TAB=Path(sys.argv[1]); DATA=Path(sys.argv[2])
DATASETS=["telco","adult","credit_risk","gmsc","taiwan"]
SCHED=np.array([0.10,0.15,0.20,0.35,0.50,0.70,0.80])
QGRID=[0,0.10,0.20,0.35,0.55,0.75,0.90,1.0]
def assign_grades(pdh):
    qs=np.quantile(pdh,QGRID); qs[0]-=1e-9; qs[-1]+=1e-9; return np.digitize(pdh,qs[1:-1])
def expected_gap(pi,y): return (np.sum(pi*y)/np.sum(pi)-y.mean())*100.0

# ========== P1: diagnostic prediction band + decision rule ==========
# The design null: Delta = C * Gini * Var(Y), with C in a derived band.
# C band from the 20-cell residual analysis: C_pred adjusted by residual mean/SD.
# We build a one-sided/two-sided band for the predicted gap and test whether an
# observed gap falls inside it. Then evaluate on the real-grade case (27% above).
# C residual stats (from r1): mean -0.028, sd 0.012 -> relative ~3%.
# For a design-flag rule we use the empirical spread of C across datasets+schedules.
print("=== P1: diagnostic as a hypothesis test ===")
# Collect per-dataset naive gaps + their 500-rep SE (Monte Carlo) and finite-sample SE
rng=np.random.default_rng(42)
rows=[]
for name in DATASETS:
    sc=pd.read_parquet(TAB/f"scores_{name}.parquet")
    y=sc["y"].values; pdh=sc["pd"].values; pbar=y.mean()
    gini=2*roc_auc_score(y,pdh)-1; var_y=pbar*(1-pbar)
    g=assign_grades(pdh); pif=SCHED[g]
    pred=gini*var_y*100  # C=1 design prediction (pp)
    # finite-sample SE of the naive gap via nonparametric bootstrap of rows (adds sampling uncertainty)
    boot=np.empty(300)
    N=len(y)
    for b in range(300):
        idx=rng.integers(0,N,N)
        yb=y[idx]; gb=g[idx]; pib=SCHED[gb]
        ovb=rng.random(N)<0.35; upb=ovb&(rng.random(N)<pib); noneb=~ovb
        boot[b]=100*(yb[upb].mean()-yb[noneb].mean()) if upb.any() and noneb.any() else np.nan
    boot=boot[~np.isnan(boot)]
    gap_mean=np.nanmean(boot); gap_se=np.nanstd(boot,ddof=1)
    rows.append({"dataset":name,"gini":round(gini,3),"var_y":round(var_y,4),
                 "pred_C1":round(pred,3),"gap_boot_mean":round(gap_mean,3),
                 "gap_boot_se":round(gap_se,3),
                 "ratio":round(gap_mean/pred,3),
                 "z_vs_pred":round((gap_mean-pred)/gap_se,2)})
P=pd.DataFrame(rows); print(P.to_string(index=False))
# Design-flag band: predicted gap times C-band. Use C in [1 - 2*0.10, 1 + 2*0.10]? 
# Better: empirical C spread for the paper schedule across datasets.
C_paper = []
for name in DATASETS:
    sc=pd.read_parquet(TAB/f"scores_{name}.parquet")
    y=sc["y"].values; pdh=sc["pd"].values; pbar=y.mean(); gini=2*roc_auc_score(y,pdh)-1
    g=assign_grades(pdh); gap=expected_gap(SCHED[g],y)/100
    C_paper.append(gap/(gini*pbar*(1-pbar)))
C_paper=np.array(C_paper)
print(f"\npaper-schedule empirical C across datasets: mean={C_paper.mean():.3f} sd={C_paper.std(ddof=1):.3f} range=[{C_paper.min():.3f},{C_paper.max():.3f}]")
# Decision band (design-consistent) = pred * [C_lo, C_hi], C within mean +/- 2sd
C_lo,C_hi=C_paper.mean()-2*C_paper.std(ddof=1), C_paper.mean()+2*C_paper.std(ddof=1)
print(f"design-consistent C band (mean +/- 2sd) = [{C_lo:.3f}, {C_hi:.3f}]")

# Real-grade check: is 27%-above inside or outside the band?
df=pd.read_csv(DATA/"credit_risk.csv")
order={gl:i for i,gl in enumerate(["A","B","C","D","E","F","G"])}
real=df["loan_grade"].map(order).values; yr=df["loan_status"].astype(int).values
pbar=yr.mean(); gini_r=2*roc_auc_score(yr,real)-1; var_r=pbar*(1-pbar)
pred_r=gini_r*var_r*100
gap_r=expected_gap(SCHED[real],yr); C_r=(gap_r/100)/(gini_r*var_r)
print(f"\nreal grade: pred(C=1)={pred_r:.3f}pp  observed gap={gap_r:.3f}pp  C_emp={C_r:.3f}")
print(f"  design band for real grade = [{pred_r*C_lo:.3f}, {pred_r*C_hi:.3f}] pp")
inside = pred_r*C_lo <= gap_r <= pred_r*C_hi
print(f"  observed {gap_r:.2f}pp is {'INSIDE' if inside else 'OUTSIDE'} the design-consistent band")
print(f"  -> {'flagged as design-induced (consistent with the null)' if inside else 'NOT flagged; would warrant further scrutiny'}")

# ========== P2: sensitivity down to override rate 0.05 ==========
print("\n=== P2: naive gap is invariant to override rate (down to 0.05) ===")
for name in ["credit_risk","gmsc"]:
    sc=pd.read_parquet(TAB/f"scores_{name}.parquet")
    y=sc["y"].values; g=assign_grades(sc["pd"].values); pif=SCHED[g]
    print(f"  {name}:")
    for o in [0.05,0.10,0.20,0.35,0.50]:
        # Monte Carlo gap at this override rate (expected gap is o-invariant; confirm empirically)
        gaps=np.empty(200)
        for i in range(200):
            ov=rng.random(len(y))<o; up=ov&(rng.random(len(y))<pif); none=~ov
            gaps[i]=100*(y[up].mean()-y[none].mean()) if up.any() and none.any() else np.nan
        print(f"    o={o:.2f}: gap={np.nanmean(gaps):+.3f}pp  (expected-gap identity is o-free)")
