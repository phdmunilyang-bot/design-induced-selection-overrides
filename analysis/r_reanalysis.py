import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
TAB = Path(sys.argv[1])   # results/tables with scores_*.parquet
DATA = Path(sys.argv[2])
DATASETS = ["telco","adult","credit_risk","gmsc","taiwan"]
SCHED = np.array([0.10,0.15,0.20,0.35,0.50,0.70,0.80])
SCHEDS = {"paper": SCHED,
          "steep": np.array([0.05,0.08,0.12,0.25,0.55,0.80,0.95]),
          "flat":  np.array([0.20,0.25,0.30,0.40,0.50,0.60,0.70]),
          "linear":np.linspace(0.10,0.80,7)}
QGRID=[0,0.10,0.20,0.35,0.55,0.75,0.90,1.0]
def assign_grades(pdh):
    qs=np.quantile(pdh,QGRID); qs[0]-=1e-9; qs[-1]+=1e-9
    return np.digitize(pdh,qs[1:-1])
def wmean(x,w): return np.sum(w*x)/np.sum(w)
def wcov(x,z,w):
    mx,mz=wmean(x,w),wmean(z,w); return np.sum(w*(x-mx)*(z-mz))/np.sum(w)
def wstd(x,w): return np.sqrt(max(wcov(x,x,w),0))
def expected_gap(pi,y): return (np.sum(pi*y)/np.sum(pi)-y.mean())*100.0

# ---------- R1: 20-cell C residual distribution ----------
rows=[]
for name in DATASETS:
    sc=pd.read_parquet(TAB/f"scores_{name}.parquet")
    y=sc["y"].values; pdh=sc["pd"].values; pbar=y.mean()
    gini=2*roc_auc_score(y,pdh)-1
    g=assign_grades(pdh); w=np.array([(g==k).mean() for k in range(7)])
    DR=np.array([y[g==k].mean() if (g==k).any() else np.nan for k in range(7)])
    Umid=(np.arange(7)+0.5)/7
    for sname,sch in SCHEDS.items():
        gap=expected_gap(sch[g],y); C_emp=(gap/100)/(gini*pbar*(1-pbar))
        rpd=wcov(sch,DR,w)/(wstd(sch,w)*wstd(DR,w))
        rmu=wcov(DR,Umid,w)/(wstd(DR,w)*wstd(Umid,w))
        C_pred=np.sqrt(3)*rpd*wstd(sch,w)/(rmu*wmean(sch,w))
        rows.append({"schedule":sname,"dataset":name,"C_emp":C_emp,"C_pred":C_pred,
                     "resid":C_emp-C_pred})
R=pd.DataFrame(rows)
print("=== R1: 20-cell C residual (C_emp - C_pred) ===")
print(f"  n cells          = {len(R)}")
print(f"  mean residual    = {R['resid'].mean():+.4f}")
print(f"  SD residual      = {R['resid'].std(ddof=1):.4f}")
print(f"  min / max        = {R['resid'].min():+.4f} / {R['resid'].max():+.4f}")
print(f"  mean |resid|     = {R['resid'].abs().mean():.4f}")
print(f"  mean rel. error  = {(R['resid']/R['C_pred']).abs().mean()*100:.2f}%")
# within-schedule correlations (accounting for clustering)
print("  within-schedule corr(C_emp,C_pred):")
for s in SCHEDS:
    sub=R[R.schedule==s]
    print(f"    {s:7s}: r={sub['C_emp'].corr(sub['C_pred']):.4f}  (mean resid {sub['resid'].mean():+.4f})")
print(f"  pooled Pearson r = {R['C_emp'].corr(R['C_pred']):.4f}  (over-states fit; cells not independent)")
R.to_csv("/home/claude/exp/r1_C_residuals.csv",index=False)

# ---------- R2: real-grade shape factor decomposition ----------
print("\n=== R2: real-grade (credit_risk A-G) shape-factor decomposition ===")
df=pd.read_csv(DATA/"credit_risk.csv")
order={g:i for i,g in enumerate(["A","B","C","D","E","F","G"])}
real=df["loan_grade"].map(order).values; y=df["loan_status"].astype(int).values
pbar=y.mean(); gini_real=2*roc_auc_score(y,real)-1
G=7; w=np.array([(real==k).mean() for k in range(G)])
DR=np.array([y[real==k].mean() for k in range(G)]); Umid=(np.arange(G)+0.5)/G
rpd=wcov(SCHED,DR,w)/(wstd(SCHED,w)*wstd(DR,w))
rmu=wcov(DR,Umid,w)/(wstd(DR,w)*wstd(Umid,w))
sig_over_pi=wstd(SCHED,w)/wmean(SCHED,w)
C_pred=np.sqrt(3)*rpd*wstd(SCHED,w)/(rmu*wmean(SCHED,w))
gap=expected_gap(SCHED[real],y); C_emp=(gap/100)/(gini_real*pbar*(1-pbar))
print(f"  real grade: rho_piDR={rpd:.3f}  rho_mU={rmu:.3f}  sigma_pi/pi_bar={sig_over_pi:.3f}")
print(f"  C_pred (closed form) = {C_pred:.3f}   C_emp = {C_emp:.3f}")
# compare to simulated-grade shape factors for credit_risk
sc=pd.read_parquet(TAB/"scores_credit_risk.parquet")
ps=sc["pd"].values; ys=sc["y"].values
gsim=assign_grades(ps); wsim=np.array([(gsim==k).mean() for k in range(7)])
DRs=np.array([ys[gsim==k].mean() for k in range(7)])
rpd_s=wcov(SCHED,DRs,wsim)/(wstd(SCHED,wsim)*wstd(DRs,wsim))
rmu_s=wcov(DRs,Umid,wsim)/(wstd(DRs,wsim)*wstd(Umid,wsim))
print(f"  sim grade : rho_piDR={rpd_s:.3f}  rho_mU={rmu_s:.3f}  sigma_pi/pi_bar={wstd(SCHED,wsim)/wmean(SCHED,wsim):.3f}")
print("  -> which factor drives C_emp(real) ABOVE C_pred?")
print(f"     real sigma_pi/pi_bar ({sig_over_pi:.3f}) vs sim ({wstd(SCHED,wsim)/wmean(SCHED,wsim):.3f})")
print(f"     real grade weights w = {np.round(w,3)}  (A-C hold {100*w[:3].sum():.0f}%)")
print(f"     real DR by grade (%) = {np.round(DR*100,1)}")
# direction note: in SIM, C_emp<C_pred (finite-grade); in REAL, C_emp>C_pred. Show both:
print(f"  sim credit_risk: C_emp={(expected_gap(SCHED[gsim],ys)/100)/((2*roc_auc_score(ys,ps)-1)*ys.mean()*(1-ys.mean())):.3f} vs C_pred={np.sqrt(3)*rpd_s*wstd(SCHED,wsim)/(rmu_s*wmean(SCHED,wsim)):.3f}")
pd.DataFrame([{"grade_type":"real","rho_piDR":round(rpd,3),"rho_mU":round(rmu,3),
  "sigma_over_pi":round(sig_over_pi,3),"C_pred":round(C_pred,3),"C_emp":round(C_emp,3)},
  {"grade_type":"simulated","rho_piDR":round(rpd_s,3),"rho_mU":round(rmu_s,3),
  "sigma_over_pi":round(wstd(SCHED,wsim)/wmean(SCHED,wsim),3),
  "C_pred":round(np.sqrt(3)*rpd_s*wstd(SCHED,wsim)/(rmu_s*wmean(SCHED,wsim)),3),
  "C_emp":round((expected_gap(SCHED[gsim],ys)/100)/((2*roc_auc_score(ys,ps)-1)*ys.mean()*(1-ys.mean())),3)}
  ]).to_csv("/home/claude/exp/r2_real_shape.csv",index=False)

# ---------- R4: b1 grade-level Cov_w(pi_g, DR_g) ~ 0 ----------
print("\n=== R4: b1 decoupling -- grade-level Cov_w(pi_g, DR_g) ===")
def rank01(v): return pd.Series(v).rank(pct=True).fillna(0.5).values
for name in DATASETS:
    sc=pd.read_parquet(TAB/f"scores_{name}.parquet")
    y=sc["y"].values; g=assign_grades(sc["pd"].values); w=np.array([(g==k).mean() for k in range(7)])
    DR=np.array([y[g==k].mean() if (g==k).any() else np.nan for k in range(7)])
    # pi schedule per grade for naive vs b1 (grade-level mean of firm pi)
    pi_b1_firm=0.10+0.70*rank01(sc["b1"].values)
    pi_b1_g=np.array([pi_b1_firm[g==k].mean() if (g==k).any() else np.nan for k in range(7)])
    pi_naive_g=SCHED
    cov_naive=wcov(pi_naive_g,DR,w); cov_b1=wcov(pi_b1_g,DR,w)
    print(f"  {name:12s}: Cov_w(naive)={cov_naive:+.5f}   Cov_w(b1)={cov_b1:+.5f}   ratio b1/naive={cov_b1/cov_naive:+.3f}")
