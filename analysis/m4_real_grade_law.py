# M4: Does the design-induced selection law hold when the SYSTEM GRADE is a REAL,
# observed lender grade (not a simulated quantile of a model score)?
# Data: credit_risk.csv -- real loan_grade A..G, real default outcome loan_status.
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
DATA = Path(sys.argv[1])
rng = np.random.default_rng(42)

df = pd.read_csv(DATA/"credit_risk.csv")
order = {g:i for i,g in enumerate(["A","B","C","D","E","F","G"])}
real = df["loan_grade"].map(order).values          # 0=A(best) .. 6=G(worst)
y = df["loan_status"].astype(int).values           # realized default
N = len(y); pbar = y.mean()
G = 7

# --- discriminatory power of the REAL grade (rank-based AUC of grade vs default) ---
auc_real = roc_auc_score(y, real)                  # higher grade ordinal => higher risk
gini_real = 2*auc_real - 1

# grade population shares and default rates
w  = np.array([(real==k).mean() for k in range(G)])
DR = np.array([y[real==k].mean() if (real==k).any() else np.nan for k in range(G)])

# --- the paper's upgrade schedule (ord 0 best .. ord 6 worst) ---
SCHED = np.array([0.10,0.15,0.20,0.35,0.50,0.70,0.80])
OVR = 0.35

def expected_gap(pi, y):
    return (np.sum(pi*y)/np.sum(pi) - y.mean())*100.0

# NAIVE design: upgrade prob keyed to the REAL grade
pi_naive = SCHED[real]
gap_naive_exact = expected_gap(pi_naive, y)

# predicted by the law: C * Gini * Var(Y); for this schedule C~1 -> Gini*Var(Y)
var_y = pbar*(1-pbar)
pred_giniVar = gini_real*var_y*100
# closed-form C from schedule+shape factors (replicating build.py theory)
def wmean(x,w): return np.sum(w*x)/np.sum(w)
def wcov(x,z,w):
    mx,mz=wmean(x,w),wmean(z,w); return np.sum(w*(x-mx)*(z-mz))/np.sum(w)
def wstd(x,w): return np.sqrt(max(wcov(x,x,w),0))
Umid=(np.arange(G)+0.5)/G
rpd = wcov(SCHED,DR,w)/(wstd(SCHED,w)*wstd(DR,w))
rmu = wcov(DR,Umid,w)/(wstd(DR,w)*wstd(Umid,w))
C_pred = np.sqrt(3)*rpd*wstd(SCHED,w)/(rmu*wmean(SCHED,w))
C_emp  = (gap_naive_exact/100)/(gini_real*var_y)

# DECOUPLED design (b1): upgrade prob keyed to a near-orthogonal driver.
# Use a feature with lowest |Spearman| vs real grade.
from scipy.stats import spearmanr
num = df.select_dtypes("number").drop(columns=["loan_status"], errors="ignore")
best, br = None, 2.0
for c in num.columns:
    v = num[c].values.astype(float); m=~np.isnan(v)
    if m.sum()<100 or np.nanstd(v)==0: continue
    r=abs(spearmanr(v[m], real[m]).statistic)
    if not np.isnan(r) and r<br: br,best,bc = r,v,c
r01 = pd.Series(best).rank(pct=True).fillna(0.5).values
pi_b1 = 0.10 + 0.70*r01
gap_b1_exact = expected_gap(pi_b1, y)

# 500-rep gap intervals for naive and b1 (sampling via override+upgrade draws)
def rep_gap(pi, nrep=500):
    gaps=np.empty(nrep)
    for i in range(nrep):
        ov = rng.random(N)<OVR; up = ov & (rng.random(N)<pi); none=~ov
        gaps[i]=100*(y[up].mean()-y[none].mean())
    return gaps.mean(), np.percentile(gaps,2.5), np.percentile(gaps,97.5)
gm_n, lo_n, hi_n = rep_gap(pi_naive)
gm_b, lo_b, hi_b = rep_gap(pi_b1)

print("=== M4: REAL-GRADE design-induced selection law (credit_risk, loan_grade A-G) ===")
print(f"N={N}  base_rate={100*pbar:.2f}%  Var(Y)={var_y:.4f}")
print(f"REAL-grade AUC={auc_real:.4f}  REAL-grade Gini={gini_real:.4f}")
print(f"grade shares w = {np.round(w,3)}")
print(f"grade default rates (%) = {np.round(DR*100,2)}")
print("-"*60)
print(f"NAIVE exact gap        = {gap_naive_exact:+.3f} pp")
print(f"  500-rep mean [95% CI]= {gm_n:+.3f} [{lo_n:+.3f}, {hi_n:+.3f}] pp")
print(f"law prediction Gini*Var= {pred_giniVar:+.3f} pp")
print(f"  ratio gap/pred       = {gap_naive_exact/pred_giniVar:.3f}")
print(f"  empirical C          = {C_emp:.3f}   closed-form C = {C_pred:.3f}")
print("-"*60)
print(f"DECOUPLED (b1) driver  = '{bc}'  |rho| vs grade = {br:.3f}")
print(f"  exact gap            = {gap_b1_exact:+.3f} pp")
print(f"  500-rep mean [95% CI]= {gm_b:+.3f} [{lo_b:+.3f}, {hi_b:+.3f}] pp")
print("-"*60)
# Save a one-row summary for the manuscript table
out = pd.DataFrame([{
 "source":"real_lender_grade","dataset":"credit_risk","N":N,
 "base_rate_pct":round(100*pbar,2),"Gini_real":round(gini_real,4),
 "naive_gap_pp":round(gm_n,3),"naive_lo":round(lo_n,3),"naive_hi":round(hi_n,3),
 "pred_GiniVar_pp":round(pred_giniVar,3),"ratio":round(gm_n/pred_giniVar,3),
 "C_emp":round(C_emp,3),"C_pred":round(C_pred,3),
 "b1_driver":bc,"b1_gap_pp":round(gm_b,3),"b1_lo":round(lo_b,3),"b1_hi":round(hi_b,3)}])
out.to_csv("/home/claude/exp/m4_real_grade_law.csv", index=False)
print("saved m4_real_grade_law.csv")
