import sys, warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
TAB=Path(sys.argv[1])
SCHED=np.array([0.10,0.15,0.20,0.35,0.50,0.70,0.80]); OVR=0.35
QGRID=[0,0.10,0.20,0.35,0.55,0.75,0.90,1.0]
def assign_grades(pdh):
    qs=np.quantile(pdh,QGRID); qs[0]-=1e-9; qs[-1]+=1e-9; return np.digitize(pdh,qs[1:-1])
rng=np.random.default_rng(42); warned=0; total=0
for name in ["telco","adult","credit_risk","gmsc","taiwan"]:
    sc=pd.read_parquet(TAB/f"scores_{name}.parquet")
    y=sc["y"].values; pdh=sc["pd"].values; grade=assign_grades(pdh); G=7
    pif=SCHED[grade]
    for i in range(50):  # subsample of 500 for speed
        N=len(y); ov=rng.random(N)<OVR; up=ov&(rng.random(N)<pif); down=ov&~up
        notch=np.where(rng.random(N)<0.70,1,2); gd=np.zeros(N,int); gd[up]=-notch[up]; gd[down]=notch[down]
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            LogisticRegression(solver="liblinear",max_iter=200).fit(np.column_stack([gd,pdh]),y)
            if any(issubclass(w.category,ConvergenceWarning) for w in wlist): warned+=1
        total+=1
print(f"checked {total} OR regressions (50/dataset x 5); convergence warnings: {warned}")
