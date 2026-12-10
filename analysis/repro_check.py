import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = Path(sys.argv[1])
DATASETS = {"telco":"telco_churn.csv","adult":"adult.parquet","credit_risk":"credit_risk.csv",
            "gmsc":"gmsc.parquet","taiwan":"taiwan.parquet"}
def load(n):
    f=DATA/DATASETS[n]; return pd.read_parquet(f) if str(f).endswith(".parquet") else pd.read_csv(f)
def prep(name, df):
    df=df.copy()
    if name=="telco":
        y=(df["Churn"].astype(str).str.strip()=="Yes").astype(int).values
        df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
        X=df.drop(columns=["customerID","Churn"])
    elif name=="adult":
        y=df["HIGH_INCOME"].astype(int).values
        drop=["income","HIGH_INCOME","AGE_YEARS","SEX_STD","EDU_STD","VIP","fnlwgt"]
        X=df.drop(columns=[c for c in drop if c in df])
    elif name=="credit_risk":
        y=df["loan_status"].astype(int).values; X=df.drop(columns=["loan_status"])
    elif name=="gmsc":
        y=df["DEFAULT"].astype(int).values; X=df.drop(columns=[c for c in ["DEFAULT","VIP"] if c in df])
    elif name=="taiwan":
        y=df["DEFAULT"].astype(int).values; X=df.drop(columns=[c for c in ["DEFAULT","VIP","AGE_YEARS","SEX_STD"] if c in df])
    Xn=pd.get_dummies(X,dummy_na=False).apply(pd.to_numeric,errors="coerce")
    return Xn,y
def system_pd(X,y):
    pdh=np.zeros(len(y)); skf=StratifiedKFold(5,shuffle=True,random_state=42)
    for tr,te in skf.split(X,y):
        Xtr,Xte=X.iloc[tr].copy(),X.iloc[te].copy()
        med=Xtr.median(numeric_only=True); Xtr=Xtr.fillna(med); Xte=Xte.fillna(med)
        sc=StandardScaler().fit(Xtr)
        clf=LogisticRegression(C=0.1,class_weight="balanced",max_iter=2000)
        clf.fit(sc.transform(Xtr),y[tr]); pdh[te]=clf.predict_proba(sc.transform(Xte))[:,1]
    return pdh, roc_auc_score(y,pdh)
for name in DATASETS:
    X,y=prep(name,load(name)); pdh,auc=system_pd(X,y)
    print(f"{name:12s} N={len(y):7d} base={100*y.mean():6.2f}%  AUC={auc:.4f}  Gini={2*auc-1:.4f}")
