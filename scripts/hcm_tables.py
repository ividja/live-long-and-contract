import numpy as np, pandas as pd, sys, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score as A
def table(split):
    g=np.load(f"reports/phase3/hcm/acdc_{split}.npz"); R=np.load(f"reports/phase3/hcm/acdc_regional_{split}.npz"); N=list(g["names"]); df=pd.DataFrame(g["F"],columns=N); Rr=R["R"]
    for j,n in enumerate(["h","thick","circ","div"]):
        x=Rr[:,:,j]; df[n+"_mean"]=np.nanmean(x,1); df[n+"_std"]=np.nanstd(x,1); df[n+"_min"]=np.nanmin(x,1); df[n+"_max"]=np.nanmax(x,1)
    df["g"]=g["group"]; df["p"]=g["patient"]; return df.groupby("p").agg({**{c:"mean" for c in df.columns if c not in("g","p")},"g":"first"})
r=lambda v:round(float(v),3)
if __name__=="__main__":
    Tr=table("train"); 
    print("dev single-feature AUROC (patient-level, vs NOR):")
    for c in [c for c in Tr.columns if c.split("_")[0] in("h","thick","circ","div") and c.count("_")==1]:
        row=[]
        for gname in ["HCM","MINF","DCM","RV"]:
            h=Tr[Tr.g.isin([gname,"NOR"])]; row.append(r(A(h.g==gname,h[c].fillna(h[c].mean()))))
        print(f" {c:11s}",dict(zip(["HCM","MINF","DCM","RV"],row)))
