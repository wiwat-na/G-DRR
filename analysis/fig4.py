import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0,"experiments"); from floptics import FLOPTICS
E=sys.argv[1] if len(sys.argv)>1 else "data/elliptic_bitcoin_dataset"; O="figures/"
feat=pd.read_csv(f"{E}/elliptic_txs_features.csv",header=None); cls=pd.read_csv(f"{E}/elliptic_txs_classes.csv")
y=feat[0].map(dict(zip(cls.txId,cls["class"].astype(str)))).values; t=feat[1].values; X=feat.iloc[:,2:].values.astype(np.float32)
TR,TE=t<=34,t>=35
qt=QuantileTransformer(n_quantiles=1000,output_distribution="normal",random_state=0).fit(X[TR])
pca=PCA(2,random_state=0).fit(qt.transform(X[TR])); Ztr=pca.transform(qt.transform(X[TR])); Zte=pca.transform(qt.transform(X[TE]))
fl=FLOPTICS(bin_size=100,min_pts=500,eps=1.0,weighted=True).fit(Ztr)
core_tr=fl.labels_>=0; core_te=fl.predict(Zte)>=0
yte=y[TE]; ill=yte=="1"; lic=yte=="2"
print("core_tr",core_tr.mean(),"ill in core",core_te[ill].mean(),"lic in core",core_te[lic].mean())
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#5c5c5c","xtick.color":"#5c5c5c","ytick.color":"#5c5c5c"})
lo,hi=np.percentile(Ztr,[0.5,99.5],axis=0)
f,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharex=True,sharey=True)
for a,(m,ttl) in zip(ax,[(lic,"Licit test transactions"),(ill,"Illicit test transactions")]):
    hb=a.hexbin(Ztr[:,0],Ztr[:,1],gridsize=70,bins="log",cmap="Blues",mincnt=1,extent=(lo[0],hi[0],lo[1],hi[1]),linewidths=0)
    c=np.where(core_te[m],"#f47230","#1f1f1f")
    a.scatter(Zte[m,0],Zte[m,1],s=4 if m is ill else 1.5,c="#f47230" if m is ill else "#1f1f1f",alpha=0.55 if m is ill else 0.25,lw=0)
    a.set_title(f"{ttl}: {core_te[m].mean()*100:.0f}% in dense core",fontsize=9,loc="left",color="#1f1f1f")
    a.set_xlim(lo[0],hi[0]); a.set_ylim(lo[1],hi[1]); a.set_xlabel("PC 1")
ax[0].set_ylabel("PC 2")
cb=f.colorbar(hb,ax=ax,shrink=0.85,pad=0.02); cb.set_label("training transactions per cell (log)")
f.savefig(O+"fig4_elliptic_density.png",dpi=300,bbox_inches="tight"); f.savefig(O+"fig4_elliptic_density.pdf",bbox_inches="tight")
