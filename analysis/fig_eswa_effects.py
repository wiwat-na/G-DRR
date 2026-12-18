import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
T=pd.read_csv("results_v3/v31_tables_medium.csv")
order=["Always (InvFL-hard)","Always (graded, lambda=0.3)","Always (kNN10-hard)","PU-AP argmax","Gate v1 (naive)","Gate (bag/iid, primary)","Gate (bag/split)","Gate (bag/simul)","Rule LR (deployable)","Rule Rc (reference, needs c)","Rule R (primary, n_lab<50)","Never"]
lab={"Always (InvFL-hard)":"Always, InvFL-hard","Always (graded, lambda=0.3)":"Always, graded λ=0.3","Always (kNN10-hard)":"Always, kNN10-hard","PU-AP argmax":"PU-AP argmax","Gate v1 (naive)":"Gate, earlier locked","Gate (bag/iid, primary)":"Gate (primary)","Gate (bag/split)":"Gate, split","Gate (bag/simul)":"Gate, simultaneous","Rule LR (deployable)":"Rule LR (deployable)","Rule Rc (reference, needs c)":"Rule Rc (reference)","Rule R (primary, n_lab<50)":"Rule R","Never":"Never re-rank"}
INK="#1f1f1f"; MUTED="#6b6b6b"; GRID="#e6e6e6"; C="#2a6fdb"
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","axes.edgecolor":MUTED,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":INK})
fig,ax=plt.subplots(2,2,figsize=(7.2,5.6),sharey=True)
for j,g in enumerate(["HI-Medium","LI-Medium"]):
    for i,(m,lo,hi,t) in enumerate([("mean","mean_lo","mean_hi","Mean Δ AUPRC"),("cvar10","cvar_lo","cvar_hi","Worst-decile mean Δ (CVaR10)")]):
        a=ax[i,j]; y=np.arange(len(order))
        d=T[T.graph==g].set_index("policy").loc[order]
        a.axvline(0,color=MUTED,lw=0.8,zorder=1)
        a.hlines(y,d[lo]*1e3,d[hi]*1e3,color=C,lw=2,zorder=2)
        a.scatter(d[m]*1e3,y,s=28,color=C,edgecolor="white",linewidth=1.5,zorder=3)
        a.set_yticks(y); a.set_yticklabels([lab[o] for o in order]); a.grid(axis="x",color=GRID,lw=0.6); a.set_axisbelow(True)
        for s in ("top","right"): a.spines[s].set_visible(False)
        a.set_title(f"{g}: {t}",fontsize=8,color=INK,loc="left"); a.set_xlabel("×10⁻³ AUPRC")
fig.tight_layout(); fig.savefig("fig_effects.pdf"); fig.savefig("fig_effects.png",dpi=200)
